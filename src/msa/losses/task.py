"""The task loss with per-sample weights decided by the label.

decisions.md 2026-09-15: the teacher's correction was that the weighting belongs
on the labels, before the loss, not on the coefficients of several loss terms:

    L = sum_i a(y_i) * l(yhat_i, y_i) / sum_i a(y_i)

and the question is then which plain loss functions, weighted this way, beat
contrastive learning. This module is that L, for the 4x3 grid:

    a(y):  uniform | abs (1 + k|y|) | inv_freq (training-label histogram) | tail (1 + k[|y|>=2])
    l:     l1 | mse | huber

`uniform` does not go through the weighted formula at all: it calls the same
torch function the models called before this module existed, so `uniform x l1`
is the old code path rather than something numerically close to it. That is what
the design asks for ("uniform x L1 must reduce exactly to the status quo"), and
it is checked by prediction hash, not by tolerance.

The constants the 2026-09-15 design left open (k, the Huber delta, the
inv_freq bins) were fixed before any arm ran. See the 2026-12-04 addendum in
decisions.md for the values and why.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

LOSSES = ("l1", "mse", "huber")
WEIGHTINGS = ("uniform", "abs", "inv_freq", "tail")

#: MOSI / MOSEI labels lie in [-3, 3]. The inv_freq histogram uses the Acc-7
#: classes (round, then clip), which are the bins the evaluation already uses.
N_BINS = 7


def label_bins(y: torch.Tensor) -> torch.Tensor:
    """Acc-7 class of each label, 0..6."""
    return torch.clamp(torch.round(y), -3, 3).long() + 3


def inv_freq_table(train_labels: torch.Tensor) -> torch.Tensor:
    """Weight per Acc-7 bin: inverse of its frequency in the training split.

    The scale is irrelevant because the loss divides by sum(a). It is set so that
    the weights average to 1 over the training set, which keeps the logged
    values readable. A bin with no training samples gets weight 0: it can only
    turn up outside the training split, and that split never reaches the loss.
    """
    counts = torch.bincount(label_bins(train_labels.float()), minlength=N_BINS).double()
    table = torch.where(counts > 0, counts.sum() / (N_BINS * counts.clamp(min=1)),
                        torch.zeros_like(counts))
    return table.float()


def label_weights(
    y: torch.Tensor, weighting: str, k: float, table: torch.Tensor | None
) -> torch.Tensor:
    if weighting == "abs":
        return 1.0 + k * y.abs()
    if weighting == "tail":
        return 1.0 + k * (y.abs() >= 2).to(y.dtype)
    if weighting == "inv_freq":
        if table is None:
            raise ValueError("inv_freq needs the training-label table")
        return table.to(y.device)[label_bins(y)]
    raise ValueError(f"unknown label weighting {weighting!r}; expected one of {WEIGHTINGS}")


def elementwise(pred: torch.Tensor, y: torch.Tensor, loss: str, delta: float) -> torch.Tensor:
    if loss == "l1":
        return F.l1_loss(pred, y, reduction="none")
    if loss == "mse":
        return F.mse_loss(pred, y, reduction="none")
    if loss == "huber":
        return F.huber_loss(pred, y, reduction="none", delta=delta)
    raise ValueError(f"unknown task loss {loss!r}; expected one of {LOSSES}")


def task_loss(
    pred: torch.Tensor,
    y: torch.Tensor,
    loss: str = "l1",
    weighting: str = "uniform",
    k: float = 1.0,
    huber_delta: float = 1.0,
    table: torch.Tensor | None = None,
) -> torch.Tensor:
    """sum a(y) l(pred, y) / sum a(y). With `uniform` this is the plain mean, computed
    by the exact call the models used before, so that cell is bit-identical."""
    if weighting == "uniform":
        if loss == "l1":
            return F.l1_loss(pred, y)
        if loss == "mse":
            return F.mse_loss(pred, y)
        if loss == "huber":
            return F.huber_loss(pred, y, delta=huber_delta)
        raise ValueError(f"unknown task loss {loss!r}; expected one of {LOSSES}")
    a = label_weights(y, weighting, k, table)
    return (a * elementwise(pred, y, loss, huber_delta)).sum() / a.sum()


def validate(loss: str, weighting: str) -> None:
    """Fail at construction, not at the first batch an hour in."""
    if loss not in LOSSES:
        raise ValueError(f"unknown task loss {loss!r}; expected one of {LOSSES}")
    if weighting not in WEIGHTINGS:
        raise ValueError(f"unknown label weighting {weighting!r}; expected one of {WEIGHTINGS}")
