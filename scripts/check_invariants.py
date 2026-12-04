"""Regression checks for the data conventions, metrics and model plumbing.

These are the assumptions the rest of the code is built on. Run after touching
`msa.data`, `msa.metrics` or a model; exits non-zero on the first broken one.

Usage:
    python scripts/check_invariants.py [--dataset mosi]
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace

import numpy as np
import torch
from torch.utils.data import DataLoader

from msa.config import PROJECT_ROOT, get_dataset_spec
from msa.data import SPLITS, MMSADataset, check_matches_spec, load_pickle
from msa.losses import task as task_losses
from msa.metrics import METRIC_KEYS, eval_sentiment
from msa.models.functional import masked_mean
from msa.models.lf_lstm import _ModalityEncoder
from msa.trainer import RunResult, summarize

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'OK  ' if ok else 'FAIL'}] {name}{'  — ' + detail if detail else ''}")
    if not ok:
        FAILURES.append(name)


def tail_absmax(t: torch.Tensor) -> float:
    """abs().max() of a possibly-empty slice — a sample whose length equals the
    padded width has no tail at all, and max() on an empty tensor raises."""
    return float(t.abs().max()) if t.numel() else 0.0


def check_label_conventions(spec) -> None:
    print("\n== label conventions ==")
    raw = load_pickle(spec.aligned_pkl)
    for split in SPLITS:
        ds = MMSADataset(spec, split)
        reg = ds.labels.numpy()
        stored_cls = np.asarray(raw[split]["classification_labels"])
        check(
            f"pickle classification_labels == sign(regression)+1 [{split}]",
            np.array_equal(stored_cls, np.sign(reg) + 1),
        )
        label_7 = np.array([int(ds[i]["label_7"]) for i in range(len(ds))])
        check(
            f"our label_7 in 0..6 and consistent with the score [{split}]",
            label_7.min() >= 0 and label_7.max() <= 6
            and np.array_equal(label_7, np.clip(np.rint(reg), -3, 3) + 3),
        )


def check_padding_conventions(spec) -> None:
    print("\n== padding conventions ==")
    for aligned in (True, False):
        tag = "aligned" if aligned else "unaligned"
        ds = MMSADataset(spec, "train", aligned=aligned)
        lens = ds.text_lengths
        check(f"[{tag}] lengths are >=1 and <= sequence length",
              bool((lens >= 1).all() and (lens <= ds.text.shape[1]).all()
                   and (ds.audio_lengths >= 1).all()
                   and (ds.audio_lengths <= ds.audio.shape[1]).all()))
        # BERT emits non-zero vectors for [PAD]; anything reading past the length
        # is reading junk, which is exactly why the encoders take lengths.
        nonzero_tail = sum(
            tail_absmax(ds.text[i, int(lens[i]):]) > 0
            for i in range(min(200, len(ds)))
        )
        check(f"[{tag}] text padding is non-zero (encoders must mask)",
              nonzero_tail > 0, f"{nonzero_tail}/200 samples have non-zero [PAD] rows")
        if aligned:
            bad = sum(
                tail_absmax(ds.audio[i, int(lens[i]):]) > 0
                or tail_absmax(ds.vision[i, int(lens[i]):]) > 0
                for i in range(len(ds))
            )
            check("[aligned] audio/vision are zero past the text length "
                  "(so one length serves all three modalities)", bad == 0,
                  f"{bad} violations")


def check_spec_integrity(spec) -> None:
    print("\n== dataset matches its spec ==")
    datasets = {split: MMSADataset(spec, split) for split in SPLITS}
    try:
        check_matches_spec(datasets, spec)
        check("the feature file matches the declared dims and split sizes", True,
              f"{ {k: len(v) for k, v in datasets.items()} }")
    except ValueError as exc:
        check("the feature file matches the declared dims and split sizes", False, str(exc))

    for broken, what in (
        (replace(spec, text_dim=spec.text_dim + 1), "a wrong feature dimension"),
        (replace(spec, split_sizes={**spec.split_sizes, "train": 1}), "a wrong split size"),
    ):
        try:
            check_matches_spec(datasets, broken)
            check(f"{what} is rejected", False, "it was accepted")
        except ValueError:
            check(f"{what} is rejected", True)


def check_encoder_masking() -> None:
    print("\n== encoder length masking ==")
    torch.manual_seed(0)
    enc = _ModalityEncoder(4, 8, 0.0).eval()
    x = torch.randn(3, 10, 4)
    lengths = torch.tensor([10, 4, 1])
    with torch.no_grad():
        out = enc(x, lengths)
        truncated = torch.cat(
            [enc(x[i:i + 1, :int(n)], torch.tensor([int(n)])) for i, n in enumerate(lengths)]
        )
        junk = torch.cat([x, torch.randn(3, 20, 4)], dim=1)
        with_junk = enc(junk, lengths)
        unmasked = enc(junk, None)
    check("masked state == running the LSTM on the truncated sequence",
          torch.allclose(out, truncated, atol=1e-6),
          f"max diff {(out - truncated).abs().max():.2e}")
    check("appending junk padding does not change the masked state",
          torch.equal(with_junk, out))
    check("the unmasked h[-1] really is different (ablation is meaningful)",
          not torch.allclose(unmasked, out, atol=1e-3),
          f"max diff {(unmasked - out).abs().max():.2e}")


def check_pooling() -> None:
    print("\n== sequence pooling ==")
    x = torch.zeros(2, 6, 3)
    x[0, :2] = torch.tensor([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]])
    x[1, :6] = 2.0
    lengths = torch.tensor([2, 6])

    got = masked_mean(x, lengths)
    want = torch.tensor([[2.0, 3.0, 4.0], [2.0, 2.0, 2.0]])
    check("masked_mean averages over real frames only", torch.allclose(got, want),
          f"got {got.tolist()}")

    padded = masked_mean(x, None)
    ratio = padded[0] / got[0]
    check("unmasked mean scales a sample by valid_len/padded_width "
          "(MMSA's __normalize behaviour)",
          torch.allclose(ratio, torch.full((3,), 2 / 6), atol=1e-6),
          f"ratio {ratio[0]:.4f}, expected {2/6:.4f}")
    check("both pooling modes agree when nothing is padded",
          torch.allclose(masked_mean(x[1:], lengths[1:]), masked_mean(x[1:], None)))


def check_label_weighted_loss(spec) -> None:
    """decisions.md 2026-09-15: uniform must be the old path exactly; the weighted
    formula must be sum a*l / sum a; inv_freq must come from the training split."""
    print("\n== label-weighted task loss ==")
    import torch.nn.functional as F
    g = torch.Generator().manual_seed(0)
    pred = torch.randn(37, generator=g)
    y = torch.clamp(torch.randn(37, generator=g) * 1.5, -3, 3)
    for loss, ref in (("l1", F.l1_loss(pred, y)), ("mse", F.mse_loss(pred, y)),
                      ("huber", F.huber_loss(pred, y, delta=1.0))):
        got = task_losses.task_loss(pred, y, loss, "uniform")
        check(f"uniform x {loss} is bit-identical to torch's mean {loss}",
              torch.equal(got, ref), f"{got.item()!r} vs {ref.item()!r}")
    a = 1.0 + 0.5 * y.abs()
    want = (a * (pred - y).abs()).sum() / a.sum()
    got = task_losses.task_loss(pred, y, "l1", "abs", k=0.5)
    check("abs x l1 equals sum a|e| / sum a", torch.allclose(got, want))
    edge = torch.tensor([-2.0, -1.999, 0.0, 1.999, 2.0, 3.0])
    w = task_losses.label_weights(edge, "tail", 1.0, None)
    check("tail weights |y|>=2 (inclusive) and nothing else",
          w.tolist() == [2.0, 1.0, 1.0, 1.0, 2.0, 2.0], f"{w.tolist()}")
    check("Acc-7 bins: round, clip to [-3, 3], shift to 0..6",
          task_losses.label_bins(torch.tensor([-3.4, -2.6, -0.4, 0.4, 2.6, 3.0])).tolist()
          == [0, 0, 3, 3, 6, 6])
    train = MMSADataset(spec, "train", aligned=False).labels
    table = task_losses.inv_freq_table(train)
    mean_w = table[task_losses.label_bins(train.float())].mean().item()
    counts = torch.bincount(task_losses.label_bins(train.float()), minlength=7)
    check("inv_freq weights average to 1 over the training split",
          abs(mean_w - 1.0) < 1e-5, f"mean {mean_w:.6f}")
    check("inv_freq: the rarer bin gets the larger weight",
          bool(((counts[:, None] < counts[None, :]) <= (table[:, None] > table[None, :])).all()),
          f"counts {counts.tolist()} table {[round(v, 3) for v in table.tolist()]}")


def check_metrics() -> None:
    print("\n== metrics ==")
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(200):
        n = int(rng.integers(20, 200))
        y_true = rng.choice([-3, -2.4, -1, -0.5, 0, 0.6, 1, 2, 3], size=n)
        y_pred = y_true + rng.normal(0, 1.2, size=n)
        m = eval_sentiment(y_pred, y_true)
        nz = y_true != 0
        ref = {
            "mae": np.abs(y_pred - y_true).mean(),
            "corr": np.corrcoef(y_pred, y_true)[0, 1],
            # rounding before clipping, i.e. the opposite order to metrics.py —
            # if the two ever disagree, one of them is wrong
            "acc7": (np.clip(np.rint(y_pred), -3, 3) == np.clip(np.rint(y_true), -3, 3)).mean(),
            "acc5": (np.clip(np.rint(y_pred), -2, 2) == np.clip(np.rint(y_true), -2, 2)).mean(),
            "acc2_has0": ((y_pred >= 0) == (y_true >= 0)).mean(),
            "acc2_non0": ((y_pred[nz] > 0) == (y_true[nz] > 0)).mean(),
        }
        worst = max(worst, max(abs(m[k] - v) for k, v in ref.items()))
    check("200 random cases match an independent implementation", worst < 1e-12,
          f"max deviation {worst:.2e}")

    perfect = eval_sentiment(np.array([1.0, -1.0, 2.0]), np.array([1.0, -1.0, 2.0]))
    check("perfect predictions give mae 0, acc 1, f1 1",
          perfect["mae"] == 0 and perfect["acc2_non0"] == 1 and perfect["f1_non0"] == 1)
    inverted = eval_sentiment(np.array([-1.0, 1.0]), np.array([1.0, -1.0]))
    check("inverted predictions give acc2 0", inverted["acc2_non0"] == 0)
    constant = eval_sentiment(np.ones(10), np.arange(10, dtype=float))
    check("a constant prediction gives corr 0 rather than NaN", constant["corr"] == 0.0)
    flat_truth = eval_sentiment(np.arange(10, dtype=float), np.ones(10))
    check("a constant ground truth gives corr 0 rather than NaN", flat_truth["corr"] == 0.0)


def check_summary_convention() -> None:
    print("\n== multi-seed summary ==")
    values = [0.94, 1.02, 0.97, 0.99, 1.05]
    runs = [
        RunResult(model="m", dataset="d", seed=i, best_epoch=1, best_valid_score=0.0,
                  select_on="mae", test={k: v for k in METRIC_KEYS},
                  valid={}, test_pred_sha256_16="")
        for i, v in enumerate(values)
    ]
    stats = summarize(runs)["mae"]
    check("summary std is the sample std (ddof=1), not numpy's ddof=0 default",
          abs(stats["std"] - float(np.std(values, ddof=1))) < 1e-12
          and abs(stats["std"] - float(np.std(values, ddof=0))) > 1e-6,
          f"ddof=1 {np.std(values, ddof=1):.6f} vs ddof=0 {np.std(values, ddof=0):.6f}")
    check("a single run reports std 0 rather than NaN",
          summarize(runs[:1])["mae"]["std"] == 0.0)


def check_aggregate_statistics() -> None:
    """The two statistics the aggregate verdict rests on.

    A bug here would not look like a bug: it would look like a conclusion about
    whether this project is level with its reference. Both are checked against
    values that can be worked out by hand.
    """
    print("\n== aggregate acceptance statistics ==")
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    from aggregate_acceptance import binomial_two_sided, normal_two_sided, test

    # Five coin flips: P(0 or 5 worse) = 2/32.
    check("sign test, most extreme case", abs(binomial_two_sided(5, 5) - 2 / 32) < 1e-12,
          f"{binomial_two_sided(5, 5):.6f}")
    # 4 of 5 is P(>=4 worse) + P(<=1 worse) = (5+1)*2/32.
    check("sign test, one off the extreme",
          abs(binomial_two_sided(4, 5) - 12 / 32) < 1e-12,
          f"{binomial_two_sided(4, 5):.6f}")
    check("sign test is symmetric",
          all(abs(binomial_two_sided(i, 7) - binomial_two_sided(7 - i, 7)) < 1e-12
              for i in range(8)))
    check("sign test at an even split is 1.0", binomial_two_sided(3, 6) == 1.0)
    check("two-sided normal p at z=1.96 is 0.05",
          abs(normal_two_sided(1.96) - 0.05) < 5e-4, f"{normal_two_sided(1.96):.6f}")

    # Stouffer combines k identical z's into z*sqrt(k) — the whole point of the
    # statistic, and the thing that makes a consistent small bias visible.
    rows = [{"gap": 1.0, "z": 1.0} for _ in range(9)]
    combined = test(rows)
    check("Stouffer combines nine z=1 into Z=3", abs(combined["Z"] - 3.0) < 1e-12,
          f"Z={combined['Z']:.4f}")
    check("opposing z's cancel",
          abs(test([{"gap": 1.0, "z": 2.0}, {"gap": -1.0, "z": -2.0}])["Z"]) < 1e-12)
    check("worse-count follows the gap's sign, not z's magnitude",
          test([{"gap": 1e-9, "z": 0.001}, {"gap": -5.0, "z": -9.0}])["worse"] == 1)


def check_loader_order(spec) -> None:
    print("\n== evaluation ordering ==")
    test = MMSADataset(spec, "test")
    seq = DataLoader(test, batch_size=32, shuffle=False)
    labels = torch.cat([b["label"] for b in seq]).numpy()
    check("eval loader yields samples in dataset order (predictions stay aligned "
          "with ids)", np.array_equal(labels, test.labels.numpy()))


def check_pickle_cache(spec) -> None:
    print("\n== feature cache ==")
    load_pickle.cache_clear()
    load_pickle(spec.aligned_pkl)
    load_pickle(str(spec.aligned_pkl))
    size = load_pickle.cache_info().currsize
    check("str and Path for the same file share one cache entry", size == 1,
          f"currsize={size}; each entry holds a ~400MB pickle")


def check_beats_trivial(spec) -> None:
    print("\n== sanity floor ==")
    train, test = MMSADataset(spec, "train"), MMSADataset(spec, "test")
    y_train, y_test = train.labels.numpy(), test.labels.numpy()
    floors = {
        "predict 0": np.zeros_like(y_test),
        "predict train mean": np.full_like(y_test, y_train.mean()),
        "predict train median": np.full_like(y_test, float(np.median(y_train))),
    }
    for name, pred in floors.items():
        m = eval_sentiment(pred, y_test)
        print(f"       {name:22s} mae={m['mae']:.4f} acc2_non0={m['acc2_non0']:.4f}")
    print("       (any trained model must clear these)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mosi")
    args = ap.parse_args()
    spec = get_dataset_spec(args.dataset)
    print(f"invariant checks on {spec.name}")

    check_spec_integrity(spec)
    check_label_conventions(spec)
    check_padding_conventions(spec)
    check_encoder_masking()
    check_pooling()
    check_metrics()
    check_label_weighted_loss(spec)
    check_summary_convention()
    check_aggregate_statistics()
    check_loader_order(spec)
    check_pickle_cache(spec)
    check_beats_trivial(spec)

    if FAILURES:
        print(f"\n{len(FAILURES)} FAILED: {FAILURES}")
        sys.exit(1)
    print("\nall invariants hold")


if __name__ == "__main__":
    main()
