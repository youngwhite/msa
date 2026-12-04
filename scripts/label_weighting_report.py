"""Read the label-weighting factorial and apply its pre-registered criterion.

    .venv/bin/python scripts/label_weighting_report.py     # writes docs/label_weighting.json

The design is in docs/decisions.md: 2026-09-15 for the grid, and the 2026-12-04
addendum for the constants and the criterion, spelled out. Both were written
before any arm ran, and this script was written before any result existed. If a
result tempts you to change the criterion here, that is exactly the change the
pre-registration exists to stop.

Primary family (22 tests): each of the 11 new cells against `lw_uniform_l1`, on
validation MAE (lower) and validation Corr (higher). One-sided Welch, BH at
q=0.10 over all 22. "Detected" means BH-significant and, for MAE, an improvement
of at least the registered MDE (0.0095).

The contrastive line: `lw_contrast_on` against the same control, reported apart
and kept out of the family. Every cell detected in the primary family is then
tested against `lw_contrast_on` (secondary family, BH within itself).

Exploratory, not a criterion: a two-way ANOVA (loss x weighting) on validation
MAE over the 12 contrast-off cells. Test-set metrics are descriptive only.
"""

from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _stats import benjamini_hochberg, read_group, welch_one_sided  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"
OUT_PATH = ROOT / "docs" / "label_weighting.json"

N_SEEDS = 20
Q = 0.10
MDE_MAE = 0.0095
WEIGHTINGS = ("uniform", "abs", "inv_freq", "tail")
LOSSES = ("l1", "mse", "huber")
CONTROL = "lw_uniform_l1"
CONTRAST = "lw_contrast_on"


def cell(weighting: str, loss: str) -> str:
    return f"lw_{weighting}_{loss}"


def loss_terms(group: str) -> dict[str, float]:
    """Mean over seeds of each recorded loss term at the selected epoch."""
    sums: dict[str, list[float]] = {}
    for path in sorted((OUTPUTS / group).glob("seed*/result.json")):
        result = json.loads(path.read_text())
        best = next(r for r in result["history"] if r["epoch"] == result["best_epoch"])
        for key, value in best.items():
            if key.startswith(("loss_", "contrib_")) or key == "train_loss":
                sums.setdefault(key, []).append(value)
    return {k: float(np.mean(v)) for k, v in sorted(sums.items())}


def test_metrics(group: str) -> dict[str, dict[str, float]]:
    values: dict[str, list[float]] = {}
    for path in sorted((OUTPUTS / group).glob("seed*/result.json")):
        for key, value in json.loads(path.read_text())["test"].items():
            values.setdefault(key, []).append(value)
    return {k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))}
            for k, v in values.items() if k in ("mae", "corr", "acc2_non0", "acc7")}


def two_way_anova(groups: dict[str, dict]) -> dict:
    """Balanced two-way ANOVA on validation MAE. Exploratory."""
    from scipy import stats

    y = {(w, loss): np.array(groups[cell(w, loss)]["valid"]["mae"]["per_seed"])
         for w, loss in product(WEIGHTINGS, LOSSES)}
    n = N_SEEDS
    grand = np.mean(np.concatenate(list(y.values())))
    mw = {w: np.mean(np.concatenate([y[w, loss] for loss in LOSSES])) for w in WEIGHTINGS}
    ml = {loss: np.mean(np.concatenate([y[w, loss] for w in WEIGHTINGS])) for loss in LOSSES}
    ss_w = n * len(LOSSES) * sum((mw[w] - grand) ** 2 for w in WEIGHTINGS)
    ss_l = n * len(WEIGHTINGS) * sum((ml[loss] - grand) ** 2 for loss in LOSSES)
    ss_cells = n * sum((y[k].mean() - grand) ** 2 for k in y)
    ss_int = ss_cells - ss_w - ss_l
    ss_err = sum(((y[k] - y[k].mean()) ** 2).sum() for k in y)
    df_w, df_l = len(WEIGHTINGS) - 1, len(LOSSES) - 1
    df_int, df_err = df_w * df_l, len(y) * (n - 1)
    ms_err = ss_err / df_err
    out = {}
    for name, ss, df in (("weighting", ss_w, df_w), ("loss", ss_l, df_l),
                         ("interaction", ss_int, df_int)):
        f = (ss / df) / ms_err
        out[name] = {"F": float(f), "df": [df, df_err], "p": float(stats.f.sf(f, df, df_err))}
    out["marginal_valid_mae"] = {"weighting": {w: float(v) for w, v in mw.items()},
                                 "loss": {k: float(v) for k, v in ml.items()}}
    return out


def main() -> None:
    names = [cell(w, loss) for w, loss in product(WEIGHTINGS, LOSSES)] + [CONTRAST]
    groups = {g: read_group(OUTPUTS / g, N_SEEDS) for g in names}
    missing = [g for g, v in groups.items() if v is None]
    if missing:
        raise SystemExit(f"incomplete arms (need {N_SEEDS} seeds each): {missing}")

    control = groups[CONTROL]["valid"]
    candidates = [g for g in names if g not in (CONTROL, CONTRAST)]

    tests = []
    for g in candidates:
        for metric in ("mae", "corr"):
            r = welch_one_sided(groups[g]["valid"][metric]["per_seed"],
                                control[metric]["per_seed"], metric)
            tests.append({"group": g, "metric": metric, **r})
    rejected = benjamini_hochberg([t["p_one_sided"] for t in tests], Q)
    for t, rej in zip(tests, rejected, strict=True):
        t["bh_significant"] = rej
        big_enough = t["improvement"] >= MDE_MAE if t["metric"] == "mae" else True
        t["detected"] = bool(rej and big_enough)
        t["verdict"] = ("detected" if t["detected"]
                        else "significant, below MDE" if rej else "not detected")

    contrast_line = {m: welch_one_sided(groups[CONTRAST]["valid"][m]["per_seed"],
                                        control[m]["per_seed"], m) for m in ("mae", "corr")}

    detected = [t for t in tests if t["detected"]]
    secondary = []
    for t in detected:
        r = welch_one_sided(groups[t["group"]]["valid"][t["metric"]]["per_seed"],
                            groups[CONTRAST]["valid"][t["metric"]]["per_seed"], t["metric"])
        secondary.append({"group": t["group"], "metric": t["metric"], **r})
    for s, rej in zip(secondary, benjamini_hochberg([s["p_one_sided"] for s in secondary], Q),
                      strict=True):
        s["beats_contrastive"] = rej

    report = {
        "design": "docs/decisions.md 2026-09-15 + 2026-12-04 addendum",
        "n_seeds": N_SEEDS, "seeds": groups[CONTROL]["seeds"], "q": Q, "mde_mae": MDE_MAE,
        "arms": {g: {"valid": {m: {k: v[m][k] for k in ("mean", "sd")}
                               for m in ("mae", "corr")} if (v := groups[g]["valid"]) else None,
                     "test": test_metrics(g), "loss_terms_at_best_epoch": loss_terms(g)}
                 for g in names},
        "primary": tests,
        "contrastive_line": contrast_line,
        "secondary_vs_contrastive": secondary,
        "exploratory_anova_valid_mae": two_way_anova(groups),
    }
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    print(f"control {CONTROL}: valid MAE {control['mae']['mean']:.4f} ± {control['mae']['sd']:.4f}"
          f"  Corr {control['corr']['mean']:.4f} ± {control['corr']['sd']:.4f}")
    print(f"{'arm':22s} {'metric':6s} {'mean':>8s} {'improve':>9s} {'p':>8s}  verdict")
    for t in tests:
        mean = groups[t["group"]]["valid"][t["metric"]]["mean"]
        print(f"{t['group']:22s} {t['metric']:6s} {mean:8.4f} {t['improvement']:+9.4f} "
              f"{t['p_one_sided']:8.4f}  {t['verdict']}")
    for m, r in contrast_line.items():
        print(f"{CONTRAST:22s} {m:6s} {groups[CONTRAST]['valid'][m]['mean']:8.4f} "
              f"{r['improvement']:+9.4f} {r['p_one_sided']:8.4f}  "
              "(contrastive line, outside family)")
    for s in secondary:
        print(f"  vs contrastive: {s['group']} {s['metric']} {s['improvement']:+.4f} "
              f"p={s['p_one_sided']:.4f} beats={s['beats_contrastive']}")
    a = report["exploratory_anova_valid_mae"]
    print("exploratory ANOVA (valid MAE): " + ", ".join(
        f"{k} F={a[k]['F']:.2f} p={a[k]['p']:.3f}" for k in ("weighting", "loss", "interaction")))
    print(f"\nwrote {OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
