"""QKV 门控消融的报告：`gate_strength=1.0` 对 `0.0`（= 发布版 ALMT）。

判据在运行前定稿于 `docs/decisions.md` 2026-09-12，这里只执行，不解释。
唯一与预注册不同的一点**必须显式报出**：MDE 当时是用旧机器 `almt_mosi` 的
seed 标准差（0.0143）估的，而本机对照臂实测是 0.0297，所以真实检出力只有
预注册时以为的一半左右。这里按**实测标准差**算 MDE，而不是沿用预注册的数字
——事后把门槛往下调是改口径，把门槛按实测往上抬不是。
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _stats import benjamini_hochberg, minimum_detectable_effect, welch_one_sided  # noqa: E402

CONTROL, CANDIDATE = "almt_gate_off", "almt_gate_on"
METRICS = ("mae", "corr")
SEEDS = list(range(200, 220))
Q = 0.10
PREREGISTERED_MDE = {"mae": 0.0114, "corr": 0.0046}


def read(group: str) -> dict[str, list[float]]:
    per_metric: dict[str, list[float]] = {m: [] for m in METRICS}
    seeds, dirty = [], 0
    for path in sorted(glob.glob(f"outputs/{group}/seed*/result.json")):
        result = json.loads(Path(path).read_text())
        dirty += bool(result["env"]["git"]["dirty"])
        best = next(h for h in result["history"] if h["epoch"] == result["best_epoch"])
        for metric in METRICS:
            per_metric[metric].append(best[f"valid_{metric}"])
        seeds.append(result["seed"])
    if dirty:
        print(f"  警告：{group} 有 {dirty} 个 seed 来自脏工作树（约定 3）", file=sys.stderr)
    if sorted(seeds) != SEEDS:
        print(f"  警告：{group} 的 seed 是 {len(seeds)} 个，预注册为 {len(SEEDS)} 个",
              file=sys.stderr)
    return per_metric


def main() -> int:
    control, candidate = read(CONTROL), read(CANDIDATE)
    print(f"QKV 门控 / ALMT / MOSI，seeds {SEEDS[0]}-{SEEDS[-1]}\n")
    print(f"{'臂':<26}{'valid MAE':>20}{'valid Corr':>20}")
    for name, data in ((f"{CONTROL}（= 发布版）", control),
                       (f"{CANDIDATE}（alpha=1.0）", candidate)):
        cells = "".join(f"{np.mean(data[m]):>12.4f} ±{np.std(data[m], ddof=1):<7.4f}"
                        for m in METRICS)
        print(f"{name:<26}{cells}")

    tests = []
    for metric in METRICS:
        result = welch_one_sided(candidate[metric], control[metric], metric)
        result["metric"] = metric
        tests.append(result)
    rejected = benjamini_hochberg([t["p_one_sided"] for t in tests], Q)

    print(f"\nWelch 单侧（门控更好）+ BH q={Q}，{len(tests)} 个检验")
    print(f"{'指标':<8}{'改进':>11}{'d':>8}{'p':>9}{'实测 MDE':>11}"
          f"{'预注册 MDE':>12}  判定")
    verdicts = []
    for test, keep in zip(tests, rejected, strict=True):
        metric = test["metric"]
        mde = minimum_detectable_effect(test["pooled_sd"], len(SEEDS))
        over_floor = test["improvement"] >= mde
        verdict = "检出" if (keep and over_floor) else "未检出"
        if keep and not over_floor:
            verdict += "（p 达标但效应低于 MDE）"
        verdicts.append(verdict.startswith("检出"))
        print(f"{metric:<8}{test['improvement']:>11.4f}{test['cohens_d']:>8.2f}"
              f"{test['p_one_sided']:>9.4f}{mde:>11.4f}"
              f"{PREREGISTERED_MDE[metric]:>12.4f}  {verdict}")

    print("\n双侧同报，方向本身是结论的一部分：")
    from scipy import stats
    for metric in METRICS:
        _, p_two = stats.ttest_ind(candidate[metric], control[metric], equal_var=False)
        delta = np.mean(candidate[metric]) - np.mean(control[metric])
        print(f"  {metric:<6}Δ={delta:+.4f}  p_two={p_two:.4f}")

    measured_sd = np.std(control["mae"], ddof=1)
    print(f"\n检出力说明：预注册的 MDE 取自旧机器 almt_mosi 的 seed 标准差 0.0143，"
          f"\n本机对照臂实测 {measured_sd:.4f}——真实检出力低于预注册时的估计。"
          f"\n这不改变判定，但任何「未检出」都必须连同实测 MDE 一起读。")
    return 0 if not any(verdicts) else 0


if __name__ == "__main__":
    raise SystemExit(main())
