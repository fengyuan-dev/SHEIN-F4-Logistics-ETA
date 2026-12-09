from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"

sys.path.insert(0, str(ROOT / "tools"))

from score import score

start = time.time()

FOLDER = DATA / "fold1"
PRED = OUTPUT / "fold1"

SAVE = PRED / "optimization"
SAVE.mkdir(parents=True, exist_ok=True)


# 1. 读取验证集与融合预测结果

truth = pd.read_csv(
    FOLDER / "val_truth.csv",
    dtype={"pkg_no": str}
)

dates = pd.read_parquet(
    FOLDER / "val_features.parquet",
    columns=["pkg_no", "pay_time"]
)

dates["pkg_no"] = dates["pkg_no"].astype(str)

pred = pd.read_csv(
    PRED / "ensemble" / "best_transfer_raw.csv",
    dtype={"pkg_no": str}
)

m = truth.merge(
    dates,
    on="pkg_no",
    validate="one_to_one"
)

m = m.merge(
    pred,
    on="pkg_no",
    validate="one_to_one"
)

assert len(m) == 893260
assert m["pkg_no"].is_unique

m["pay_time"] = pd.to_datetime(m["pay_time"])

y = m["y_total_hours"].to_numpy(dtype=np.float64)

base = m["pred_hours"].to_numpy(dtype=np.float64)

carrier = m["lgs_company_nm"].to_numpy()

groups = np.unique(carrier)

residual = y - base

assert np.isfinite(base).all()
assert (base > 0).all()

full = np.ones(len(m), dtype=bool)

early = (
    m["pay_time"] < "2026-09-06"
).to_numpy()

late = ~early

print(f"Full rows: {full.sum():,}")
print(f"Calibration rows: {early.sum():,}")
print(f"Holdout rows: {late.sum():,}")


# 2. 建立残差分布

def build_distribution(mask):

    distribution = {}

    n_total = mask.sum()

    for g in groups:

        idx = mask & (carrier == g)

        e = np.sort(residual[idx])

        distribution[g] = {
            "residual": e,
            "n": len(e),
            "weight": len(e) / n_total,

            # 用于限制校准范围，
            # 保证预测仍然为正数
            "min_base": base[carrier == g].min()
        }

    return distribution


# 3. Exact与Buffer校准

def quantile_calibration(
    distribution,
    r_target=0.90,
    s_target=0.03
):

    shifts = {}

    for g, info in distribution.items():

        e = info["residual"]

        q_on = np.quantile(
            e,
            r_target,
            method="higher"
        )

        q_severe = np.quantile(
            e,
            1 - s_target,
            method="higher"
        ) - 24

        shifts[g] = max(
            q_on,
            q_severe,
            0.001 - info["min_base"]
        )

    return shifts


# 4. 快速计算评分

def fast_score(
    shifts,
    distribution,
    base_bias
):

    signed_bias = base_bias

    pen_ontime = 0.0
    pen_severe = 0.0

    for g, info in distribution.items():

        e = info["residual"]
        n = info["n"]
        delta = shifts[g]

        signed_bias += (
            info["weight"] * delta
        )

        r = np.searchsorted(
            e,
            delta,
            side="right"
        ) / n

        s = 1 - np.searchsorted(
            e,
            delta + 24,
            side="right"
        ) / n

        pen_ontime += (
            500 * max(0, 0.90 - r)
        )

        pen_severe += (
            500 * max(0, s - 0.03)
        )

    ME = abs(signed_bias)

    B = ME + pen_ontime

    A = B + pen_severe

    return {
        "ME": ME,
        "pen_ontime": pen_ontime,
        "pen_severe": pen_severe,
        "B": B,
        "A": A
    }


# 5. 应用校准并使用官方函数评分

def apply_shifts(shifts):

    adjusted = base.copy()

    for g, delta in shifts.items():

        adjusted[
            carrier == g
        ] += delta

    return np.maximum(adjusted, 0.001)


def evaluate(shifts, mask):

    adjusted = apply_shifts(shifts)

    return score(
        carrier[mask],
        y[mask],
        adjusted[mask]
    )


# 6. 坐标搜索优化
# 在Exact校准量附近寻找更优参数
# 不允许极端、不合理的承诺调整

def optimize(
    distribution,
    base_bias,
    initial
):

    shifts = initial.copy()

    lower = {}
    upper = {}

    for g in groups:

        lower[g] = max(
            initial[g] - 48,
            0.001 - distribution[g]["min_base"]
        )

        upper[g] = initial[g] + 48

    best = fast_score(
        shifts,
        distribution,
        base_bias
    )["A"]

    # 先粗搜索，再细搜索

    for step in [4.0, 1.0, 0.25]:

        for epoch in range(3):

            improved = False

            for g in groups:

                old = shifts[g]

                local_best = best
                local_delta = old

                candidates = np.unique(
                    np.append(
                        np.arange(
                            lower[g],
                            upper[g],
                            step
                        ),
                        [old, lower[g], upper[g]]
                    )
                )

                for delta in candidates:

                    shifts[g] = float(delta)

                    current = fast_score(
                        shifts,
                        distribution,
                        base_bias
                    )["A"]

                    if current < local_best - 1e-9:

                        local_best = current
                        local_delta = float(delta)

                shifts[g] = local_delta

                if local_best < best - 1e-9:

                    best = local_best

                    improved = True

            print(
                f"Step={step:.2f}, "
                f"Epoch={epoch + 1}, "
                f"A={best:.6f}"
            )

            if not improved:
                break

    return shifts


# 7. 运行完整开发集及时间迁移实验

results = []
shift_records = []
detail_records = []

experiments = [
    ("Full_InSample", full, full),
    ("Temporal_Transfer", early, late)
]

for name, fit_mask, eval_mask in experiments:

    print(f"\n===== {name} =====")

    distribution = build_distribution(
        fit_mask
    )

    base_bias = (
        base[fit_mask].mean()
        - y[fit_mask].mean()
    )

    original = {
        g: 0.0 for g in groups
    }

    exact = quantile_calibration(
        distribution,
        0.90,
        0.03
    )

    buffer1 = quantile_calibration(
        distribution,
        0.91,
        0.025
    )

    buffer2 = quantile_calibration(
        distribution,
        0.92,
        0.02
    )

    # 验证快速评分与官方评分一致

    fast = fast_score(
        exact,
        distribution,
        base_bias
    )

    official = evaluate(
        exact,
        fit_mask
    )

    difference = abs(
        fast["A"] - official["A"]
    )

    print(
        f"Fast score verification: "
        f"{difference:.10f}"
    )

    assert difference < 0.01

    # 官方A评分直接优化

    optimized = optimize(
        distribution,
        base_bias,
        exact
    )

    # 轻度安全余量：所有服务商增加2小时

    optimized_buffer = {
        g: optimized[g] + 2
        for g in groups
    }

    strategies = {

        "S00_Original": original,

        "S01_Exact": exact,

        "S02_Buffer1": buffer1,

        "S03_Buffer2": buffer2,

        "S04_Optimized": optimized,

        "S05_Optimized_Buffer2h":
            optimized_buffer
    }

    for strategy, shifts in strategies.items():

        fit_result = evaluate(
            shifts,
            fit_mask
        )

        eval_result = evaluate(
            shifts,
            eval_mask
        )

        results.append({

            "evaluation": name,

            "strategy": strategy,

            "fit_A": fit_result["A"],

            **eval_result
        })

        adjusted = apply_shifts(shifts)

        print(
            f"{strategy}: "
            f"Fit A={fit_result['A']:.4f}, "
            f"Eval A={eval_result['A']:.4f}, "
            f"ME={eval_result['ME']:.4f}, "
            f"OnTime={eval_result['pen_ontime']:.4f}, "
            f"Severe={eval_result['pen_severe']:.4f}"
        )

        for g in groups:

            idx = eval_mask & (carrier == g)

            delta = shifts[g]

            shift_records.append({
                "evaluation": name,
                "strategy": strategy,
                "lgs_company_nm": g,
                "delta": delta,
                "exact_delta": exact[g],
                "delta_vs_exact": delta - exact[g]
            })

            detail_records.append({
                "evaluation": name,
                "strategy": strategy,
                "lgs_company_nm": g,
                "n": idx.sum(),
                "delta": delta,
                "mean_y": y[idx].mean(),
                "mean_T": adjusted[idx].mean(),

                "ontime_pct":
                    (y[idx] <= adjusted[idx]).mean()
                    * 100,

                "severe_pct":
                    (y[idx] - adjusted[idx] > 24).mean()
                    * 100
            })


# 8. 汇总结果

results = pd.DataFrame(results)

shifts = pd.DataFrame(shift_records)

details = pd.DataFrame(detail_records)

results.to_csv(
    OUTPUT / "23_score_optimization_results.csv",
    index=False
)

shifts.to_csv(
    OUTPUT / "23_score_optimization_shifts.csv",
    index=False
)

details.to_csv(
    OUTPUT / "23_score_optimization_details.csv",
    index=False
)


for name in [
    "Full_InSample",
    "Temporal_Transfer"
]:

    subset = results[
        results["evaluation"] == name
    ].sort_values("A")

    print(f"\n===== {name} Results =====")

    print(subset[[
        "strategy",
        "fit_A",
        "ME",
        "pen_ontime",
        "pen_severe",
        "B",
        "A"
    ]].round(4).to_string(index=False))


# 9. 输出时间迁移诊断最优方案

transfer = results[
    results["evaluation"] == "Temporal_Transfer"
].sort_values("A")

best_strategy = transfer.iloc[0]["strategy"]

best_shifts = shifts[
    (shifts["evaluation"] == "Temporal_Transfer")
    &
    (shifts["strategy"] == best_strategy)
]

best_detail = details[
    (details["evaluation"] == "Temporal_Transfer")
    &
    (details["strategy"] == best_strategy)
]

print(f"\n===== Best Transfer: {best_strategy} =====")

print(
    best_shifts[[
        "lgs_company_nm",
        "exact_delta",
        "delta",
        "delta_vs_exact"
    ]].round(4).to_string(index=False)
)

print("\n===== Best Transfer Carrier Details =====")

print(
    best_detail[[
        "lgs_company_nm",
        "n",
        "mean_y",
        "mean_T",
        "ontime_pct",
        "severe_pct"
    ]].round(4).to_string(index=False)
)

best_shifts.to_csv(
    SAVE / "best_transfer_shifts.csv",
    index=False
)

best_map = dict(zip(
    best_shifts["lgs_company_nm"],
    best_shifts["delta"]
))

pd.DataFrame({
    "pkg_no": m["pkg_no"],
    "pred_hours": apply_shifts(best_map)
}).to_csv(
    SAVE / "best_transfer_predictions.csv",
    index=False
)

print(
    f"\nTotal elapsed: "
    f"{time.time() - start:.2f} seconds"
)