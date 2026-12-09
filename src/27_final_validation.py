from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_pinball_loss
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"

sys.path.insert(0, str(ROOT / "tools"))
from score import score

start = time.time()

SAVE = OUTPUT / "final_validation"
SAVE.mkdir(parents=True, exist_ok=True)


# 1. 数据读取函数

def load_data(dataset):

    truth = pd.read_csv(
        DATA / dataset / "val_truth.csv",
        dtype={"pkg_no": str}
    )

    pred = pd.read_parquet(
        OUTPUT / dataset / "frozen" /
        "predictions.parquet"
    )

    pred["pkg_no"] = pred["pkg_no"].astype(str)

    assert truth["pkg_no"].is_unique
    assert pred["pkg_no"].is_unique
    assert len(truth) == len(pred)

    m = truth.merge(
        pred,
        on="pkg_no",
        how="left",
        validate="one_to_one"
    )

    assert m["E04_ensemble"].notna().all()

    return m


# 2. 首先仅加载校准集

cal = load_data("calibration")

assert len(cal) == 708119

y_cal = cal["y_total_hours"].to_numpy()

base_cal = cal["E04_ensemble"].to_numpy()

carrier_cal = cal["lgs_company_nm"].to_numpy()

groups = np.unique(carrier_cal)

residual = y_cal - base_cal

base_bias = (
    base_cal.mean() - y_cal.mean()
)

availability = pd.read_csv(
    OUTPUT / "24_calibration_availability.csv"
).set_index("lgs_company_nm")

distribution = {}

for g in groups:

    idx = carrier_cal == g

    e = np.sort(residual[idx])

    candidate_n = int(
        availability.loc[g, "candidate_n"]
    )

    available_n = int(
        availability.loc[g, "available_n"]
    )

    assert available_n == len(e)

    distribution[g] = {

        "residual": e,

        "n": len(e),

        "weight": len(e) / len(cal),

        "candidate_n": candidate_n,

        "missing_n": candidate_n - len(e),

        "min_base": base_cal[idx].min()
    }


# 3. Exact校准

def quantile_calibration(
    r_target=0.90,
    s_target=0.03
):

    shifts = {}

    for g, info in distribution.items():

        e = info["residual"]

        q_on = np.quantile(
            e, r_target, method="higher"
        )

        q_sev = np.quantile(
            e, 1 - s_target, method="higher"
        ) - 24

        shifts[g] = max(
            q_on,
            q_sev,
            0.001 - info["min_base"]
        )

    return shifts


# 4. 快速评分函数

def fast_score(shifts, conservative=False):

    bias = base_bias

    pen_on = 0.0
    pen_sev = 0.0

    for g, info in distribution.items():

        e = info["residual"]
        n = info["n"]

        delta = shifts[g]

        bias += info["weight"] * delta

        n_ontime = np.searchsorted(
            e, delta, side="right"
        )

        n_severe = n - np.searchsorted(
            e, delta + 24, side="right"
        )

        if conservative:

            r = (
                n_ontime
                / info["candidate_n"]
            )

            s = (
                n_severe + info["missing_n"]
            ) / info["candidate_n"]

        else:

            r = n_ontime / n
            s = n_severe / n

        pen_on += (
            500 * max(0, 0.90 - r)
        )

        pen_sev += (
            500 * max(0, s - 0.03)
        )

    return abs(bias) + pen_on + pen_sev


# 5. 官方评分函数优化

def optimize(initial, conservative=False):

    shifts = initial.copy()

    lower = {
        g: max(
            initial[g] - 48,
            0.001 - distribution[g]["min_base"]
        )
        for g in groups
    }

    upper = {
        g: initial[g] + 48
        for g in groups
    }

    best = fast_score(
        shifts, conservative
    )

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
                        conservative
                    )

                    if current < local_best - 1e-9:

                        local_best = current
                        local_delta = float(delta)

                shifts[g] = local_delta

                if local_best < best - 1e-9:

                    best = local_best
                    improved = True

            print(
                f"Conservative={conservative}, "
                f"Step={step}, "
                f"Epoch={epoch + 1}, "
                f"Objective={best:.4f}"
            )

            if not improved:
                break

    return shifts


# 6. 校准参数估计

exact = quantile_calibration()

buffer1 = quantile_calibration(
    0.91, 0.025
)

print("\n===== Standard Optimization =====")

optimized = optimize(
    exact,
    conservative=False
)

print("\n===== Conservative Optimization =====")

conservative = optimize(
    exact,
    conservative=True
)

strategies = {

    "S00_Original": {
        g: 0.0 for g in groups
    },

    "S01_Exact": exact,

    "S02_Buffer1": buffer1,

    "S04_Optimized": optimized,

    "S05_Optimized_Buffer2h": {
        g: optimized[g] + 2
        for g in groups
    },

    "S06_Censoring_Sensitivity":
        conservative
}

PRIMARY = "S04_Optimized"


# 7. 在读取Fold2标签之前保存校准参数

shift_records = []

for strategy, shifts in strategies.items():

    for g, delta in shifts.items():

        shift_records.append({

            "strategy": strategy,

            "lgs_company_nm": g,

            "delta": delta,

            "exact_delta": exact[g],

            "delta_vs_exact":
                delta - exact[g]
        })

shift_table = pd.DataFrame(shift_records)

shift_table.to_csv(
    SAVE / "27_frozen_shifts.csv",
    index=False
)

print("\n===== Frozen Carrier Shifts =====")

print(
    shift_table.pivot(
        index="lgs_company_nm",
        columns="strategy",
        values="delta"
    ).round(4).to_string()
)

print(f"\nPrimary strategy: {PRIMARY}")

print(
    "Calibration parameters frozen "
    "before loading Fold2 truth."
)


# 8. 预测调整函数

def apply_shifts(data, shifts):

    pred = data[
        "E04_ensemble"
    ].to_numpy(dtype=np.float64)

    delta = data[
        "lgs_company_nm"
    ].map(shifts).to_numpy(dtype=np.float64)

    assert np.isfinite(delta).all()

    return np.maximum(
        pred + delta, 0.001
    )


# 9. 校准集评分核验

pred_exact = apply_shifts(
    cal, exact
)

official_A = score(
    cal["lgs_company_nm"],
    cal["y_total_hours"],
    pred_exact
)["A"]

difference = abs(
    official_A - fast_score(exact)
)

print(
    f"\nFast score verification: "
    f"{difference:.10f}"
)

assert difference < 0.01


# 10. 校准集成绩

cal_results = []

for strategy, shifts in strategies.items():

    pred = apply_shifts(cal, shifts)

    result = score(
        cal["lgs_company_nm"],
        cal["y_total_hours"],
        pred
    )

    cal_results.append({

        "strategy": strategy,

        "mean_y": y_cal.mean(),

        "mean_T": pred.mean(),

        **result,

        "sensitivity_objective":
            fast_score(
                shifts,
                conservative=True
            )
    })

cal_results = pd.DataFrame(
    cal_results
)

cal_results.to_csv(
    SAVE / "27_calibration_results.csv",
    index=False
)

print("\n===== Calibration Results =====")

print(
    cal_results.round(4).to_string(index=False)
)


# 11. 正式读取Fold2标签

print("\n===== Final Fold2 Evaluation =====")

fold2 = load_data("fold2")

assert len(fold2) == 904093

y = fold2[
    "y_total_hours"
].to_numpy()

carrier = fold2["lgs_company_nm"]

assert set(carrier.unique()) == set(groups)

print(f"Fold2 rows: {len(fold2):,}")

print(f"True mean: {y.mean():.4f}")


# 12. 基础预测模型评价

mean_pred = fold2[
    "M01_total_mean"
].to_numpy()

print("\n===== Frozen Mean Model =====")

print(
    f"MAE: "
    f"{mean_absolute_error(y, mean_pred):.4f}"
)

print(
    f"RMSE: "
    f"{np.sqrt(mean_squared_error(y, mean_pred)):.4f}"
)

print(
    f"Pred mean: {mean_pred.mean():.4f}"
)

print(
    f"Signed bias: "
    f"{mean_pred.mean() - y.mean():.4f}"
)

quantile_models = [

    ("M02_total_p90", 0.90),

    ("M03_total_p97", 0.97),

    ("M05_remaining_p90", 0.90),

    ("M06_remaining_p97", 0.97)
]

quantile_records = []

for name, alpha in quantile_models:

    pred = fold2[name].to_numpy()

    result = score(
        carrier, y, pred
    )

    quantile_records.append({

        "model": name,

        "alpha": alpha,

        "pinball": mean_pinball_loss(
            y, pred, alpha=alpha
        ),

        "coverage_pct":
            (y <= pred).mean() * 100,

        **result
    })

quantile_table = pd.DataFrame(
    quantile_records
)

print("\n===== Frozen Quantile Models =====")

print(
    quantile_table.round(4)
    .to_string(index=False)
)

quantile_table.to_csv(
    SAVE / "27_quantile_results.csv",
    index=False
)


# 13. 最终履约策略对比

results = []
details = []

for strategy, shifts in strategies.items():

    pred = apply_shifts(
        fold2, shifts
    )

    assert np.isfinite(pred).all()
    assert (pred > 0).all()

    result = score(
        carrier, y, pred
    )

    results.append({

        "strategy": strategy,

        "mean_y": y.mean(),

        "mean_T": pred.mean(),

        "signed_bias":
            pred.mean() - y.mean(),

        "ontime_pct":
            (y <= pred).mean() * 100,

        "severe_pct":
            (y - pred > 24).mean() * 100,

        **result
    })

    for g in groups:

        idx = (
            carrier.to_numpy() == g
        )

        r = (
            y[idx] <= pred[idx]
        ).mean()

        s = (
            y[idx] - pred[idx] > 24
        ).mean()

        details.append({

            "strategy": strategy,

            "lgs_company_nm": g,

            "n": idx.sum(),

            "delta": shifts[g],

            "mean_y": y[idx].mean(),

            "mean_T": pred[idx].mean(),

            "ontime_pct": r * 100,

            "severe_pct": s * 100,

            "pen_ontime":
                500 * max(0, 0.90 - r),

            "pen_severe":
                500 * max(0, s - 0.03)
        })

    pd.DataFrame({

        "pkg_no": fold2["pkg_no"],

        "pred_hours": pred

    }).to_csv(

        SAVE / f"{strategy}.csv",

        index=False
    )


# 14. 输出最终成绩

results = pd.DataFrame(results)

details = pd.DataFrame(details)

results.to_csv(
    SAVE / "27_fold2_results.csv",
    index=False
)

details.to_csv(
    SAVE / "27_fold2_carrier_details.csv",
    index=False
)

print("\n===== Fold2 Final Results =====")

print(
    results.round(4)
    .to_string(index=False)
)

print("\n===== Preselected Primary Strategy =====")

primary = results[
    results["strategy"] == PRIMARY
]

print(
    primary.round(4)
    .to_string(index=False)
)

print("\n===== Primary Carrier Details =====")

print(
    details[
        details["strategy"] == PRIMARY
    ].drop(columns="strategy")
    .round(4).to_string(index=False)
)

print(
    f"\nTotal elapsed: "
    f"{time.time() - start:.2f} seconds"
)