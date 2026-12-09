from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"

sys.path.insert(0, str(ROOT / "tools"))

from score import score


# 1. 读取统计模型预测

def load_data(dataset, method):

    truth = pd.read_csv(
        DATA / dataset / "val_truth.csv",
        dtype={"pkg_no": str}
    )

    pred = pd.read_csv(
        OUTPUT / dataset / f"{method}.csv",
        dtype={"pkg_no": str}
    )

    assert truth["pkg_no"].is_unique
    assert pred["pkg_no"].is_unique
    assert len(truth) == len(pred)

    m = truth.merge(
        pred,
        on="pkg_no",
        validate="one_to_one"
    )

    assert len(m) == len(truth)
    assert np.isfinite(m["pred_hours"]).all()

    return m


# 2. 服务商残差校准

def fit_calibration(data):

    data = data.copy()

    data["residual"] = (
        data["y_total_hours"]
        - data["pred_hours"]
    )

    shifts = {}

    for g, group in data.groupby("lgs_company_nm"):

        e = group["residual"].to_numpy()

        q90 = np.quantile(
            e, 0.90, method="higher"
        )

        q97 = np.quantile(
            e, 0.97, method="higher"
        )

        shifts[g] = max(q90, q97 - 24)

    return shifts


def apply_calibration(data, shifts):

    delta = data["lgs_company_nm"].map(shifts)

    assert delta.notna().all()

    pred = data["pred_hours"] + delta

    return np.maximum(pred, 0.001)


# 3. 评价函数

def evaluate(data, pred, method):

    y = data["y_total_hours"]

    result = score(
        data["lgs_company_nm"],
        y,
        pred
    )

    return {
        "method": method,
        "mean_y": y.mean(),
        "mean_T": np.mean(pred),
        "ontime_pct": (y <= pred).mean() * 100,
        "severe_pct": (y - pred > 24).mean() * 100,
        **result
    }


# 4. 统计模型对照

methods = [
    "B02_global_p97",
    "B03_carrier_total",
    "B04_channel_total",
    "B08_province_remaining"
]

results = []

for method in methods:

    # 先在历史校准集上估计参数

    cal = load_data(
        "calibration", method
    )

    shifts = fit_calibration(cal)

    # 再应用于Fold2

    val = load_data(
        "fold2", method
    )

    original = val["pred_hours"].to_numpy()

    calibrated = apply_calibration(
        val, shifts
    )

    results.append(
        evaluate(
            val,
            original,
            method
        )
    )

    results.append(
        evaluate(
            val,
            calibrated,
            method + "_SafeExact"
        )
    )


# 5. 加入冻结的LightGBM方案

ml = pd.read_csv(
    OUTPUT / "final_validation" /
    "27_fold2_results.csv"
)

for strategy in [
    "S00_Original",
    "S01_Exact",
    "S04_Optimized"
]:

    row = ml[
        ml["strategy"] == strategy
    ].iloc[0]

    results.append({
        "method": "E04_" + strategy,
        "mean_y": row["mean_y"],
        "mean_T": row["mean_T"],
        "ontime_pct": row["ontime_pct"],
        "severe_pct": row["severe_pct"],
        "ME": row["ME"],
        "pen_ontime": row["pen_ontime"],
        "pen_severe": row["pen_severe"],
        "B": row["B"],
        "A": row["A"]
    })


# 6. 输出最终对照结果

results = pd.DataFrame(results)

baseline_A = results.loc[
    results["method"] == "B04_channel_total",
    "A"
].iloc[0]

results["improvement_vs_B04_pct"] = (
    (baseline_A - results["A"])
    / baseline_A * 100
)

results = results.sort_values("A")

print("\n===== Final Fair Baseline Comparison =====")

print(
    results.round(4).to_string(index=False)
)

results.to_csv(
    OUTPUT / "28_final_baseline_comparison.csv",
    index=False
)