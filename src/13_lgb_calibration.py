from pathlib import Path
import numpy as np
import pandas as pd
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"

sys.path.insert(0, str(ROOT / "tools"))
from score import score

start = time.time()

FOLD = "fold1"
FOLDER = DATA / FOLD

truth = pd.read_csv(
    FOLDER / "val_truth.csv",
    dtype={"pkg_no": str}
)

dates = pd.read_parquet(
    FOLDER / "val_features.parquet",
    columns=["pkg_no", "pay_time"]
)

dates["pkg_no"] = dates["pkg_no"].astype(str)
dates["pay_time"] = pd.to_datetime(dates["pay_time"])

truth = truth.merge(
    dates,
    on="pkg_no",
    validate="one_to_one"
)

assert len(truth) == 893260
assert truth["pay_time"].notna().all()

methods = [
    "B04_channel_total",
    "B08_province_remaining",
    "M03_total_p97",
    "M06_remaining_p97",
    "M07_total_joint",
    "M08_remaining_joint"
]

strategies = {
    "Exact": (0.90, 0.03),
    "Buffer_1": (0.91, 0.025),
    "Buffer_2": (0.92, 0.02)
}

results = []
shift_records = []


# 1. 估计服务商校准量

def fit_calibration(data, r_target, s_target):

    shifts = {}

    for carrier, group in data.groupby("lgs_company_nm"):

        residual = group["residual"].to_numpy()

        q_on = np.quantile(
            residual,
            r_target,
            method="higher"
        )

        q_sev = np.quantile(
            residual,
            1 - s_target,
            method="higher"
        ) - 24

        shifts[carrier] = max(q_on, q_sev)

    return shifts


# 2. 应用固定校准量

def apply_calibration(data, shifts):

    delta = (
        data["lgs_company_nm"]
        .map(shifts)
        .fillna(0)
    )

    return np.maximum(
        data["pred_hours"] + delta,
        0.001
    )


# 3. 官方评分

def evaluate(data, prediction, method,
             strategy, evaluation):

    result = score(
        data["lgs_company_nm"],
        data["y_total_hours"],
        prediction
    )

    results.append({
        "method": method,
        "strategy": strategy,
        "evaluation": evaluation,
        "n": len(data),
        "mean_y": data["y_total_hours"].mean(),
        "mean_T": np.mean(prediction),
        **result
    })


# 4. 校准量保存

def save_shifts(shifts, method,
                strategy, evaluation):

    for carrier, delta in shifts.items():

        shift_records.append({
            "method": method,
            "strategy": strategy,
            "evaluation": evaluation,
            "lgs_company_nm": carrier,
            "delta": delta
        })


# 5. 模型循环

for method in methods:

    print(f"\n===== {method} =====", flush=True)

    pred = pd.read_csv(
        OUTPUT / FOLD / f"{method}.csv",
        dtype={"pkg_no": str}
    )

    m = truth.merge(
        pred,
        on="pkg_no",
        validate="one_to_one"
    )

    assert len(m) == len(truth)
    assert np.isfinite(m["pred_hours"]).all()

    m["residual"] = (
        m["y_total_hours"] - m["pred_hours"]
    )

    # 实验A：完整Fold1开发集

    evaluate(
        m,
        m["pred_hours"],
        method,
        "Original",
        "Full_InSample"
    )

    for strategy, (r, s) in strategies.items():

        shifts = fit_calibration(m, r, s)

        calibrated = apply_calibration(
            m, shifts
        )

        evaluate(
            m,
            calibrated,
            method,
            strategy,
            "Full_InSample"
        )

        save_shifts(
            shifts,
            method,
            strategy,
            "Full_InSample"
        )

    # 实验B：前半段校准，后半段诊断

    calibration = m[
        m["pay_time"] < "2026-09-06"
    ].copy()

    holdout = m[
        m["pay_time"] >= "2026-09-06"
    ].copy()

    assert len(calibration) + len(holdout) == len(m)

    print(
        f"Calibration rows: {len(calibration):,}"
    )

    print(
        f"Holdout rows: {len(holdout):,}"
    )

    evaluate(
        holdout,
        holdout["pred_hours"],
        method,
        "Original",
        "Temporal_Transfer"
    )

    for strategy, (r, s) in strategies.items():

        shifts = fit_calibration(
            calibration, r, s
        )

        calibrated = apply_calibration(
            holdout, shifts
        )

        evaluate(
            holdout,
            calibrated,
            method,
            strategy,
            "Temporal_Transfer"
        )

        save_shifts(
            shifts,
            method,
            strategy,
            "Temporal_Transfer"
        )


# 6. 输出结果

results = pd.DataFrame(results)

columns = [
    "method",
    "strategy",
    "n",
    "mean_y",
    "mean_T",
    "ME",
    "pen_ontime",
    "pen_severe",
    "B",
    "A"
]

full = results[
    results["evaluation"] == "Full_InSample"
].sort_values("A")

transfer = results[
    results["evaluation"] == "Temporal_Transfer"
].sort_values("A")

print("\n===== Full Fold1 Calibration =====")

print(
    full[columns]
    .round(4)
    .to_string(index=False)
)

print("\n===== Temporal Transfer Results =====")

print(
    transfer[columns]
    .round(4)
    .to_string(index=False)
)

results.to_csv(
    OUTPUT / "13_lgb_calibration_results.csv",
    index=False
)

shifts = pd.DataFrame(shift_records)

shifts.to_csv(
    OUTPUT / "13_lgb_calibration_shifts.csv",
    index=False
)


# 7. 最优时间迁移方案明细

best = transfer.iloc[0]

print("\n===== Best Transfer Method =====")

print(best[columns].to_string())

best_shifts = shifts[
    (shifts["evaluation"] == "Temporal_Transfer")
    &
    (shifts["method"] == best["method"])
    &
    (shifts["strategy"] == best["strategy"])
]

print("\nCarrier Shifts:")

print(
    best_shifts[
        ["lgs_company_nm", "delta"]
    ].round(4).to_string(index=False)
)

print(
    f"\nTotal elapsed: {time.time() - start:.2f} seconds"
)