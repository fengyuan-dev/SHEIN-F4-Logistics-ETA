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

truth = pd.read_csv(
    DATA / FOLD / "val_truth.csv"
)

methods = [
    "B03_carrier_total",
    "B04_channel_total",
    "B05_province_total",
    "B06_carrier_remaining",
    "B07_channel_remaining",
    "B08_province_remaining"
]

# 不同风险控制目标
# 90%和3%为官方计罚线
# 其他组合用于测试安全余量

strategies = {
    "Exact": (0.90, 0.03),
    "Buffer_1": (0.91, 0.025),
    "Buffer_2": (0.92, 0.02)
}

results = []
details = []


def evaluate(m, prediction):

    return score(
        m["lgs_company_nm"],
        m["y_total_hours"],
        prediction
    )


for method in methods:

    print(f"\n===== {method} =====")

    pred = pd.read_csv(
        OUTPUT / FOLD / f"{method}.csv"
    )

    m = truth.merge(
        pred,
        on="pkg_no",
        validate="one_to_one"
    )

    assert len(m) == len(truth)

    m["residual"] = (
        m["y_total_hours"] - m["pred_hours"]
    )

    original = evaluate(m, m["pred_hours"])

    results.append({
        "method": method,
        "strategy": "Original",
        **original
    })

    print(f"Original A: {original['A']:.4f}")

    for strategy, (r_target, s_target) in strategies.items():

        shifts = []

        for carrier, group in m.groupby("lgs_company_nm"):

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

            delta = max(q_on, q_sev)

            shifts.append({
                "lgs_company_nm": carrier,
                "delta": delta
            })

        shifts = pd.DataFrame(shifts)

        delta = m["lgs_company_nm"].map(
            shifts.set_index("lgs_company_nm")["delta"]
        )

        calibrated = np.maximum(
            m["pred_hours"] + delta,
            0.001
        )

        result = evaluate(m, calibrated)

        results.append({
            "method": method,
            "strategy": strategy,
            **result
        })

        temp = m[[
            "lgs_company_nm",
            "y_total_hours"
        ]].copy()

        temp["pred_hours"] = calibrated

        temp["ontime"] = (
            temp["y_total_hours"]
            <= temp["pred_hours"]
        )

        temp["severe"] = (
            temp["y_total_hours"]
            - temp["pred_hours"] > 24
        )

        group = temp.groupby("lgs_company_nm").agg(
            n=("y_total_hours", "size"),
            mean_y=("y_total_hours", "mean"),
            mean_T=("pred_hours", "mean"),
            ontime_rate=("ontime", "mean"),
            severe_rate=("severe", "mean")
        ).reset_index()

        group = group.merge(
            shifts,
            on="lgs_company_nm"
        )

        group["method"] = method
        group["strategy"] = strategy

        details.append(group)

        print(
            f"{strategy}: "
            f"ME={result['ME']:.4f}, "
            f"OnTime={result['pen_ontime']:.4f}, "
            f"Severe={result['pen_severe']:.4f}, "
            f"A={result['A']:.4f}"
        )


# 汇总结果

results = pd.DataFrame(results)

results = results[[
    "method",
    "strategy",
    "ME",
    "pen_ontime",
    "pen_severe",
    "B",
    "A"
]].sort_values("A")

print("\n===== Calibration Results =====")
print(results.round(4).to_string(index=False))

results.to_csv(
    OUTPUT / "10_calibration_results.csv",
    index=False
)


# 输出最优校准方案的服务商明细

details = pd.concat(
    details,
    ignore_index=True
)

details.to_csv(
    OUTPUT / "10_calibration_details.csv",
    index=False
)

best = results[
    results["strategy"] != "Original"
].iloc[0]

best_detail = details[
    (details["method"] == best["method"])
    &
    (details["strategy"] == best["strategy"])
].copy()

best_detail["ontime_pct"] = (
    best_detail["ontime_rate"] * 100
)

best_detail["severe_pct"] = (
    best_detail["severe_rate"] * 100
)

print("\n===== Best Calibrated Method =====")

print(best.to_string())

print(best_detail[[
    "lgs_company_nm",
    "n",
    "delta",
    "mean_y",
    "mean_T",
    "ontime_pct",
    "severe_pct"
]].round(4).to_string(index=False))

print(
    f"\nTotal elapsed: {time.time() - start:.2f} seconds"
)