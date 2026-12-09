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

SAVE = OUTPUT / "submission"
SAVE.mkdir(parents=True, exist_ok=True)


# 1. 数据读取

def load_predictions(dataset):

    ml = pd.read_parquet(
        OUTPUT / dataset /
        "frozen" / "predictions.parquet"
    )

    ml["pkg_no"] = ml["pkg_no"].astype(str)

    stat = pd.read_csv(
        OUTPUT / dataset /
        "B08_province_remaining.csv",

        dtype={"pkg_no": str}
    )

    stat = stat.rename(columns={
        "pred_hours": "B08"
    })

    features = pd.read_parquet(
        DATA / dataset /
        "val_features.parquet",

        columns=[
            "pkg_no",
            "lgs_company_nm"
        ]
    )

    features["pkg_no"] = (
        features["pkg_no"].astype(str)
    )

    assert features["pkg_no"].is_unique
    assert ml["pkg_no"].is_unique
    assert stat["pkg_no"].is_unique

    assert len(features) == len(ml)
    assert len(features) == len(stat)

    m = features.merge(

        ml[[
            "pkg_no",
            "M01_total_mean",
            "E04_ensemble"
        ]],

        on="pkg_no",

        validate="one_to_one"
    )

    m = m.merge(

        stat,

        on="pkg_no",

        validate="one_to_one"
    )

    assert len(m) == len(features)

    assert np.isfinite(
        m[[
            "M01_total_mean",
            "E04_ensemble",
            "B08"
        ]].to_numpy()
    ).all()

    m["Hybrid"] = (
        0.5 * m["E04_ensemble"]
        +
        0.5 * m["B08"]
    )

    return m


cal = load_predictions(
    "final_calibration"
)

test = load_predictions(
    "final_test"
)

truth = pd.read_csv(

    DATA / "final_calibration" /
    "val_truth.csv",

    dtype={"pkg_no": str}
)

assert truth["pkg_no"].is_unique

cal = cal.merge(

    truth[[
        "pkg_no",
        "y_total_hours"
    ]],

    on="pkg_no",

    validate="one_to_one"
)

assert len(cal) == 602121
assert len(test) == 911415

assert set(cal["pkg_no"]).isdisjoint(
    set(test["pkg_no"])
)

y = cal["y_total_hours"].to_numpy()

carrier = cal["lgs_company_nm"].to_numpy()

test_carrier = test[
    "lgs_company_nm"
].to_numpy()

groups = np.unique(carrier)

assert len(groups) == 8
assert set(groups) == set(test_carrier)

print(f"Calibration rows: {len(cal):,}")
print(f"Test rows: {len(test):,}")

print(f"Calibration true mean: {y.mean():.4f}")

print(
    f"Test mean model estimate: "
    f"{test['M01_total_mean'].mean():.4f}"
)


# 2. 构建残差分布

def build_distribution(column):

    base = cal[column].to_numpy()

    test_base = test[column].to_numpy()

    residual = y - base

    distribution = {}

    for g in groups:

        idx = carrier == g

        e = np.sort(residual[idx])

        min_base = min(
            base[idx].min(),

            test_base[
                test_carrier == g
            ].min()
        )

        distribution[g] = {
            "residual": e,

            "n": len(e),

            "weight": len(e) / len(cal),

            "lower_bound":
                0.001 - min_base
        }

    return distribution


# 3. Exact校准

def fit_exact(
    distribution,
    r_target=0.90,
    s_target=0.03
):

    shifts = {}

    for g, info in distribution.items():

        e = info["residual"]

        q90 = np.quantile(
            e,
            r_target,
            method="higher"
        )

        q97 = np.quantile(
            e,
            1 - s_target,
            method="higher"
        )

        shifts[g] = max(

            q90,

            q97 - 24,

            info["lower_bound"]
        )

    return shifts


# 4. 快速计算官方评分

def fast_score(
    shifts,
    distribution,
    base_bias
):

    bias = base_bias

    penalty = 0.0

    for g, info in distribution.items():

        e = info["residual"]

        n = info["n"]

        delta = shifts[g]

        bias += (
            info["weight"] * delta
        )

        r = np.searchsorted(

            e, delta,

            side="right"

        ) / n

        s = 1 - np.searchsorted(

            e, delta + 24,

            side="right"

        ) / n

        penalty += (
            500 * max(0, 0.90 - r)
        )

        penalty += (
            500 * max(0, s - 0.03)
        )

    return abs(bias) + penalty


# 5. 冻结评分优化策略

def optimize(
    distribution,
    base_bias,
    initial
):

    shifts = initial.copy()

    lower = {
        g: max(

            initial[g] - 48,

            distribution[g]["lower_bound"]
        )

        for g in groups
    }

    upper = {
        g: initial[g] + 48

        for g in groups
    }

    best = fast_score(
        shifts,
        distribution,
        base_bias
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

                        [
                            old,
                            lower[g],
                            upper[g]
                        ]
                    )
                )

                for delta in candidates:

                    shifts[g] = float(delta)

                    current = fast_score(
                        shifts,
                        distribution,
                        base_bias
                    )

                    if current < local_best - 1e-9:

                        local_best = current

                        local_delta = float(delta)

                shifts[g] = local_delta

                if local_best < best - 1e-9:

                    best = local_best

                    improved = True

            if not improved:
                break

    return shifts


# 6. 应用校准参数

def apply_shifts(data, column, shifts):

    delta = data[
        "lgs_company_nm"
    ].map(shifts)

    assert delta.notna().all()

    pred = np.maximum(

        data[column].to_numpy()
        +
        delta.to_numpy(),

        0.001
    )

    assert np.isfinite(pred).all()

    assert (pred > 0).all()

    return pred


# 7. 定义正式候选方案

experiments = [

    (
        "Final_A_E04_Optimized",
        "E04_ensemble",
        "optimized"
    ),

    (
        "Final_B_B08_Exact",
        "B08",
        "exact"
    ),

    (
        "Final_C_Hybrid_Exact",
        "Hybrid",
        "exact"
    ),

    (
        "Backup_E04_Buffer1",
        "E04_ensemble",
        "buffer1"
    )
]

results = []

shift_records = []

carrier_records = []


# 8. 依次生成各候选提交文件

for name, column, strategy in experiments:

    print(f"\n===== {name} =====")

    distribution = build_distribution(
        column
    )

    base_bias = (

        cal[column].mean()
        -
        y.mean()
    )

    exact = fit_exact(distribution)

    # 核验快速评分

    exact_pred = apply_shifts(
        cal,
        column,
        exact
    )

    official = score(
        carrier,
        y,
        exact_pred
    )["A"]

    fast = fast_score(
        exact,
        distribution,
        base_bias
    )

    assert abs(official - fast) < 0.01


    # 估计最终校准量

    if strategy == "optimized":

        shifts = optimize(

            distribution,

            base_bias,

            exact
        )

    elif strategy == "buffer1":

        shifts = fit_exact(

            distribution,

            r_target=0.91,

            s_target=0.025
        )

    else:

        shifts = exact


    # 计算校准集成绩

    cal_pred = apply_shifts(

        cal,

        column,

        shifts
    )

    original = score(

        carrier,

        y,

        cal[column].to_numpy()
    )

    calibrated = score(

        carrier,

        y,

        cal_pred
    )


    # 应用于正式测试集

    test_pred = apply_shifts(

        test,

        column,

        shifts
    )

    results.append({

        "candidate": name,

        "cal_original_A":
            original["A"],

        "calibrated_A":
            calibrated["A"],

        "cal_ME":
            calibrated["ME"],

        "cal_pen_ontime":
            calibrated["pen_ontime"],

        "cal_pen_severe":
            calibrated["pen_severe"],

        "test_raw_mean":
            test[column].mean(),

        "test_final_mean":
            test_pred.mean(),

        "test_p50":
            np.quantile(test_pred, 0.50),

        "test_p97":
            np.quantile(test_pred, 0.97),

        "test_min":
            test_pred.min(),

        "test_max":
            test_pred.max()
    })


    # 保存各服务商调整量

    for g in groups:

        idx = test_carrier == g

        shift_records.append({

            "candidate": name,

            "lgs_company_nm": g,

            "delta": shifts[g],

            "exact_delta": exact[g]
        })

        carrier_records.append({

            "candidate": name,

            "lgs_company_nm": g,

            "n": idx.sum(),

            "mean_estimated_actual":

                test.loc[
                    idx,
                    "M01_total_mean"
                ].mean(),

            "mean_raw_prediction":

                test.loc[
                    idx,
                    column
                ].mean(),

            "mean_final_promise":

                test_pred[idx].mean(),

            "delta": shifts[g]
        })


    # 9. 提交文件完整性核验

    submission = pd.DataFrame({

        "pkg_no": test["pkg_no"],

        "pred_hours": test_pred
    })

    assert len(submission) == 911415

    assert submission["pkg_no"].is_unique

    assert submission["pkg_no"].notna().all()

    assert np.isfinite(
        submission["pred_hours"]
    ).all()

    assert (
        submission["pred_hours"] > 0
    ).all()

    assert list(submission.columns) == [
        "pkg_no",
        "pred_hours"
    ]

    output_path = SAVE / f"{name}.csv"

    submission.to_csv(

        output_path,

        index=False,

        float_format="%.6f"
    )

    print(
        f"Calibration original A: "
        f"{original['A']:.4f}"
    )

    print(
        f"Calibration calibrated A: "
        f"{calibrated['A']:.4f}"
    )

    print(
        f"Test final mean: "
        f"{test_pred.mean():.4f}"
    )

    print(
        f"Submission rows: "
        f"{len(submission):,}"
    )

    print(f"Saved: {output_path}")


# 10. 汇总输出

results = pd.DataFrame(results)

shifts = pd.DataFrame(shift_records)

details = pd.DataFrame(carrier_records)

results.to_csv(

    OUTPUT /
    "33_submission_summary.csv",

    index=False
)

shifts.to_csv(

    OUTPUT /
    "33_submission_shifts.csv",

    index=False
)

details.to_csv(

    OUTPUT /
    "33_submission_carrier_details.csv",

    index=False
)


print("\n===== Final Submission Summary =====")

print(

    results.round(4)

    .to_string(index=False)
)


print("\n===== Final Carrier Shifts =====")

print(

    shifts.pivot(

        index="lgs_company_nm",

        columns="candidate",

        values="delta"

    ).round(4).to_string()
)


print("\n===== Test Carrier Details =====")

print(

    details.round(4)

    .to_string(index=False)
)


print(
    f"\nTotal elapsed: "
    f"{time.time() - start:.2f} seconds"
)

print("\nAll submission candidates generated.")