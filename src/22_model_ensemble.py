from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"

sys.path.insert(0, str(ROOT / "tools"))

from score import score

start = time.time()

FOLDER = DATA / "fold1"
PRED = OUTPUT / "fold1"

SAVE = PRED / "ensemble"
SAVE.mkdir(parents=True, exist_ok=True)


# 1. 读取验证集标签及日期

truth = pd.read_csv(
    FOLDER / "val_truth.csv",
    dtype={"pkg_no": str}
)

dates = pd.read_parquet(
    FOLDER / "val_features.parquet",
    columns=["pkg_no", "pay_time"]
)

dates["pkg_no"] = dates["pkg_no"].astype(str)

truth = truth.merge(
    dates,
    on="pkg_no",
    validate="one_to_one"
)

assert len(truth) == 893260
assert truth["pkg_no"].is_unique

truth["pay_time"] = pd.to_datetime(
    truth["pay_time"]
)

y = truth["y_total_hours"].to_numpy()

carrier = truth[
    "lgs_company_nm"
].to_numpy()

early = (
    truth["pay_time"] < "2026-09-06"
).to_numpy()

late = ~early

groups = np.unique(carrier)

print(f"Validation rows: {len(truth):,}")

print(
    f"Calibration rows: {early.sum():,}"
)

print(
    f"Holdout rows: {late.sum():,}"
)


# 2. 读取候选模型预测结果

paths = {

    # 均值模型

    "mean_v1_d00":
        PRED / "M01_total_mean.csv",

    "mean_v1_d14":
        PRED / "maturity" /
        "D14_V1_M01_total_mean.csv",

    "mean_v2c_d14":
        PRED / "maturity" /
        "D14_V2C_M01_total_mean.csv",

    "mean_v3_d14":
        PRED / "rolling_history" /
        "D14_V3_M01_total_mean.csv",


    # 联合分位数模型

    "joint_remaining":
        PRED / "M08_remaining_joint.csv",

    "joint_total":
        PRED / "M07_total_joint.csv",


    # P97分位数模型

    "p97_v1_d00":
        PRED / "M06_remaining_p97.csv",

    "p97_v1_d14":
        PRED / "maturity" /
        "D14_V1_M06_remaining_p97.csv",

    "p97_v1_d21":
        PRED / "maturity" /
        "D21_V1_M06_remaining_p97.csv",

    "p97_v2c_d14":
        PRED / "maturity" /
        "D14_V2C_M06_remaining_p97.csv",

    "p97_v3_d14":
        PRED / "rolling_history" /
        "D14_V3_M06_remaining_p97.csv"
}

predictions = {}

print("\n===== Loading Predictions =====")

for name, path in paths.items():

    pred = pd.read_csv(
        path,
        dtype={"pkg_no": str}
    )

    assert pred["pkg_no"].is_unique

    assert len(pred) == len(truth)

    aligned = truth[["pkg_no"]].merge(
        pred,
        on="pkg_no",
        how="left",
        validate="one_to_one"
    )

    values = aligned[
        "pred_hours"
    ].to_numpy(dtype=np.float64)

    assert np.isfinite(values).all()
    assert (values > 0).all()

    predictions[name] = values

    print(
        f"{name}: "
        f"n={len(values):,}, "
        f"mean={values.mean():.4f}"
    )


# 3. 均值模型融合

weights = [0, 0.25, 0.50, 0.75, 1.0]

mean_pairs = [

    (
        "E01",
        "mean_v1_d00",
        "mean_v2c_d14"
    ),

    (
        "E02",
        "mean_v1_d00",
        "mean_v3_d14"
    ),

    (
        "E03",
        "mean_v1_d00",
        "mean_v1_d14"
    )
]

mean_results = []

for name, model_a, model_b in mean_pairs:

    a = predictions[model_a]
    b = predictions[model_b]

    for w in weights:

        pred = w * a + (1 - w) * b

        mean_results.append({

            "experiment": name,

            "model_a": model_a,

            "model_b": model_b,

            "weight_a": w,

            "weight_b": 1 - w,

            "MAE": mean_absolute_error(
                y, pred
            ),

            "RMSE": np.sqrt(
                mean_squared_error(y, pred)
            ),

            "signed_bias":
                pred.mean() - y.mean(),

            "ME": abs(
                pred.mean() - y.mean()
            ),

            "late_RMSE": np.sqrt(
                mean_squared_error(
                    y[late], pred[late]
                )
            ),

            "late_ME": abs(
                pred[late].mean()
                - y[late].mean()
            )
        })

mean_results = pd.DataFrame(
    mean_results
).sort_values("RMSE")

print("\n===== Mean Ensemble Results =====")

print(
    mean_results.round(4)
    .to_string(index=False)
)

mean_results.to_csv(
    OUTPUT / "22_mean_ensemble_results.csv",
    index=False
)


# 4. 服务商残差校准

def fit_calibration(pred, mask):

    residual = y - pred

    shifts = {}

    for g in groups:

        e = residual[
            mask & (carrier == g)
        ]

        assert len(e) > 0

        q90 = np.quantile(
            e,
            0.90,
            method="higher"
        )

        q97 = np.quantile(
            e,
            0.97,
            method="higher"
        )

        shifts[g] = max(
            q90,
            q97 - 24
        )

    return shifts


def apply_calibration(pred, shifts):

    adjusted = pred.copy()

    for g, delta in shifts.items():

        adjusted[
            carrier == g
        ] += delta

    return np.maximum(
        adjusted,
        0.001
    )


def evaluate(pred, mask):

    return score(
        carrier[mask],
        y[mask],
        pred[mask]
    )


full = np.ones(
    len(truth),
    dtype=bool
)


# 5. 履约模型融合实验

promise_pairs = [

    (
        "E04",
        "joint_remaining",
        "joint_total"
    ),

    (
        "E05",
        "joint_remaining",
        "p97_v1_d00"
    ),

    (
        "E06",
        "joint_remaining",
        "p97_v1_d14"
    ),

    (
        "E07",
        "joint_remaining",
        "p97_v1_d21"
    ),

    (
        "E08",
        "joint_remaining",
        "p97_v2c_d14"
    ),

    (
        "E09",
        "joint_remaining",
        "p97_v3_d14"
    ),

    (
        "E10",
        "p97_v1_d00",
        "p97_v1_d14"
    )
]

promise_results = []

best_transfer_A = np.inf
best_transfer = None

best_full_A = np.inf
best_full = None


for name, model_a, model_b in promise_pairs:

    print(
        f"\n===== {name} =====",
        flush=True
    )

    a = predictions[model_a]
    b = predictions[model_b]

    for w in weights:

        pred = w * a + (1 - w) * b


        # 原始预测成绩

        original = evaluate(
            pred,
            full
        )


        # 完整开发集内校准

        full_shifts = fit_calibration(
            pred,
            full
        )

        full_pred = apply_calibration(
            pred,
            full_shifts
        )

        full_score = evaluate(
            full_pred,
            full
        )


        # 前半段估计校准量
        # 后半段固定应用

        transfer_shifts = fit_calibration(
            pred,
            early
        )

        transfer_pred = apply_calibration(
            pred,
            transfer_shifts
        )

        transfer_score = evaluate(
            transfer_pred,
            late
        )


        row = {

            "experiment": name,

            "model_a": model_a,

            "model_b": model_b,

            "weight_a": w,

            "weight_b": 1 - w,

            "original_A": original["A"],

            "full_calibrated_A":
                full_score["A"],

            "transfer_ME":
                transfer_score["ME"],

            "transfer_pen_ontime":
                transfer_score["pen_ontime"],

            "transfer_pen_severe":
                transfer_score["pen_severe"],

            "transfer_A":
                transfer_score["A"]
        }

        promise_results.append(row)

        print(
            f"weight_a={w:.2f}, "
            f"Original={original['A']:.4f}, "
            f"Full={full_score['A']:.4f}, "
            f"Transfer={transfer_score['A']:.4f}",
            flush=True
        )


        # 保存时间迁移诊断最优方案

        if transfer_score["A"] < best_transfer_A:

            best_transfer_A = transfer_score["A"]

            best_transfer = {

                "row": row.copy(),

                "raw_pred": pred.copy(),

                "calibrated_pred":
                    transfer_pred.copy(),

                "shifts":
                    transfer_shifts.copy()
            }


        # 保存开发集内校准最优方案

        if full_score["A"] < best_full_A:

            best_full_A = full_score["A"]

            best_full = {

                "row": row.copy(),

                "raw_pred": pred.copy(),

                "calibrated_pred":
                    full_pred.copy(),

                "shifts":
                    full_shifts.copy()
            }


# 6. 输出履约融合结果

promise_results = pd.DataFrame(
    promise_results
)

promise_results.to_csv(
    OUTPUT / "22_promise_ensemble_results.csv",
    index=False
)

print("\n===== Best Full Calibration Top 10 =====")

print(
    promise_results
    .sort_values("full_calibrated_A")
    .head(10)
    .round(4)
    .to_string(index=False)
)

print("\n===== Best Temporal Transfer Top 10 =====")

print(
    promise_results
    .sort_values("transfer_A")
    .head(10)
    .round(4)
    .to_string(index=False)
)


# 7. 保存两个最优方案

for label, best in [

    ("best_full", best_full),

    ("best_transfer", best_transfer)

]:

    pd.DataFrame({

        "pkg_no": truth["pkg_no"],

        "pred_hours": best["raw_pred"]

    }).to_csv(

        SAVE / f"{label}_raw.csv",

        index=False
    )

    pd.DataFrame({

        "pkg_no": truth["pkg_no"],

        "pred_hours":
            best["calibrated_pred"]

    }).to_csv(

        SAVE / f"{label}_calibrated.csv",

        index=False
    )

    pd.DataFrame(

        list(best["shifts"].items()),

        columns=[
            "lgs_company_nm",
            "delta"
        ]

    ).to_csv(

        SAVE / f"{label}_shifts.csv",

        index=False
    )

    pd.DataFrame([

        best["row"]

    ]).to_csv(

        SAVE / f"{label}_config.csv",

        index=False
    )


# 8. 输出最佳时间迁移方案

print("\n===== Best Transfer Configuration =====")

print(
    pd.Series(
        best_transfer["row"]
    ).to_string()
)

print("\n===== Best Transfer Carrier Shifts =====")

print(

    pd.DataFrame(

        list(
            best_transfer["shifts"].items()
        ),

        columns=[
            "lgs_company_nm",
            "delta"
        ]

    ).round(4).to_string(index=False)

)

print(
    f"\nTotal elapsed: "
    f"{time.time() - start:.2f} seconds"
)