from pathlib import Path
import gc
import sys
import time

import numpy as np
import pandas as pd
import lightgbm as lgb

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_pinball_loss
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"
MODELS = ROOT / "models"

sys.path.insert(0, str(ROOT / "tools"))
from score import score

start = time.time()

FOLDER = DATA / "fold1"

SAVE_FOLDER = MODELS / "fold1" / "history_ablation"
SAVE_FOLDER.mkdir(parents=True, exist_ok=True)

PRED_FOLDER = OUTPUT / "fold1" / "history_ablation"
PRED_FOLDER.mkdir(parents=True, exist_ok=True)


# 1. 读取数据

print("\n===== Loading Data =====")

train = pd.read_parquet(
    FOLDER / "train_v2.parquet"
)

val = pd.read_parquet(
    FOLDER / "val_v2.parquet"
)

truth = pd.read_csv(
    FOLDER / "val_truth.csv",
    dtype={"pkg_no": str}
)

assert train["pkg_no"].is_unique
assert val["pkg_no"].is_unique

truth = val[["pkg_no"]].merge(
    truth,
    on="pkg_no",
    how="left",
    validate="one_to_one"
)

assert truth["y_total_hours"].notna().all()


# 2. 类别特征编码

CAT_COLS = [
    "shpp_prvn_nm",
    "shpp_city_nm",
    "stk_cate_tp_nm",
    "shpp_chnl",
    "lgs_company_nm",
    "combine_flag",
    "combine_type",
    "start_airport_cd",
    "end_airport_cd",
    "mode_category",
    "business_tp",
    "operation_type",
    "route_cat",
    "sale_area"
]

for col in CAT_COLS:

    train[col] = (
        train[col]
        .fillna("__MISSING__")
        .replace("", "__MISSING__")
        .astype("category")
    )

    categories = train[col].cat.categories

    values = (
        val[col]
        .fillna("__MISSING__")
        .replace("", "__MISSING__")
    )

    values = values.where(
        values.isin(categories),
        np.nan
    )

    val[col] = pd.Categorical(
        values,
        categories=categories
    )


# 3. 划分特征组

base_features = [
    col for col in train.columns
    if col not in [
        "pkg_no",
        "y_total",
        "y_remaining"
    ]
    and not col.startswith("hist_")
]

history_features = [
    col for col in train.columns
    if col.startswith("hist_")
]

count_features = [
    col for col in history_features
    if col.endswith("_count")
]

stat_features = [
    col for col in history_features
    if col not in count_features
]

stage_features = [
    col for col in history_features
    if col.endswith((
        "_warehouse_mean",
        "_transportation_mean",
        "_last_mile_mean"
    ))
]

feature_sets = {
    "V1_control": base_features,

    "V2_full": (
        base_features + history_features
    ),

    "V2A_count_only": (
        base_features + count_features
    ),

    "V2B_no_count": (
        base_features + stat_features
    ),

    "V2C_stage_only": (
        base_features + stage_features
    )
}

print("\n===== Feature Sets =====")

for version, features in feature_sets.items():

    print(
        f"{version}: {len(features)} features"
    )

assert len(base_features) == 28
assert len(history_features) == 14
assert len(count_features) == 2
assert len(stat_features) == 12
assert len(stage_features) == 6


# 4. 构建目标变量

y_train_total = train[
    "y_total"
].to_numpy()

y_train_remaining = train[
    "y_remaining"
].to_numpy()

y_val_total = truth[
    "y_total_hours"
].to_numpy()

known = val[
    "pay_to_issue_hours"
].to_numpy(dtype=np.float64)

y_val_remaining = (
    y_val_total - known
)

carrier = truth["lgs_company_nm"]


# 5. 保持原模型参数不变

BASE_PARAMS = {
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "max_depth": -1,
    "min_child_samples": 200,
    "n_estimators": 1000,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.9,
    "reg_lambda": 1.0,
    "max_bin": 255,
    "random_state": 2026,
    "n_jobs": 12,
    "verbosity": -1,
    "force_col_wise": True
}

results = []


# 6. 残差校准诊断

def calibration_score(pred):

    m = pd.DataFrame({
        "carrier": carrier.to_numpy(),
        "y": y_val_total,
        "pred": pred
    })

    m["residual"] = (
        m["y"] - m["pred"]
    )

    shifts = {}

    for g, group in m.groupby("carrier"):

        residual = group["residual"]

        q90 = np.quantile(
            residual, 0.90, method="higher"
        )

        q97 = np.quantile(
            residual, 0.97, method="higher"
        )

        shifts[g] = max(q90, q97 - 24)

    calibrated = np.maximum(
        pred + m["carrier"].map(shifts).to_numpy(),
        0.001
    )

    return score(
        carrier,
        y_val_total,
        calibrated
    )["A"]


# 7. 消融实验

for version, features in feature_sets.items():

    print(
        f"\n===== {version} =====",
        flush=True
    )

    X_train = train[features]
    X_val = val[features]

    for model_name in [
        "M01_total_mean",
        "M06_remaining_p97"
    ]:

        model_start = time.time()

        params = BASE_PARAMS.copy()

        if model_name == "M01_total_mean":

            params["objective"] = "regression"

            y_train = y_train_total
            y_val = y_val_total

            metric = "rmse"

        else:

            params["objective"] = "quantile"
            params["alpha"] = 0.97

            y_train = y_train_remaining
            y_val = y_val_remaining

            metric = "quantile"

        model = lgb.LGBMRegressor(
            **params
        )

        model.fit(
            X_train,
            y_train,

            eval_set=[
                (X_val, y_val)
            ],

            eval_metric=metric,

            categorical_feature=CAT_COLS,

            callbacks=[
                lgb.early_stopping(50),
                lgb.log_evaluation(100)
            ]
        )

        pred = model.predict(
            X_val,
            num_iteration=model.best_iteration_
        )

        if model_name == "M06_remaining_p97":

            pinball = mean_pinball_loss(
                y_val,
                pred,
                alpha=0.97
            )

            pred = known + np.maximum(
                pred, 0.001
            )

        else:

            pinball = np.nan

        pred = np.maximum(pred, 0.001)

        assert np.isfinite(pred).all()

        result = score(
            carrier,
            y_val_total,
            pred
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_val_total, pred
            )
        )

        mae = mean_absolute_error(
            y_val_total, pred
        )

        if model_name == "M06_remaining_p97":

            calibrated_A = calibration_score(
                pred
            )

        else:

            calibrated_A = np.nan

        results.append({
            "version": version,
            "model": model_name,
            "features": len(features),
            "best_iteration": model.best_iteration_,
            "MAE": mae,
            "RMSE": rmse,
            "Pinball": pinball,
            "signed_bias": (
                pred.mean() - y_val_total.mean()
            ),
            **result,
            "calibrated_A": calibrated_A
        })

        model.booster_.save_model(
            str(
                SAVE_FOLDER /
                f"{version}_{model_name}.txt"
            )
        )

        pd.DataFrame({
            "pkg_no": val["pkg_no"],
            "pred_hours": pred
        }).to_csv(
            PRED_FOLDER /
            f"{version}_{model_name}.csv",
            index=False
        )

        print(
            f"\n{version} | {model_name}"
        )

        print(
            f"Best iteration: "
            f"{model.best_iteration_}"
        )

        print(f"RMSE: {rmse:.4f}")
        print(f"Pinball: {pinball:.4f}")
        print(f"ME: {result['ME']:.4f}")
        print(f"A: {result['A']:.4f}")
        print(f"Calibrated A: {calibrated_A:.4f}")

        print(
            f"Elapsed: "
            f"{time.time() - model_start:.2f}s"
        )

        del model
        gc.collect()

    del X_train, X_val
    gc.collect()


# 8. 汇总消融实验

results = pd.DataFrame(results)

print("\n===== Mean Model Ablation =====")

mean_results = results[
    results["model"] == "M01_total_mean"
].sort_values("RMSE")

print(mean_results[[
    "version",
    "features",
    "best_iteration",
    "MAE",
    "RMSE",
    "signed_bias",
    "ME"
]].round(4).to_string(index=False))


print("\n===== P97 Model Ablation =====")

quantile_results = results[
    results["model"] == "M06_remaining_p97"
].sort_values("Pinball")

print(quantile_results[[
    "version",
    "features",
    "best_iteration",
    "Pinball",
    "ME",
    "pen_ontime",
    "pen_severe",
    "A",
    "calibrated_A"
]].round(4).to_string(index=False))


results.to_csv(
    OUTPUT / "17_history_ablation_results.csv",
    index=False
)

print(
    f"\nTotal elapsed: "
    f"{time.time() - start:.2f} seconds"
)