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

CUTOFF = pd.Timestamp("2026-09-01")

SAVE_FOLDER = MODELS / "fold1" / "rolling_history"
SAVE_FOLDER.mkdir(parents=True, exist_ok=True)

PRED_FOLDER = OUTPUT / "fold1" / "rolling_history"
PRED_FOLDER.mkdir(parents=True, exist_ok=True)


# 1. 读取数据

print("\n===== Loading Data =====", flush=True)

train = pd.read_parquet(
    FOLDER / "train_v3.parquet"
)

val = pd.read_parquet(
    FOLDER / "val_v3.parquet"
)

dates = pd.read_parquet(
    FOLDER / "train.parquet",
    columns=["pkg_no", "issue_time"]
)

truth = pd.read_csv(
    FOLDER / "val_truth.csv",
    dtype={"pkg_no": str}
)

assert train["pkg_no"].is_unique
assert val["pkg_no"].is_unique

train = train.merge(
    dates,
    on="pkg_no",
    how="left",
    validate="one_to_one"
)

truth = val[["pkg_no"]].merge(
    truth,
    on="pkg_no",
    how="left",
    validate="one_to_one"
)

assert train["issue_time"].notna().all()
assert truth["y_total_hours"].notna().all()


# 2. 计算观察窗口

issue = pd.to_datetime(train["issue_time"])

age_days = (
    CUTOFF - issue
).dt.total_seconds().to_numpy() / 86400

assert (age_days > 0).all()

del dates, issue

train.drop(
    columns=["issue_time"],
    inplace=True
)

gc.collect()


# 3. 类别编码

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


# 4. 特征分组

base_features = [
    col for col in train.columns
    if col not in [
        "pkg_no",
        "y_total",
        "y_remaining"
    ]
    and not col.startswith("hist_")
]

stage_features = [
    col for col in train.columns
    if col.startswith("hist_")
    and col.endswith((
        "_warehouse_mean",
        "_transportation_mean",
        "_last_mile_mean"
    ))
]

feature_sets = {
    "V1": base_features,
    "V3": base_features + stage_features
}

assert len(base_features) == 28
assert len(stage_features) == 6


# 5. 目标变量

y_val_total = truth[
    "y_total_hours"
].to_numpy()

known = val[
    "pay_to_issue_hours"
].to_numpy(dtype=np.float64)

y_val_remaining = y_val_total - known

carrier = truth["lgs_company_nm"]

results = []
sample_records = []


# 6. 模型参数保持不变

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


# 7. 开发集内残差校准诊断

def calibration_score(pred):

    m = pd.DataFrame({
        "carrier": carrier.to_numpy(),
        "y": y_val_total,
        "pred": pred
    })

    m["residual"] = m["y"] - m["pred"]

    shifts = {}

    for g, group in m.groupby("carrier"):

        residual = group["residual"].to_numpy()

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


# 8. 训练样本成熟度实验

for min_days in [0, 14]:

    print(
        f"\n===== Minimum Age: {min_days} Days =====",
        flush=True
    )

    mask = age_days >= min_days

    train_sub = train.loc[mask].copy()

    val_sub = val.copy()

    n = len(train_sub)

    print(f"Train rows: {n:,}")

    print(
        f"Retention: "
        f"{n / len(train) * 100:.4f}%"
    )

    print(
        f"Mean remaining: "
        f"{train_sub['y_remaining'].mean():.4f}"
    )

    print(
        f"P97 remaining: "
        f"{train_sub['y_remaining'].quantile(0.97):.4f}"
    )

    sample_records.append({
        "min_days": min_days,
        "train_n": n,
        "retention_pct": n / len(train) * 100,
        "mean_total": train_sub["y_total"].mean(),
        "mean_remaining": train_sub["y_remaining"].mean(),
        "p97_remaining": train_sub[
            "y_remaining"
        ].quantile(0.97)
    })


    # 每个实验组重新建立类别映射
    # 避免使用被排除样本中的类别信息

    for col in CAT_COLS:

        train_sub[col] = (
            train_sub[col]
            .fillna("__MISSING__")
            .replace("", "__MISSING__")
            .astype("category")
        )

        categories = train_sub[col].cat.categories

        values = (
            val_sub[col]
            .fillna("__MISSING__")
            .replace("", "__MISSING__")
        )

        values = values.where(
            values.isin(categories),
            np.nan
        )

        val_sub[col] = pd.Categorical(
            values,
            categories=categories
        )


    for version, features in feature_sets.items():

        X_train = train_sub[features]
        X_val = val_sub[features]

        for model_name in [
            "M01_total_mean",
            "M06_remaining_p97"
        ]:

            model_start = time.time()

            experiment = (
                f"D{min_days:02d}_"
                f"{version}_{model_name}"
            )

            print(
                f"\n===== {experiment} =====",
                flush=True
            )

            params = BASE_PARAMS.copy()

            if model_name == "M01_total_mean":

                params["objective"] = "regression"

                y_train = train_sub[
                    "y_total"
                ].to_numpy()

                y_val = y_val_total

                metric = "rmse"

            else:

                params["objective"] = "quantile"
                params["alpha"] = 0.97

                y_train = train_sub[
                    "y_remaining"
                ].to_numpy()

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
                "experiment": experiment,
                "min_days": min_days,
                "version": version,
                "model": model_name,
                "train_n": n,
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
                    f"{experiment}.txt"
                )
            )

            pd.DataFrame({
                "pkg_no": val["pkg_no"],
                "pred_hours": pred
            }).to_csv(
                PRED_FOLDER /
                f"{experiment}.csv",
                index=False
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

            del model, y_train, pred
            gc.collect()

        del X_train, X_val
        gc.collect()

    del train_sub, val_sub
    gc.collect()

    # 每完成一个观察窗口就保存一次

    pd.DataFrame(results).to_csv(
        OUTPUT / "21_rolling_results.csv",
        index=False
    )


# 9. 输出汇总结果

results = pd.DataFrame(results)

samples = pd.DataFrame(sample_records)

print("\n===== Training Sample Maturity =====")

print(
    samples.round(4)
    .to_string(index=False)
)

samples.to_csv(
    OUTPUT / "21_rolling_samples.csv",
    index=False
)


print("\n===== Mean Model Maturity Results =====")

mean_results = results[
    results["model"] == "M01_total_mean"
].sort_values("RMSE")

print(mean_results[[
    "version",
    "min_days",
    "train_n",
    "best_iteration",
    "MAE",
    "RMSE",
    "signed_bias",
    "ME"
]].round(4).to_string(index=False))


print("\n===== P97 Model Maturity Results =====")

quantile_results = results[
    results["model"] == "M06_remaining_p97"
].sort_values("Pinball")

print(quantile_results[[
    "version",
    "min_days",
    "train_n",
    "best_iteration",
    "Pinball",
    "ME",
    "pen_ontime",
    "pen_severe",
    "A",
    "calibrated_A"
]].round(4).to_string(index=False))


results.to_csv(
    OUTPUT / "21_rolling_results.csv",
    index=False
)

print(
    f"\nTotal elapsed: "
    f"{time.time() - start:.2f} seconds"
)