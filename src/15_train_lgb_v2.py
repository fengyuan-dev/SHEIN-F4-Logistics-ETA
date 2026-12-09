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

FOLD = "fold1"
FOLDER = DATA / FOLD

MODEL_FOLDER = MODELS / FOLD / "lgb_v2"
MODEL_FOLDER.mkdir(parents=True, exist_ok=True)

PRED_FOLDER = OUTPUT / FOLD / "v2"
PRED_FOLDER.mkdir(parents=True, exist_ok=True)


# 1. 读取数据

print("\n===== Loading Data =====", flush=True)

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

# 确保验证集标签与特征行顺序一致

assert val["pkg_no"].is_unique
assert truth["pkg_no"].is_unique
assert len(val) == len(truth)

truth = val[["pkg_no"]].merge(
    truth,
    on="pkg_no",
    how="left",
    validate="one_to_one"
)

assert truth["y_total_hours"].notna().all()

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


# 2. 类别特征编码
# 只使用训练集建立类别映射

print("\n===== Encoding Categories =====")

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

    unseen = val[col].isna().sum()

    print(
        f"{col}: "
        f"categories={len(categories)}, "
        f"unseen_rows={unseen:,}"
    )


# 3. 构建特征和目标变量

FEATURES = [
    col for col in train.columns
    if col not in [
        "pkg_no",
        "y_total",
        "y_remaining"
    ]
]

assert len(FEATURES) == 42

X_train = train[FEATURES]
X_val = val[FEATURES]

train_targets = {
    "total": train["y_total"].to_numpy(),
    "remaining": train["y_remaining"].to_numpy()
}

val_known = val[
    "pay_to_issue_hours"
].to_numpy(dtype=np.float64)

val_total = truth[
    "y_total_hours"
].to_numpy(dtype=np.float64)

val_targets = {
    "total": val_total,
    "remaining": val_total - val_known
}

pkg_no = val["pkg_no"].to_numpy()

carrier = truth["lgs_company_nm"]

assert (val_targets["remaining"] > 0).all()

print(f"\nTrain shape: {X_train.shape}")
print(f"Val shape: {X_val.shape}")

del train, val
gc.collect()


# 4. 模型参数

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

experiments = [
    ("M01_total_mean", "total", "mean", None),
    ("M02_total_p90", "total", "quantile", 0.90),
    ("M03_total_p97", "total", "quantile", 0.97),

    ("M04_remaining_mean", "remaining", "mean", None),
    ("M05_remaining_p90", "remaining", "quantile", 0.90),
    ("M06_remaining_p97", "remaining", "quantile", 0.97)
]

predictions = {}
results = []
importance_records = []


# 5. 官方评分函数

def evaluate(method, pred):

    pred = np.asarray(pred, dtype=np.float64)

    assert np.isfinite(pred).all()

    pred = np.maximum(pred, 0.001)

    result = score(
        carrier,
        val_total,
        pred
    )

    result["method"] = method
    result["mean_y"] = val_total.mean()
    result["mean_T"] = pred.mean()

    result["signed_bias"] = (
        pred.mean() - val_total.mean()
    )

    result["MAE"] = mean_absolute_error(
        val_total,
        pred
    )

    result["RMSE"] = np.sqrt(
        mean_squared_error(val_total, pred)
    )

    result["ontime_pct"] = (
        (val_total <= pred).mean() * 100
    )

    result["severe_pct"] = (
        (val_total - pred > 24).mean() * 100
    )

    results.append(result)

    pd.DataFrame({
        "pkg_no": pkg_no,
        "pred_hours": pred
    }).to_csv(
        PRED_FOLDER / f"{method}.csv",
        index=False
    )

    print(
        f"{method}: "
        f"ME={result['ME']:.4f}, "
        f"OnTime={result['pen_ontime']:.4f}, "
        f"Severe={result['pen_severe']:.4f}, "
        f"A={result['A']:.4f}",
        flush=True
    )


# 6. 依次训练六个模型

for name, target, objective, alpha in experiments:

    model_start = time.time()

    print(f"\n===== Training {name} =====", flush=True)

    params = BASE_PARAMS.copy()

    if objective == "mean":

        params["objective"] = "regression"
        metric = "rmse"

    else:

        params["objective"] = "quantile"
        params["alpha"] = alpha
        metric = "quantile"

    model = lgb.LGBMRegressor(**params)

    model.fit(
        X_train,
        train_targets[target],

        eval_set=[
            (X_val, val_targets[target])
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

    # 预测目标对应的原始评价指标

    if objective == "quantile":

        pinball = mean_pinball_loss(
            val_targets[target],
            pred,
            alpha=alpha
        )

        print(f"Pinball loss: {pinball:.4f}")

    # 转换为总时效预测

    if target == "remaining":

        pred = val_known + np.maximum(
            pred, 0.001
        )

    pred = np.maximum(pred, 0.001)

    predictions[name] = pred

    evaluate(name, pred)

    # 保存模型

    model.booster_.save_model(
        str(MODEL_FOLDER / f"{name}.txt")
    )

    # 保存特征重要性

    importance = pd.DataFrame({
        "feature": FEATURES,

        "gain": model.booster_.feature_importance(
            importance_type="gain"
        ),

        "split": model.booster_.feature_importance(
            importance_type="split"
        )
    })

    importance["model"] = name

    importance_records.append(importance)

    importance = importance.sort_values(
        "gain",
        ascending=False
    )

    print(
        f"Best iteration: {model.best_iteration_}"
    )

    print(
        f"Training elapsed: "
        f"{time.time() - model_start:.2f} seconds"
    )

    print("\nTop 10 features:")

    print(
        importance.head(10)
        .round(4)
        .to_string(index=False)
    )

    del model
    gc.collect()


# 7. 联合分位数履约决策

print("\n===== Joint Quantile Prediction =====")

total_p90 = predictions["M02_total_p90"]
total_p97 = predictions["M03_total_p97"]

remaining_p90 = predictions["M05_remaining_p90"]
remaining_p97 = predictions["M06_remaining_p97"]

# 检查分位数交叉

print(
    "Total crossing pct:",
    (total_p90 > total_p97).mean() * 100
)

print(
    "Remaining crossing pct:",
    (remaining_p90 > remaining_p97).mean() * 100
)

# 联合决策

pred_total_joint = np.maximum(
    total_p90,
    total_p97 - 24
)

pred_remaining_joint = np.maximum(
    remaining_p90,
    remaining_p97 - 24
)

evaluate(
    "M07_total_joint",
    pred_total_joint
)

evaluate(
    "M08_remaining_joint",
    pred_remaining_joint
)


# 8. 保存结果

results = pd.DataFrame(results)

results = results[[
    "method",
    "mean_y",
    "mean_T",
    "signed_bias",
    "MAE",
    "RMSE",
    "ontime_pct",
    "severe_pct",
    "ME",
    "pen_ontime",
    "pen_severe",
    "B",
    "A"
]].sort_values("A")

print("\n===== LightGBM V2 Results =====")

print(
    results.round(4).to_string(index=False)
)

results.to_csv(
    OUTPUT / "15_lgb_v2_results.csv",
    index=False
)

pd.concat(
    importance_records,
    ignore_index=True
).to_csv(
    OUTPUT / "15_lgb_v2_feature_importance.csv",
    index=False
)


# 9. 最优方案的服务商表现

best_method = results.iloc[0]["method"]

best_pred = pd.read_csv(
    PRED_FOLDER / f"{best_method}.csv",
    dtype={"pkg_no": str}
)

m = truth.merge(
    best_pred,
    on="pkg_no",
    validate="one_to_one"
)

m["ontime"] = (
    m["y_total_hours"] <= m["pred_hours"]
)

m["severe"] = (
    m["y_total_hours"] - m["pred_hours"] > 24
)

detail = m.groupby("lgs_company_nm").agg(
    n=("pkg_no", "size"),
    mean_y=("y_total_hours", "mean"),
    mean_T=("pred_hours", "mean"),
    ontime_rate=("ontime", "mean"),
    severe_rate=("severe", "mean")
).reset_index()

detail["pen_ontime"] = (
    500 * np.maximum(
        0, 0.90 - detail["ontime_rate"]
    )
)

detail["pen_severe"] = (
    500 * np.maximum(
        0, detail["severe_rate"] - 0.03
    )
)

detail["ontime_pct"] = (
    detail["ontime_rate"] * 100
)

detail["severe_pct"] = (
    detail["severe_rate"] * 100
)

print(f"\n===== Best Method: {best_method} =====")

print(
    detail[[
        "lgs_company_nm",
        "n",
        "mean_y",
        "mean_T",
        "ontime_pct",
        "severe_pct",
        "pen_ontime",
        "pen_severe"
    ]].round(4).to_string(index=False)
)

detail.to_csv(
    OUTPUT / "15_lgb_v2_carrier_details.csv",
    index=False
)

print(
    f"\nTotal elapsed: "
    f"{time.time() - start:.2f} seconds"
)