from pathlib import Path
import gc
import time
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"
MODELS = ROOT / "models"

start = time.time()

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

BASE_PARAMS = {
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "max_depth": -1,
    "min_child_samples": 200,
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
    ("M01_total_mean", "total", None, 836),
    ("M02_total_p90", "total", 0.90, 101),
    ("M03_total_p97", "total", 0.97, 102),
    ("M05_remaining_p90", "remaining", 0.90, 113),
    ("M06_remaining_p97", "remaining", 0.97, 104)
]


# 1. 数据集循环

def train_dataset(dataset):

    print(
        f"\n===== Dataset: {dataset} =====",
        flush=True
    )

    folder = DATA / dataset

    model_folder = (
        MODELS / dataset / "frozen"
    )

    pred_folder = (
        OUTPUT / dataset / "frozen"
    )

    model_folder.mkdir(
        parents=True, exist_ok=True
    )

    pred_folder.mkdir(
        parents=True, exist_ok=True
    )

    train = pd.read_parquet(
        folder / "train_v1.parquet"
    )

    val = pd.read_parquet(
        folder / "val_v1.parquet"
    )

    assert train["pkg_no"].is_unique
    assert val["pkg_no"].is_unique


    # 2. 类别特征编码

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

        print(
            f"{col}: "
            f"categories={len(categories)}, "
            f"unseen={val[col].isna().sum():,}"
        )


    # 3. 构建特征和训练标签

    features = [
        col for col in train.columns
        if col not in [
            "pkg_no",
            "y_total",
            "y_remaining"
        ]
    ]

    assert len(features) == 28

    X_train = train[features]
    X_val = val[features]

    targets = {
        "total": train["y_total"].to_numpy(),
        "remaining": train[
            "y_remaining"
        ].to_numpy()
    }

    known = val[
        "pay_to_issue_hours"
    ].to_numpy(dtype=np.float64)

    pkg_no = val["pkg_no"].to_numpy()

    print(f"Train shape: {X_train.shape}")
    print(f"Prediction shape: {X_val.shape}")

    del train, val
    gc.collect()

    predictions = {}


    # 4. 固定迭代次数训练

    for name, target, alpha, rounds in experiments:

        model_start = time.time()

        print(
            f"\n===== Training {name} =====",
            flush=True
        )

        params = BASE_PARAMS.copy()

        params["n_estimators"] = rounds

        if alpha is None:

            params["objective"] = "regression"

        else:

            params["objective"] = "quantile"
            params["alpha"] = alpha

        model = lgb.LGBMRegressor(
            **params
        )

        # 不读取验证集标签，不使用早停

        model.fit(
            X_train,
            targets[target],
            categorical_feature=CAT_COLS
        )

        pred = model.predict(X_val)

        if target == "remaining":

            pred = known + np.maximum(
                pred, 0.001
            )

        pred = np.maximum(pred, 0.001)

        assert np.isfinite(pred).all()

        predictions[name] = pred

        model.booster_.save_model(
            str(
                model_folder / f"{name}.txt"
            )
        )

        print(
            f"Fixed rounds: {rounds}"
        )

        print(
            f"Actual rounds: "
            f"{model.booster_.current_iteration()}"
        )

        print(
            f"Prediction mean: {pred.mean():.4f}"
        )

        print(
            f"Elapsed: "
            f"{time.time() - model_start:.2f}s"
        )

        del model
        gc.collect()


    # 5. 联合分位数预测

    predictions["M07_total_joint"] = np.maximum(
        predictions["M02_total_p90"],
        predictions["M03_total_p97"] - 24
    )

    predictions["M08_remaining_joint"] = np.maximum(
        predictions["M05_remaining_p90"],
        predictions["M06_remaining_p97"] - 24
    )


    # 6. E04模型融合

    predictions["E04_ensemble"] = (
        0.75 * predictions["M08_remaining_joint"]
        +
        0.25 * predictions["M07_total_joint"]
    )


    # 7. 保存全部预测

    result = pd.DataFrame({
        "pkg_no": pkg_no,
        **predictions
    })

    assert result["pkg_no"].is_unique

    result.to_parquet(
        pred_folder / "predictions.parquet",
        index=False
    )

    print("\n===== Prediction Summary =====")

    print(
        result.drop(columns="pkg_no")
        .describe()
        .T.round(4)
        .to_string()
    )

    print(
        f"\nSaved: "
        f"{pred_folder / 'predictions.parquet'}"
    )


# 8. 执行指定数据集

dataset = sys.argv[1]

assert dataset in [
    "offline_fold1",
    "offline_fold2",
    "offline_fold3",
    "full_test"
]

train_dataset(dataset)

print(
    f"\nTotal elapsed: "
    f"{time.time() - start:.2f} seconds"
)