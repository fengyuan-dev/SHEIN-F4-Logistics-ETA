from pathlib import Path
import sys
import shutil
import hashlib
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"

SAVE = OUTPUT / "full_submission"

sys.path.insert(0, str(ROOT / "tools"))

from score import score

start = time.time()

EXPECTED_N = 911415

PRIMARY = "E04_Raw.csv"

FOLDS = [
    "offline_fold1",
    "offline_fold2",
    "offline_fold3"
]

MODELS = ["B08", "E04", "Hybrid"]


# 1. 读取预测数据

def load_data(dataset, with_truth=False):

    features = pd.read_parquet(
        DATA / dataset / "val_features.parquet",
        columns=[
            "pkg_no",
            "lgs_company_nm",
            "shpp_chnl",
            "shpp_prvn_nm",
            "pay_time",
            "issue_time"
        ]
    )

    assert features["pkg_no"].notna().all()

    features["pkg_no"] = (
        features["pkg_no"].astype(str)
    )

    features["known_hours"] = (
        pd.to_datetime(features["issue_time"])
        -
        pd.to_datetime(features["pay_time"])
    ).dt.total_seconds() / 3600

    assert np.isfinite(
        features["known_hours"]
    ).all()

    assert (
        features["known_hours"] >= 0
    ).all()

    ml = pd.read_parquet(
        OUTPUT / dataset /
        "frozen" / "predictions.parquet",

        columns=[
            "pkg_no",
            "M01_total_mean",
            "E04_ensemble"
        ]
    )

    ml["pkg_no"] = ml["pkg_no"].astype(str)

    ml = ml.rename(columns={
        "E04_ensemble": "E04"
    })

    stat = pd.read_csv(
        OUTPUT / dataset /
        "B08_province_remaining.csv",

        dtype={"pkg_no": str}
    )

    stat = stat.rename(columns={
        "pred_hours": "B08"
    })

    assert features["pkg_no"].is_unique
    assert ml["pkg_no"].is_unique
    assert stat["pkg_no"].is_unique

    assert len(features) == len(ml)
    assert len(features) == len(stat)

    m = features.merge(
        ml,
        on="pkg_no",
        validate="one_to_one"
    )

    m = m.merge(
        stat,
        on="pkg_no",
        validate="one_to_one"
    )

    assert len(m) == len(features)

    m["Hybrid"] = (
        0.5 * m["B08"]
        + 0.5 * m["E04"]
    )

    if with_truth:

        truth = pd.read_csv(
            DATA / dataset / "val_truth.csv",
            dtype={"pkg_no": str}
        )

        assert truth["pkg_no"].is_unique
        assert len(truth) == len(m)

        m = m.merge(
            truth[[
                "pkg_no",
                "y_total_hours"
            ]],
            on="pkg_no",
            validate="one_to_one"
        )

        assert len(m) == len(features)

    assert np.isfinite(
        m[MODELS].to_numpy()
    ).all()

    return m


# 2. 统一物理时间约束

def physical_constraint(data, column):

    raw = data[column].to_numpy(
        dtype=np.float64
    )

    lower = (
        data["known_hours"].to_numpy()
        + 0.001
    )

    clipped_n = int(
        (raw < lower).sum()
    )

    pred = np.maximum(raw, lower)

    assert np.isfinite(pred).all()
    assert (pred > 0).all()

    return pred, clipped_n


# 3. 补充未校准模型的离线成绩

raw_records = []

for dataset in FOLDS:

    data = load_data(
        dataset,
        with_truth=True
    )

    for model in MODELS:

        pred, clipped_n = (
            physical_constraint(
                data, model
            )
        )

        result = score(
            data["lgs_company_nm"].to_numpy(),
            data["y_total_hours"].to_numpy(),
            pred
        )

        raw_records.append({

            "candidate": model + "_Raw",

            "dataset": dataset,

            "clipped_n": clipped_n,

            **result
        })

    del data

raw_results = pd.DataFrame(
    raw_records
)

print("\n===== Raw Model Final Diagnostics =====")

print(
    raw_results.round(4)
    .to_string(index=False)
)

raw_results.to_csv(
    OUTPUT / "40_raw_diagnostics.csv",
    index=False
)


# 4. 未校准模型汇总

raw_summary = raw_results.groupby(

    "candidate",

    as_index=False

).agg(

    mean_A=("A", "mean"),

    std_A=("A", "std"),

    worst_A=("A", "max"),

    mean_ME=("ME", "mean"),

    mean_pen_ontime=(
        "pen_ontime", "mean"
    ),

    mean_pen_severe=(
        "pen_severe", "mean"
    )
)

recent = raw_results[
    raw_results["dataset"]
    == "offline_fold3"
][[
    "candidate",
    "A"
]].rename(columns={
    "A": "recent_A"
})

raw_summary = raw_summary.merge(
    recent,
    on="candidate",
    validate="one_to_one"
)


# 5. 合并之前的校准模型诊断

calibrated_summary = pd.read_csv(

    OUTPUT /
    "39_calibration_comparison.csv"

)

common_columns = [
    "candidate",
    "mean_A",
    "std_A",
    "worst_A",
    "recent_A",
    "mean_ME",
    "mean_pen_ontime",
    "mean_pen_severe"
]

comparison = pd.concat(

    [
        raw_summary[common_columns],
        calibrated_summary[common_columns]
    ],

    ignore_index=True
)

comparison = comparison.sort_values(
    ["mean_A", "worst_A", "recent_A"]
)

assert len(comparison) == 16

comparison.to_csv(

    OUTPUT /
    "40_final_model_comparison.csv",

    index=False
)

print("\n===== Final Model Comparison =====")

print(
    comparison.round(4)
    .to_string(index=False)
)


# 6. 读取正式全量预测

test = load_data("full_test")

assert len(test) == EXPECTED_N
assert test["pkg_no"].is_unique

official_test = pd.read_parquet(

    DATA / "test_202609.parquet",

    columns=[
        "pkg_no",
        "pay_time",
        "issue_time"
    ]
)

assert official_test["pkg_no"].notna().all()

official_test["pkg_no"] = (
    official_test["pkg_no"].astype(str)
)

assert len(official_test) == EXPECTED_N

assert official_test["pkg_no"].is_unique

official_test["known_hours"] = (
    pd.to_datetime(official_test["issue_time"])
    -
    pd.to_datetime(official_test["pay_time"])
).dt.total_seconds() / 3600

assert np.isfinite(
    official_test["known_hours"]
).all()

assert (
    official_test["known_hours"] >= 0
).all()

test_ids = set(
    official_test["pkg_no"]
)

assert set(test["pkg_no"]) == test_ids


# 7. 生成三个未校准提交候选

raw_test_records = []

for model in MODELS:

    pred, clipped_n = (
        physical_constraint(
            test,
            model
        )
    )

    submission = pd.DataFrame({

        "pkg_no": test["pkg_no"],

        "pred_hours": pred
    })

    path = SAVE / f"{model}_Raw.csv"

    submission.to_csv(

        path,

        index=False,

        float_format="%.6f"
    )

    raw_test_records.append({

        "candidate": model + "_Raw",

        "rows": len(submission),

        "mean": pred.mean(),

        "std": pred.std(),

        "min": pred.min(),

        "p50": np.quantile(pred, 0.50),

        "p90": np.quantile(pred, 0.90),

        "p97": np.quantile(pred, 0.97),

        "p99": np.quantile(pred, 0.99),

        "max": pred.max(),

        "over_30d_n": int(
            (pred > 720).sum()
        ),

        "over_30d_pct":
            (pred > 720).mean() * 100,

        "over_90d_n": int(
            (pred > 2160).sum()
        ),

        "clipped_n": clipped_n
    })

    print(f"Saved: {path}")

raw_test_summary = pd.DataFrame(
    raw_test_records
)

print("\n===== Raw Test Prediction Summary =====")

print(
    raw_test_summary.round(4)
    .to_string(index=False)
)

raw_test_summary.to_csv(

    OUTPUT /
    "40_raw_test_summary.csv",

    index=False
)


# 8. 最终主方案业务分布诊断

test["final_prediction"], clipped_n = (
    physical_constraint(
        test,
        "E04"
    )
)

test["estimated_gap"] = (
    test["final_prediction"]
    -
    test["M01_total_mean"]
)

print("\n===== Primary Carrier Profile =====")

carrier_details = test.groupby(
    "lgs_company_nm",
    as_index=False
).agg(

    n=("pkg_no", "size"),

    estimated_actual_mean=(
        "M01_total_mean", "mean"
    ),

    final_mean=(
        "final_prediction", "mean"
    ),

    estimated_gap=(
        "estimated_gap", "mean"
    ),

    final_p97=(
        "final_prediction",
        lambda x: x.quantile(0.97)
    ),

    max_prediction=(
        "final_prediction", "max"
    ),

    over_30d_n=(
        "final_prediction",
        lambda x: (x > 720).sum()
    )
)

carrier_details["over_30d_pct"] = (

    carrier_details["over_30d_n"]

    / carrier_details["n"]

    * 100
)

print(
    carrier_details.round(4)
    .to_string(index=False)
)

carrier_details.to_csv(

    OUTPUT /
    "40_primary_carrier_details.csv",

    index=False
)


# 9. 极端预测检查
# 仅诊断，不人为修改预测

extreme = test[
    test["final_prediction"] > 720
].copy()

print("\n===== Extreme Prediction Diagnostics =====")

print(
    f"Over 30 days: {len(extreme):,}"
)

print(
    f"Over 30 days pct: "
    f"{len(extreme) / len(test) * 100:.4f}%"
)

if len(extreme) > 0:

    extreme_summary = extreme.groupby(

        [
            "lgs_company_nm",
            "shpp_chnl"
        ],

        as_index=False

    ).agg(

        n=("pkg_no", "size"),

        mean_prediction=(
            "final_prediction",
            "mean"
        ),

        max_prediction=(
            "final_prediction",
            "max"
        )

    ).sort_values(
        "n",
        ascending=False
    )

    print(
        extreme_summary.head(15)
        .round(4)
        .to_string(index=False)
    )

    extreme_summary.to_csv(

        OUTPUT /
        "40_extreme_group_summary.csv",

        index=False
    )

    extreme[[
        "pkg_no",
        "lgs_company_nm",
        "shpp_chnl",
        "shpp_prvn_nm",
        "known_hours",
        "M01_total_mean",
        "B08",
        "E04",
        "final_prediction"
    ]].sort_values(

        "final_prediction",

        ascending=False

    ).to_csv(

        OUTPUT /
        "40_extreme_predictions.csv",

        index=False
    )


# 10. 独立核验全部候选文件

print("\n===== Final Candidate Audit =====")

audit_records = []

candidate_files = [
    SAVE / f"{name}.csv"
    for name in comparison["candidate"]
]

assert len(candidate_files) == 16

for path in candidate_files:

    assert path.exists()

    df = pd.read_csv(

        path,

        dtype={"pkg_no": str}
    )

    assert list(df.columns) == [
        "pkg_no",
        "pred_hours"
    ]

    pred = pd.to_numeric(
        df["pred_hours"],
        errors="coerce"
    )

    missing_ids = len(
        test_ids - set(df["pkg_no"])
    )

    extra_ids = len(
        set(df["pkg_no"]) - test_ids
    )

    duplicates = int(
        df["pkg_no"].duplicated().sum()
    )

    missing_values = int(
        df.isna().sum().sum()
    )

    invalid_n = int(
        (
            ~np.isfinite(pred)
            |
            (pred <= 0)
        ).sum()
    )

    assert len(df) == EXPECTED_N
    assert missing_ids == 0
    assert extra_ids == 0
    assert duplicates == 0
    assert missing_values == 0
    assert invalid_n == 0

    aligned = official_test[[
        "pkg_no",
        "known_hours"
    ]].merge(

        df,

        on="pkg_no",

        validate="one_to_one"
    )

    remaining = (
        aligned["pred_hours"]
        -
        aligned["known_hours"]
    )

    below_known_n = int(
        (remaining < -1e-6).sum()
    )

    zero_remaining_n = int(
        (remaining.abs() <= 1e-6).sum()
    )

    assert below_known_n == 0
    assert zero_remaining_n == 0

    sha256 = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    audit_records.append({

        "filename": path.name,

        "rows": len(df),

        "missing_ids": missing_ids,

        "extra_ids": extra_ids,

        "duplicates": duplicates,

        "missing_values": missing_values,

        "invalid_predictions": invalid_n,

        "below_known_hours": below_known_n,

        "zero_remaining_hours":
            zero_remaining_n,

        "mean": pred.mean(),

        "min": pred.min(),

        "p50": pred.quantile(0.50),

        "p97": pred.quantile(0.97),

        "max": pred.max(),

        "size_mb":
            path.stat().st_size / 1024**2,

        "sha256": sha256
    })

    print(
        f"{path.name}: PASS"
    )

    del df, aligned, pred


# 11. 输出审计记录

audit = pd.DataFrame(
    audit_records
)

audit.to_csv(

    OUTPUT /
    "40_final_submission_audit.csv",

    index=False
)

print("\n===== Audit Summary =====")

print(
    audit.drop(columns="sha256")
    .round(4)
    .to_string(index=False)
)


# 12. 生成正式提交文件

selected = audit[
    audit["filename"] == PRIMARY
].iloc[0]

final_path = SAVE / "submission.csv"

shutil.copy2(

    SAVE / PRIMARY,

    final_path
)

final_hash = hashlib.sha256(

    final_path.read_bytes()

).hexdigest()

assert final_hash == selected["sha256"]


# 13. 与时间安全版本比较

safe_path = (

    OUTPUT /

    "submission" /

    "submission.csv"
)

if safe_path.exists():

    safe = pd.read_csv(

        safe_path,

        dtype={"pkg_no": str}
    )

    print("\n===== Safe vs Full Submission =====")

    print(
        f"Safe mean: "
        f"{safe['pred_hours'].mean():.4f}"
    )

    print(
        f"Full mean: "
        f"{selected['mean']:.4f}"
    )


# 14. 最终结果

print("\n===== Official Final Submission =====")

print(
    f"Selected model: {PRIMARY}"
)

print(
    f"Submission path: {final_path}"
)

print(
    f"Rows: {EXPECTED_N:,}"
)

print(
    f"Mean prediction: "
    f"{selected['mean']:.4f}"
)

print(
    f"P97 prediction: "
    f"{selected['p97']:.4f}"
)

print(f"SHA256: {final_hash}")

print(
    "\nAll full-data candidates passed audit."
)

print(
    "Original safe submission is unchanged."
)

print(
    "\nFinal coding pipeline completed."
)

print(
    f"Total elapsed: "
    f"{time.time() - start:.2f} seconds"
)