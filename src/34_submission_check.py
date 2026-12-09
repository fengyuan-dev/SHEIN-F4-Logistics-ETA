from pathlib import Path
import hashlib
import shutil

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"

FOLDER = OUTPUT / "submission"

EXPECTED_N = 911415

PRIMARY = "Final_B_B08_Exact.csv"


# 1. 读取官方测试集

test = pd.read_parquet(
    DATA / "test_202609.parquet",
    columns=[
        "pkg_no",
        "pay_time",
        "issue_time"
    ]
)

test["pkg_no"] = test["pkg_no"].astype(str)

assert len(test) == EXPECTED_N
assert test["pkg_no"].is_unique

test["known_hours"] = (
    pd.to_datetime(test["issue_time"])
    -
    pd.to_datetime(test["pay_time"])
).dt.total_seconds() / 3600

assert test["known_hours"].notna().all()
assert (test["known_hours"] >= 0).all()

test_ids = set(test["pkg_no"])


# 2. 候选文件

files = [
    "Final_A_E04_Optimized.csv",
    "Final_B_B08_Exact.csv",
    "Final_C_Hybrid_Exact.csv",
    "Backup_E04_Buffer1.csv"
]

results = []


# 3. 独立核验

for filename in files:

    path = FOLDER / filename

    print(f"\n===== Checking {filename} =====")

    df = pd.read_csv(
        path,
        dtype={"pkg_no": str}
    )

    schema_ok = list(df.columns) == [
        "pkg_no",
        "pred_hours"
    ]

    assert schema_ok

    missing_ids = len(
        test_ids - set(df["pkg_no"])
    )

    extra_ids = len(
        set(df["pkg_no"]) - test_ids
    )

    duplicate_n = df[
        "pkg_no"
    ].duplicated().sum()

    missing_n = df.isna().sum().sum()

    pred = pd.to_numeric(
        df["pred_hours"],
        errors="coerce"
    )

    invalid_n = (
        ~np.isfinite(pred)
        |
        (pred <= 0)
    ).sum()

    assert len(df) == EXPECTED_N

    assert missing_ids == 0
    assert extra_ids == 0
    assert duplicate_n == 0
    assert missing_n == 0
    assert invalid_n == 0


    # 4. 检查物理时间约束

    aligned = test[
        ["pkg_no", "known_hours"]
    ].merge(
        df,
        on="pkg_no",
        validate="one_to_one"
    )

    remaining = (
        aligned["pred_hours"]
        -
        aligned["known_hours"]
    )

    below_known_n = (
        remaining < -1e-6
    ).sum()

    zero_remaining_n = (
        remaining.abs() <= 1e-6
    ).sum()


    # 5. 文件哈希

    with open(path, "rb") as f:

        sha256 = hashlib.sha256(
            f.read()
        ).hexdigest()


    # 6. 保存核验记录

    results.append({

        "filename": filename,

        "rows": len(df),

        "missing_ids": missing_ids,

        "extra_ids": extra_ids,

        "duplicate_ids": duplicate_n,

        "missing_values": missing_n,

        "invalid_predictions": invalid_n,

        "below_known_hours": below_known_n,

        "zero_remaining_hours": zero_remaining_n,

        "mean": pred.mean(),

        "p50": pred.quantile(0.50),

        "p97": pred.quantile(0.97),

        "min": pred.min(),

        "max": pred.max(),

        "size_mb":
            path.stat().st_size / 1024**2,

        "sha256": sha256

    })

    print(f"Rows: {len(df):,}")

    print(f"Missing IDs: {missing_ids}")

    print(f"Extra IDs: {extra_ids}")

    print(f"Duplicate IDs: {duplicate_n}")

    print(f"Invalid predictions: {invalid_n}")

    print(
        f"Below known hours: "
        f"{below_known_n}"
    )

    print(
        f"Zero remaining hours: "
        f"{zero_remaining_n}"
    )

    print(f"Mean: {pred.mean():.4f}")

    print(f"SHA256: {sha256}")


# 7. 核验汇总

results = pd.DataFrame(results)

results.to_csv(
    OUTPUT / "34_submission_audit.csv",
    index=False
)

print("\n===== Final Submission Audit =====")

print(
    results.drop(columns="sha256")
    .round(4)
    .to_string(index=False)
)


# 8. 导出正式提交版本

selected = results[
    results["filename"] == PRIMARY
].iloc[0]

assert selected["below_known_hours"] == 0

final_path = FOLDER / "submission.csv"

shutil.copy2(
    FOLDER / PRIMARY,
    final_path
)

print("\n===== Official Submission =====")

print(f"Selected model: {PRIMARY}")

print(f"Submission file: {final_path}")

print(f"Rows: {EXPECTED_N:,}")

print(
    f"Mean prediction: "
    f"{selected['mean']:.4f}"
)

print(
    f"SHA256: "
    f"{selected['sha256']}"
)

print("\nSubmission audit passed.")