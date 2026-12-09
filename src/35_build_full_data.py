from pathlib import Path
import time

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"

start = time.time()

con = duckdb.connect()

con.execute("SET memory_limit = '6GB'")
con.execute("SET threads = 8")
con.execute("SET preserve_insertion_order = false")

con.execute(f"""
    SET temp_directory =
    '{(DATA / "temp").as_posix()}'
""")

raw_path = DATA / "train_202608_0920.parquet"
test_path = DATA / "test_202609.parquet"


# 1. 读取完整训练集与测试集

con.execute(f"""
    CREATE VIEW raw_train AS

    SELECT *

    FROM read_parquet(
        '{raw_path.as_posix()}'
    )
""")

con.execute(f"""
    CREATE VIEW raw_test AS

    SELECT *

    FROM read_parquet(
        '{test_path.as_posix()}'
    )
""")

features = con.execute("""
    DESCRIBE SELECT * FROM raw_test
""").df()["column_name"].tolist()

assert len(features) == 23

feature_sql = ", ".join(
    f'"{c}"' for c in features
)

TOTAL_TRAIN = 5267074
TOTAL_TEST = 911415

assert con.execute("""
    SELECT COUNT(*) FROM raw_train
""").fetchone()[0] == TOTAL_TRAIN

assert con.execute("""
    SELECT COUNT(*) FROM raw_test
""").fetchone()[0] == TOTAL_TEST


# 2. 设置离线交叉拟合批次

folds = [

    (
        "offline_fold1",
        "2026-08-25",
        "2026-09-01"
    ),

    (
        "offline_fold2",
        "2026-09-01",
        "2026-09-10"
    ),

    (
        "offline_fold3",
        "2026-09-12",
        "2026-09-21"
    )
]

records = []

all_calibration_n = 0


# 3. 构建各离线批次

for dataset, date_start, date_end in folds:

    print(f"\n===== {dataset} =====")

    folder = DATA / dataset

    folder.mkdir(exist_ok=True)

    condition = f"""
        CAST(pay_time AS TIMESTAMP)
            >= TIMESTAMP '{date_start}'

        AND

        CAST(pay_time AS TIMESTAMP)
            < TIMESTAMP '{date_end}'
    """

    con.execute(f"""
        CREATE OR REPLACE VIEW offline_val AS

        SELECT *

        FROM raw_train

        WHERE {condition}
    """)

    con.execute(f"""
        CREATE OR REPLACE VIEW offline_train AS

        SELECT *

        FROM raw_train

        WHERE NOT ({condition})
    """)


    # 4. 输出训练数据

    con.execute(f"""
        COPY (

            SELECT *

            FROM offline_train

        )

        TO '{(folder / "train.parquet").as_posix()}'

        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)


    # 5. 输出校准输入特征

    con.execute(f"""
        COPY (

            SELECT {feature_sql}

            FROM offline_val

        )

        TO '{(folder / "val_features.parquet").as_posix()}'

        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)


    # 6. 输出完整校准标签
    # 不再按签收时间截断

    con.execute(f"""
        COPY (

            SELECT

                pkg_no,

                lgs_company_nm,

                CAST(y_total_hours AS DOUBLE)
                    AS y_total_hours

            FROM offline_val

        )

        TO '{(folder / "val_truth.csv").as_posix()}'

        (FORMAT CSV, HEADER)
    """)


    # 7. 样本量与重叠核验

    train_n = con.execute("""
        SELECT COUNT(*)
        FROM offline_train
    """).fetchone()[0]

    val_n = con.execute("""
        SELECT COUNT(*)
        FROM offline_val
    """).fetchone()[0]

    overlap = con.execute("""
        SELECT COUNT(*)

        FROM (

            SELECT pkg_no
            FROM offline_train

            INTERSECT

            SELECT pkg_no
            FROM offline_val
        )
    """).fetchone()[0]

    assert train_n + val_n == TOTAL_TRAIN
    assert overlap == 0

    assert con.execute("""
        SELECT COUNT(DISTINCT pkg_no)
        FROM offline_train
    """).fetchone()[0] == train_n

    assert con.execute("""
        SELECT COUNT(DISTINCT pkg_no)
        FROM offline_val
    """).fetchone()[0] == val_n

    all_calibration_n += val_n


    # 8. 标签分布核验

    profile = con.execute("""
        SELECT

            COUNT(*) AS n,

            COUNT(DISTINCT lgs_company_nm)
                AS carriers,

            AVG(
                CAST(y_total_hours AS DOUBLE)
            ) AS mean_y,

            QUANTILE_CONT(
                CAST(y_total_hours AS DOUBLE),
                0.90
            ) AS p90,

            QUANTILE_CONT(
                CAST(y_total_hours AS DOUBLE),
                0.97
            ) AS p97,

            MAX(
                CAST(sign_time AS TIMESTAMP)
            ) AS max_sign

        FROM offline_val
    """).df()

    assert profile.loc[0, "carriers"] == 8

    print(f"Train rows: {train_n:,}")
    print(f"Calibration rows: {val_n:,}")
    print(f"Train-calibration overlap: {overlap}")

    print("\nCalibration target profile:")

    print(
        profile.round(4)
        .to_string(index=False)
    )

    records.append({

        "dataset": dataset,

        "calibration_start": date_start,

        "calibration_end": date_end,

        "train_n": train_n,

        "prediction_n": val_n,

        "overlap": overlap,

        "mean_y": profile.loc[0, "mean_y"],

        "p90": profile.loc[0, "p90"],

        "p97": profile.loc[0, "p97"]
    })


# 9. 核验三个校准批次互不重叠

calibration_files = [

    (
        DATA / name /
        "val_features.parquet"
    ).as_posix()

    for name, _, _ in folds
]

file_sql = ", ".join(
    f"'{path}'"
    for path in calibration_files
)

calibration_total, calibration_unique = (
    con.execute(f"""
        SELECT

            COUNT(*),

            COUNT(DISTINCT pkg_no)

        FROM read_parquet(
            [{file_sql}]
        )
    """).fetchone()
)

assert calibration_total == all_calibration_n

assert calibration_total == calibration_unique

print("\n===== Offline Calibration Coverage =====")

print(
    f"Total calibration rows: "
    f"{calibration_total:,}"
)

print(
    f"Unique calibration rows: "
    f"{calibration_unique:,}"
)

print(
    f"Training population coverage: "
    f"{calibration_total / TOTAL_TRAIN * 100:.4f}%"
)

print("Cross-fold overlap: 0")


# 10. 构建正式全量训练集

folder = DATA / "full_test"

folder.mkdir(exist_ok=True)

con.execute(f"""
    COPY (

        SELECT *

        FROM raw_train

    )

    TO '{(folder / "train.parquet").as_posix()}'

    (FORMAT PARQUET, COMPRESSION ZSTD)
""")

con.execute(f"""
    COPY (

        SELECT *

        FROM raw_test

    )

    TO '{(folder / "val_features.parquet").as_posix()}'

    (FORMAT PARQUET, COMPRESSION ZSTD)
""")


# 11. 正式训练集与测试集重叠检查

test_overlap = con.execute("""
    SELECT COUNT(*)

    FROM (

        SELECT pkg_no
        FROM raw_train

        INTERSECT

        SELECT pkg_no
        FROM raw_test
    )
""").fetchone()[0]

assert test_overlap == 0

print("\n===== Full Test Dataset =====")

print(f"Train rows: {TOTAL_TRAIN:,}")

print(f"Test rows: {TOTAL_TEST:,}")

print(f"Train-test overlap: {test_overlap}")


# 12. 全量训练标签质量核验

profile = con.execute("""
    SELECT

        COUNT(*) AS n,

        AVG(
            CAST(y_total_hours AS DOUBLE)
        ) AS mean_y,

        QUANTILE_CONT(
            CAST(y_total_hours AS DOUBLE),
            0.90
        ) AS p90,

        QUANTILE_CONT(
            CAST(y_total_hours AS DOUBLE),
            0.97
        ) AS p97,

        MAX(
            CAST(sign_time AS TIMESTAMP)
        ) AS max_sign,

        COUNT(*) FILTER (

            WHERE CAST(sign_time AS TIMESTAMP)
                >= TIMESTAMP '2026-09-21'

        ) AS additional_labels

    FROM raw_train
""").df()

print("\n===== Full Training Target Profile =====")

print(
    profile.round(4)
    .to_string(index=False)
)

assert profile.loc[0, "n"] == TOTAL_TRAIN

assert profile.loc[0, "additional_labels"] == 710621

records.append({

    "dataset": "full_test",

    "calibration_start": None,

    "calibration_end": None,

    "train_n": TOTAL_TRAIN,

    "prediction_n": TOTAL_TEST,

    "overlap": test_overlap,

    "mean_y": profile.loc[0, "mean_y"],

    "p90": profile.loc[0, "p90"],

    "p97": profile.loc[0, "p97"]
})


# 13. 保存数据构建记录

summary = pd.DataFrame(records)

summary.to_csv(
    OUTPUT / "35_full_dataset_summary.csv",
    index=False
)

print("\n===== Full Dataset Summary =====")

print(
    summary.round(4)
    .to_string(index=False)
)

print(
    "\nProtocol: offline block cross-fitting."
)

print(
    "Future training labels relative to "
    "calibration dates are intentionally allowed."
)

print(
    "Official test labels are not used."
)

print(
    "\nFull data preparation passed."
)

print(
    f"Total elapsed: "
    f"{time.time() - start:.2f} seconds"
)

con.close()