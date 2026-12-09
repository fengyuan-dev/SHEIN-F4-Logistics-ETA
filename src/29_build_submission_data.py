from pathlib import Path
import duckdb
import time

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

CAL_TRAIN_CUTOFF = "2026-08-25"
CAL_START = "2026-08-25"
CAL_END = "2026-09-01"
FINAL_CUTOFF = "2026-09-21"

CAL_FOLDER = DATA / "final_calibration"
TEST_FOLDER = DATA / "final_test"

CAL_FOLDER.mkdir(exist_ok=True)
TEST_FOLDER.mkdir(exist_ok=True)


# 1. 读取原始数据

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


# 2. 历史校准模型训练集

con.execute(f"""
    CREATE VIEW cal_train AS

    SELECT *

    FROM raw_train

    WHERE CAST(pay_time AS TIMESTAMP)
        < TIMESTAMP '{CAL_TRAIN_CUTOFF}'

      AND CAST(sign_time AS TIMESTAMP)
        < TIMESTAMP '{CAL_TRAIN_CUTOFF}'
""")


# 3. 校准候选包裹

con.execute(f"""
    CREATE VIEW cal_candidates AS

    SELECT *

    FROM raw_train

    WHERE CAST(pay_time AS TIMESTAMP)
        >= TIMESTAMP '{CAL_START}'

      AND CAST(pay_time AS TIMESTAMP)
        < TIMESTAMP '{CAL_END}'
""")


# 4. 可用校准标签

con.execute(f"""
    CREATE VIEW cal_val AS

    SELECT *

    FROM cal_candidates

    WHERE CAST(sign_time AS TIMESTAMP)
        < TIMESTAMP '{FINAL_CUTOFF}'
""")


# 5. 正式时间安全训练集

con.execute(f"""
    CREATE VIEW final_train AS

    SELECT *

    FROM raw_train

    WHERE CAST(pay_time AS TIMESTAMP)
        < TIMESTAMP '{FINAL_CUTOFF}'

      AND CAST(sign_time AS TIMESTAMP)
        < TIMESTAMP '{FINAL_CUTOFF}'
""")


# 6. 保存数据集

datasets = [
    (
        "SELECT * FROM cal_train",
        CAL_FOLDER / "train.parquet"
    ),
    (
        f"SELECT {feature_sql} FROM cal_val",
        CAL_FOLDER / "val_features.parquet"
    ),
    (
        "SELECT * FROM final_train",
        TEST_FOLDER / "train.parquet"
    ),
    (
        "SELECT * FROM raw_test",
        TEST_FOLDER / "val_features.parquet"
    )
]

for query, path in datasets:

    con.execute(f"""
        COPY ({query})

        TO '{path.as_posix()}'

        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    print(f"Saved: {path}")


# 7. 保存校准集标签
# 正式测试集没有真实标签

con.execute(f"""
    COPY (

        SELECT

            pkg_no,

            lgs_company_nm,

            CAST(y_total_hours AS DOUBLE)
                AS y_total_hours

        FROM cal_val
    )

    TO '{(CAL_FOLDER / "val_truth.csv").as_posix()}'

    (FORMAT CSV, HEADER)
""")


# 8. 样本量核验

print("\n===== Final Dataset Summary =====")

summary = []

for name in [
    "cal_train",
    "cal_candidates",
    "cal_val",
    "final_train",
    "raw_test"
]:

    n, unique_n = con.execute(f"""
        SELECT
            COUNT(*),
            COUNT(DISTINCT pkg_no)

        FROM {name}
    """).fetchone()

    assert n == unique_n

    summary.append({
        "dataset": name,
        "rows": n,
        "unique_pkg": unique_n
    })

import pandas as pd

summary = pd.DataFrame(summary)

print(summary.to_string(index=False))

summary.to_csv(
    OUTPUT / "29_dataset_summary.csv",
    index=False
)

test_n = con.execute("""
    SELECT COUNT(*) FROM raw_test
""").fetchone()[0]

assert test_n == 911415


# 9. 泄漏及重叠检查

checks = {

    "cal_train_future": f"""
        SELECT COUNT(*)

        FROM cal_train

        WHERE CAST(sign_time AS TIMESTAMP)
            >= TIMESTAMP '{CAL_TRAIN_CUTOFF}'
    """,

    "cal_label_future": f"""
        SELECT COUNT(*)

        FROM cal_val

        WHERE CAST(sign_time AS TIMESTAMP)
            >= TIMESTAMP '{FINAL_CUTOFF}'
    """,

    "final_train_future": f"""
        SELECT COUNT(*)

        FROM final_train

        WHERE CAST(sign_time AS TIMESTAMP)
            >= TIMESTAMP '{FINAL_CUTOFF}'
    """,

    "cal_overlap": """
        SELECT COUNT(*)

        FROM (
            SELECT pkg_no FROM cal_train

            INTERSECT

            SELECT pkg_no FROM cal_val
        )
    """,

    "test_overlap": """
        SELECT COUNT(*)

        FROM (
            SELECT pkg_no FROM final_train

            INTERSECT

            SELECT pkg_no FROM raw_test
        )
    """
}

print("\n===== Leakage Checks =====")

for name, query in checks.items():

    result = con.execute(query).fetchone()[0]

    print(f"{name}: {result}")

    assert result == 0


# 10. 校准标签成熟度

print("\n===== Final Calibration Availability =====")

availability = con.execute(f"""
    SELECT

        lgs_company_nm,

        COUNT(*) AS candidate_n,

        COUNT(*) FILTER (
            WHERE CAST(sign_time AS TIMESTAMP)
                < TIMESTAMP '{FINAL_CUTOFF}'
        ) AS available_n,

        AVG(
            (
                CAST(sign_time AS TIMESTAMP)
                < TIMESTAMP '{FINAL_CUTOFF}'
            )::INT
        ) * 100 AS retention_pct,

        AVG(
            CAST(y_total_hours AS DOUBLE)
        ) FILTER (
            WHERE CAST(sign_time AS TIMESTAMP)
                < TIMESTAMP '{FINAL_CUTOFF}'
        ) AS available_mean,

        QUANTILE_CONT(
            CAST(y_total_hours AS DOUBLE),
            0.97
        ) FILTER (
            WHERE CAST(sign_time AS TIMESTAMP)
                < TIMESTAMP '{FINAL_CUTOFF}'
        ) AS available_p97

    FROM cal_candidates

    GROUP BY lgs_company_nm

    ORDER BY lgs_company_nm
""").df()

print(
    availability.round(4).to_string(index=False)
)

availability.to_csv(
    OUTPUT / "29_calibration_availability.csv",
    index=False
)

assert len(availability) == 8
assert (availability["available_n"] > 0).all()


# 11. 正式训练集标签分布

print("\n===== Final Training Target Profile =====")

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
        ) AS max_sign

    FROM final_train
""").df()

print(profile.to_string(index=False))

print("\nFinal data preparation passed.")

print(
    f"Total elapsed: "
    f"{time.time() - start:.2f} seconds"
)

con.close()