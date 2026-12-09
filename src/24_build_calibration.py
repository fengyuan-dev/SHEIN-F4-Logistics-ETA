from pathlib import Path
import duckdb
import time

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

start = time.time()

con = duckdb.connect()

con.execute("SET memory_limit = '6GB'")
con.execute("SET threads = 8")
con.execute("SET preserve_insertion_order = false")

con.execute(f"""
    SET temp_directory =
    '{(DATA / "temp").as_posix()}'
""")

FOLDER = DATA / "calibration"
FOLDER.mkdir(exist_ok=True)

TRAIN_CUTOFF = "2026-08-18"

CAL_START = "2026-08-18"
CAL_END = "2026-08-25"

LABEL_CUTOFF = "2026-09-12"

raw_path = DATA / "train_202608_0920.parquet"
test_path = DATA / "test_202609.parquet"


# 1. 读取原始数据

con.execute(f"""
    CREATE VIEW raw_train AS

    SELECT *

    FROM read_parquet(
        '{raw_path.as_posix()}'
    )
""")


# 2. 获取允许使用的输入字段

features = con.execute(f"""
    DESCRIBE SELECT *

    FROM read_parquet(
        '{test_path.as_posix()}'
    )
""").df()["column_name"].tolist()

feature_sql = ", ".join(
    f'"{c}"' for c in features
)

assert len(features) == 23


# 3. 历史回测模型训练集

con.execute(f"""
    CREATE VIEW cal_train AS

    SELECT *

    FROM raw_train

    WHERE CAST(pay_time AS TIMESTAMP)
        < TIMESTAMP '{TRAIN_CUTOFF}'

      AND CAST(sign_time AS TIMESTAMP)
        < TIMESTAMP '{TRAIN_CUTOFF}'
""")


# 4. 校准集候选包裹

con.execute(f"""
    CREATE VIEW cal_candidates AS

    SELECT *

    FROM raw_train

    WHERE CAST(pay_time AS TIMESTAMP)
        >= TIMESTAMP '{CAL_START}'

      AND CAST(pay_time AS TIMESTAMP)
        < TIMESTAMP '{CAL_END}'
""")


# 5. 仅保留9月12日前可获得的标签

con.execute(f"""
    CREATE VIEW cal_val AS

    SELECT *

    FROM cal_candidates

    WHERE CAST(sign_time AS TIMESTAMP)
        < TIMESTAMP '{LABEL_CUTOFF}'
""")


# 6. 输出数据集

con.execute(f"""
    COPY (
        SELECT * FROM cal_train
    )

    TO '{(FOLDER / "train.parquet").as_posix()}'

    (FORMAT PARQUET, COMPRESSION ZSTD)
""")

con.execute(f"""
    COPY (
        SELECT {feature_sql}

        FROM cal_val
    )

    TO '{(FOLDER / "val_features.parquet").as_posix()}'

    (FORMAT PARQUET, COMPRESSION ZSTD)
""")

con.execute(f"""
    COPY (
        SELECT
            pkg_no,
            lgs_company_nm,

            CAST(y_total_hours AS DOUBLE)
                AS y_total_hours

        FROM cal_val
    )

    TO '{(FOLDER / "val_truth.csv").as_posix()}'

    (FORMAT CSV, HEADER)
""")


# 7. 核验样本数量及时间边界

train_n = con.execute("""
    SELECT COUNT(*) FROM cal_train
""").fetchone()[0]

candidate_n = con.execute("""
    SELECT COUNT(*) FROM cal_candidates
""").fetchone()[0]

cal_n = con.execute("""
    SELECT COUNT(*) FROM cal_val
""").fetchone()[0]

overlap = con.execute("""
    SELECT COUNT(*)

    FROM (
        SELECT pkg_no FROM cal_train

        INTERSECT

        SELECT pkg_no FROM cal_val
    )
""").fetchone()[0]

train_leakage = con.execute(f"""
    SELECT COUNT(*)

    FROM cal_train

    WHERE CAST(sign_time AS TIMESTAMP)
        >= TIMESTAMP '{TRAIN_CUTOFF}'
""").fetchone()[0]

cal_leakage = con.execute(f"""
    SELECT COUNT(*)

    FROM cal_val

    WHERE CAST(sign_time AS TIMESTAMP)
        >= TIMESTAMP '{LABEL_CUTOFF}'
""").fetchone()[0]


print("\n===== Calibration Split =====")

print(f"Train rows: {train_n:,}")

print(f"Calibration candidates: {candidate_n:,}")

print(f"Available calibration labels: {cal_n:,}")

print(
    f"Observed cohort retention: "
    f"{cal_n / candidate_n * 100:.4f}%"
)

print(f"Overlap: {overlap}")

print(f"Train future leakage: {train_leakage}")

print(f"Calibration future leakage: {cal_leakage}")

assert overlap == 0

assert train_leakage == 0

assert cal_leakage == 0

assert train_n > 0

assert cal_n > 0


# 8. 各服务商标签可用率

print("\n===== Carrier Label Availability =====")

detail = con.execute(f"""
    SELECT
        lgs_company_nm,

        COUNT(*) AS candidate_n,

        COUNT(*) FILTER (
            WHERE CAST(sign_time AS TIMESTAMP)
                < TIMESTAMP '{LABEL_CUTOFF}'
        ) AS available_n,

        AVG(
            (
                CAST(sign_time AS TIMESTAMP)
                < TIMESTAMP '{LABEL_CUTOFF}'
            )::INT
        ) * 100 AS retention_pct,

        AVG(
            CAST(y_total_hours AS DOUBLE)
        ) FILTER (
            WHERE CAST(sign_time AS TIMESTAMP)
                < TIMESTAMP '{LABEL_CUTOFF}'
        ) AS available_mean,

        QUANTILE_CONT(
            CAST(y_total_hours AS DOUBLE),
            0.97
        ) FILTER (
            WHERE CAST(sign_time AS TIMESTAMP)
                < TIMESTAMP '{LABEL_CUTOFF}'
        ) AS available_p97

    FROM cal_candidates

    GROUP BY lgs_company_nm

    ORDER BY lgs_company_nm
""").df()

print(
    detail.round(4).to_string(index=False)
)

detail.to_csv(
    ROOT / "outputs" /
    "24_calibration_availability.csv",
    index=False
)

assert len(detail) == 8
assert (detail["available_n"] > 0).all()


# 9. 日期核验

print("\n===== Date Range Check =====")

check = con.execute("""
    SELECT
        'train' AS dataset,

        MIN(CAST(pay_time AS TIMESTAMP))
            AS min_pay,

        MAX(CAST(pay_time AS TIMESTAMP))
            AS max_pay,

        MAX(CAST(sign_time AS TIMESTAMP))
            AS max_sign

    FROM cal_train

    UNION ALL

    SELECT
        'calibration',

        MIN(CAST(pay_time AS TIMESTAMP)),

        MAX(CAST(pay_time AS TIMESTAMP)),

        MAX(CAST(sign_time AS TIMESTAMP))

    FROM cal_val
""").df()

print(check.to_string(index=False))

print("\nCalibration split passed.")

print(
    f"Total elapsed: "
    f"{time.time() - start:.2f} seconds"
)

con.close()