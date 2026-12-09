from pathlib import Path
import duckdb
import pandas as pd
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
    SET temp_directory = '{(DATA / 'temp').as_posix()}'
""")

con.execute(f"""
    CREATE VIEW train AS
    SELECT * FROM read_parquet(
        '{(DATA / "train_202608_0920.parquet").as_posix()}'
    )
""")

con.execute(f"""
    CREATE VIEW test AS
    SELECT * FROM read_parquet(
        '{(DATA / "test_202609.parquet").as_posix()}'
    )
""")


# 1. 字段缺失率与唯一值分析

print("\n===== Field Profile =====", flush=True)

profiles = {}

for name in ["train", "test"]:

    columns = con.execute(
        f"DESCRIBE {name}"
    ).df()["column_name"].tolist()

    total = con.execute(
        f"SELECT COUNT(*) FROM {name}"
    ).fetchone()[0]

    records = []

    for col in columns:

        missing, unique = con.execute(f"""
            SELECT
                COUNT(*) FILTER (
                    WHERE "{col}" IS NULL
                    OR TRIM("{col}") = ''
                ),
                COUNT(DISTINCT NULLIF(TRIM("{col}"), ''))
            FROM {name}
        """).fetchone()

        records.append({
            "column": col,
            "missing_count": missing,
            "missing_pct": round(missing / total * 100, 4),
            "unique_count": unique
        })

    profile = pd.DataFrame(records)
    profiles[name] = profile

    profile.to_csv(
        OUTPUT / f"02_{name}_profile.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\n{name}:")
    print(profile.to_string(index=False))


# 2. 训练集与测试集字段差异

print("\n===== Train-Test Profile Comparison =====")

comparison = profiles["train"].merge(
    profiles["test"],
    on="column",
    suffixes=("_train", "_test")
)

comparison["missing_pct_diff"] = (
    comparison["missing_pct_test"]
    - comparison["missing_pct_train"]
)

comparison.to_csv(
    OUTPUT / "02_profile_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

print(comparison[[
    "column",
    "missing_pct_train",
    "missing_pct_test",
    "missing_pct_diff",
    "unique_count_train",
    "unique_count_test"
]].to_string(index=False))


# 3. 测试集未知类别分析

print("\n===== Unseen Categories =====")

exclude = [
    "pkg_no",
    "pkg_goods_cnt",
    "weight",
    "pay_time",
    "issue_time"
]

cat_columns = [
    c for c in profiles["test"]["column"]
    if c not in exclude
]

records = []

for col in cat_columns:

    result = con.execute(f"""
        WITH train_values AS (
            SELECT DISTINCT "{col}" AS category
            FROM train
            WHERE "{col}" IS NOT NULL
              AND TRIM("{col}") <> ''
        ),
        test_counts AS (
            SELECT
                "{col}" AS category,
                COUNT(*) AS n
            FROM test
            WHERE "{col}" IS NOT NULL
              AND TRIM("{col}") <> ''
            GROUP BY "{col}"
        )
        SELECT
            COUNT(*) FILTER (
                WHERE tr.category IS NULL
            ) AS unseen_categories,

            COALESCE(SUM(te.n) FILTER (
                WHERE tr.category IS NULL
            ), 0) AS unseen_rows,

            SUM(te.n) AS non_null_test_rows

        FROM test_counts te
        LEFT JOIN train_values tr
            ON te.category = tr.category
    """).fetchone()

    unseen_categories, unseen_rows, non_null = result

    records.append({
        "column": col,
        "unseen_categories": unseen_categories,
        "unseen_rows": unseen_rows,
        "unseen_pct": round(
            unseen_rows / non_null * 100, 4
        ) if non_null else 0
    })

unseen = pd.DataFrame(records)

unseen.to_csv(
    OUTPUT / "02_unseen_categories.csv",
    index=False,
    encoding="utf-8-sig"
)

print(unseen.to_string(index=False))


# 4. 数值字段分布

print("\n===== Numerical Feature Profile =====")

records = []

for name in ["train", "test"]:

    for col in ["weight", "pkg_goods_cnt"]:

        result = con.execute(f"""
            WITH t AS (
                SELECT TRY_CAST("{col}" AS DOUBLE) AS x
                FROM {name}
            )
            SELECT
                COUNT(*) FILTER (
                    WHERE x IS NULL OR NOT ISFINITE(x)
                ) AS invalid_count,

                COUNT(*) FILTER (
                    WHERE x <= 0
                ) AS non_positive,

                MIN(x),
                AVG(x),
                QUANTILE_CONT(x, 0.01),
                QUANTILE_CONT(x, 0.50),
                QUANTILE_CONT(x, 0.90),
                QUANTILE_CONT(x, 0.99),
                MAX(x)

            FROM t
        """).fetchone()

        records.append({
            "dataset": name,
            "column": col,
            "invalid_count": result[0],
            "non_positive": result[1],
            "min": result[2],
            "mean": result[3],
            "p01": result[4],
            "p50": result[5],
            "p90": result[6],
            "p99": result[7],
            "max": result[8]
        })

numeric = pd.DataFrame(records)

numeric.to_csv(
    OUTPUT / "02_numeric_profile.csv",
    index=False,
    encoding="utf-8-sig"
)

print(numeric.to_string(index=False))


# 5. 支付至流入耗时检查

print("\n===== Pay-to-Issue Duration =====")

records = []

for name in ["train", "test"]:

    result = con.execute(f"""
        WITH t AS (
            SELECT
                EPOCH(
                    TRY_CAST(issue_time AS TIMESTAMP)
                    - TRY_CAST(pay_time AS TIMESTAMP)
                ) / 3600.0 AS hours
            FROM {name}
        )
        SELECT
            COUNT(*) FILTER (
                WHERE hours IS NULL
            ),
            COUNT(*) FILTER (
                WHERE hours < 0
            ),
            COUNT(*) FILTER (
                WHERE hours = 0
            ),
            MIN(hours),
            AVG(hours),
            QUANTILE_CONT(hours, 0.50),
            QUANTILE_CONT(hours, 0.90),
            QUANTILE_CONT(hours, 0.99),
            MAX(hours)
        FROM t
    """).fetchone()

    records.append({
        "dataset": name,
        "invalid_time": result[0],
        "negative_count": result[1],
        "zero_count": result[2],
        "min_hours": result[3],
        "mean_hours": result[4],
        "p50_hours": result[5],
        "p90_hours": result[6],
        "p99_hours": result[7],
        "max_hours": result[8]
    })

duration = pd.DataFrame(records)

duration.to_csv(
    OUTPUT / "02_pay_issue_duration.csv",
    index=False,
    encoding="utf-8-sig"
)

print(duration.to_string(index=False))

print(f"\nTotal elapsed: {time.time() - start:.2f} seconds")

con.close()