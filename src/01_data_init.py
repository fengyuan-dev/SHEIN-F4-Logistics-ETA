from pathlib import Path
import duckdb
import time

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"

OUTPUT.mkdir(exist_ok=True)
(DATA / "temp").mkdir(exist_ok=True)

con = duckdb.connect()

con.execute("SET memory_limit = '6GB'")
con.execute("SET threads = 8")
con.execute("SET preserve_insertion_order = false")
con.execute(f"SET temp_directory = '{(DATA / 'temp').as_posix()}'")

start = time.time()

# 1. CSV 转换为 Parquet
datasets = {
    "train": "train_202608_0920",
    "test": "test_202609"
}

for name, filename in datasets.items():

    csv_path = DATA / f"{filename}.csv"
    parquet_path = DATA / f"{filename}.parquet"

    print(f"\n===== Converting {name} =====", flush=True)

    if not parquet_path.exists():

        con.execute(f"""
            COPY (
                SELECT *
                FROM read_csv_auto(
                    '{csv_path.as_posix()}',
                    sample_size = 100000,
                    all_varchar = true
                )
            )
            TO '{parquet_path.as_posix()}'
            (FORMAT PARQUET, COMPRESSION ZSTD)
        """)

    else:
        print("Parquet already exists.")

    print(
        f"CSV size: {csv_path.stat().st_size / 1024**2:.2f} MB"
    )

    print(
        f"Parquet size: {parquet_path.stat().st_size / 1024**2:.2f} MB"
    )

    con.execute(f"""
        CREATE VIEW {name} AS
        SELECT *
        FROM read_parquet('{parquet_path.as_posix()}')
    """)


# 2. 数据规模
print("\n===== Dataset Shape =====")

for name in datasets:

    rows = con.execute(
        f"SELECT COUNT(*) FROM {name}"
    ).fetchone()[0]

    cols = len(
        con.execute(f"DESCRIBE {name}").fetchall()
    )

    print(f"{name}: {rows:,} rows, {cols} columns")


# 3. 字段结构
print("\n===== Train Schema =====")

schema = con.execute("DESCRIBE train").df()

print(schema[["column_name", "column_type"]].to_string(index=False))

schema.to_csv(
    OUTPUT / "01_train_schema.csv",
    index=False,
    encoding="utf-8-sig"
)


# 4. 包裹编号检查
print("\n===== Package ID Check =====")

for name in datasets:

    result = con.execute(f"""
        SELECT
            COUNT(*) AS total_rows,
            COUNT(pkg_no) AS non_null_ids,
            COUNT(DISTINCT pkg_no) AS unique_ids,
            COUNT(pkg_no) - COUNT(DISTINCT pkg_no)
                AS duplicate_ids
        FROM {name}
    """).df()

    print(name)
    print(result.to_string(index=False))


# 5. 训练集与测试集重叠检查
print("\n===== Train-Test Overlap =====")

overlap = con.execute("""
    SELECT COUNT(*) FROM (
        SELECT pkg_no FROM train
        INTERSECT
        SELECT pkg_no FROM test
    )
""").fetchone()[0]

print("Overlapping packages:", overlap)


# 6. 时间范围检查
print("\n===== Time Range =====")

for name in datasets:

    result = con.execute(f"""
        SELECT
            MIN(TRY_CAST(pay_time AS TIMESTAMP)) AS min_pay,
            MAX(TRY_CAST(pay_time AS TIMESTAMP)) AS max_pay,
            MIN(TRY_CAST(issue_time AS TIMESTAMP)) AS min_issue,
            MAX(TRY_CAST(issue_time AS TIMESTAMP)) AS max_issue
        FROM {name}
    """).df()

    print(name)
    print(result.to_string(index=False))


sign_range = con.execute("""
    SELECT
        MIN(TRY_CAST(sign_time AS TIMESTAMP)) AS min_sign,
        MAX(TRY_CAST(sign_time AS TIMESTAMP)) AS max_sign
    FROM train
""").df()

print("\nSign time:")
print(sign_range.to_string(index=False))


# 7. Label 合法性检查
print("\n===== Label Check =====")

label_check = con.execute("""
    WITH t AS (
        SELECT
            TRY_CAST(y_total_hours AS DOUBLE) AS y,
            TRY_CAST(pay_time AS TIMESTAMP) AS pay,
            TRY_CAST(sign_time AS TIMESTAMP) AS sign
        FROM train
    )
    SELECT
        COUNT(*) AS total_rows,
        COUNT(*) FILTER (
            WHERE y IS NULL OR NOT ISFINITE(y)
        ) AS invalid_label,
        COUNT(*) FILTER (WHERE y <= 0) AS non_positive,
        COUNT(*) FILTER (WHERE y >= 2160) AS over_90_days,
        COUNT(*) FILTER (
            WHERE pay IS NULL OR sign IS NULL
        ) AS invalid_time,
        MIN(y) AS min_label,
        MAX(y) AS max_label,
        AVG(y) AS mean_label,
        MAX(
            ABS(
                y - EPOCH(sign - pay) / 3600.0
            )
        ) AS max_label_difference
    FROM t
""").df()

print(label_check.to_string(index=False))

label_check.to_csv(
    OUTPUT / "01_label_check.csv",
    index=False,
    encoding="utf-8-sig"
)

print(f"\nTotal elapsed: {time.time() - start:.2f} seconds")

con.close()