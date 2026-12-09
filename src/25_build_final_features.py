import sys
from pathlib import Path
import duckdb
import time

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

start = time.time()

con = duckdb.connect()

con.execute("SET memory_limit = '6GB'")
con.execute("SET threads = 8")

con.execute(f"""
    SET temp_directory = '{(DATA / 'temp').as_posix()}'
""")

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

cat_sql = ",\n".join(
    f"COALESCE({c}, '__MISSING__') AS {c}"
    for c in CAT_COLS
)

FOLD = sys.argv[1]
FOLDER = DATA / FOLD

datasets = {
    "train": FOLDER / "train.parquet",
    "val": FOLDER / "val_features.parquet"
}

for name, path in datasets.items():

    print(f"\n===== Building {name} features =====")

    label_sql = ""

    if name == "train":

        label_sql = """
            , CAST(y_total_hours AS FLOAT) AS y_total

            , CAST(
                CAST(y_total_hours AS DOUBLE) - d
                AS FLOAT
            ) AS y_remaining
        """

    query = f"""
        WITH raw AS (
            SELECT *,
                CAST(pay_time AS TIMESTAMP) AS pay,
                CAST(issue_time AS TIMESTAMP) AS issue,
                CAST(weight AS DOUBLE) AS w,
                CAST(pkg_goods_cnt AS DOUBLE) AS goods,

                EPOCH(
                    CAST(issue_time AS TIMESTAMP)
                    - CAST(pay_time AS TIMESTAMP)
                ) / 3600.0 AS d

            FROM read_parquet('{path.as_posix()}')
        )

        SELECT
            pkg_no,

            {cat_sql},

            CAST(w AS FLOAT) AS weight,

            CAST(
                LEAST(w, 30000)
                AS FLOAT
            ) AS weight_clipped,

            CAST(LN(1 + w) AS FLOAT)
                AS log_weight,

            CAST(goods AS FLOAT)
                AS goods_cnt,

            CAST(
                LN(1 + goods)
                AS FLOAT
            ) AS log_goods_cnt,

            CAST(
                LN(1 + w / GREATEST(goods, 1))
                AS FLOAT
            ) AS log_weight_per_goods,

            CAST(w > 30000 AS TINYINT)
                AS abnormal_weight,

            CAST(d AS FLOAT)
                AS pay_to_issue_hours,

            CAST(LN(1 + d) AS FLOAT)
                AS log_pay_to_issue,

            CAST(EXTRACT(dow FROM pay) AS TINYINT)
                AS pay_weekday,

            CAST(EXTRACT(hour FROM pay) AS TINYINT)
                AS pay_hour,

            CAST(EXTRACT(dow FROM issue) AS TINYINT)
                AS issue_weekday,

            CAST(EXTRACT(hour FROM issue) AS TINYINT)
                AS issue_hour,

            CAST(
                send_country_nm IS NULL AS TINYINT
            ) AS send_country_missing

            {label_sql}

        FROM raw
    """

    output_path = FOLDER / f"{name}_v1.parquet"

    con.execute(f"""
        COPY ({query})
        TO '{output_path.as_posix()}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    rows = con.execute(f"""
        SELECT COUNT(*)
        FROM read_parquet('{output_path.as_posix()}')
    """).fetchone()[0]

    schema = con.execute(f"""
        DESCRIBE SELECT *
        FROM read_parquet('{output_path.as_posix()}')
    """).df()

    print(f"Rows: {rows:,}")
    print(f"Columns: {len(schema)}")
    print(f"Size: {output_path.stat().st_size / 1024**2:.2f} MB")

    print(
        schema[
            ["column_name", "column_type"]
        ].to_string(index=False)
    )

    if name == "train":

        check = con.execute(f"""
            SELECT
                COUNT(*) FILTER (
                    WHERE y_remaining <= 0
                ) AS invalid_remaining,

                AVG(y_total) AS mean_total,

                AVG(y_remaining) AS mean_remaining,

                AVG(pay_to_issue_hours) AS mean_known

            FROM read_parquet('{output_path.as_posix()}')
        """).df()

        print("\nTarget check:")
        print(check.to_string(index=False))

print(f"\nTotal elapsed: {time.time() - start:.2f} seconds")

con.close()