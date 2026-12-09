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
    SET temp_directory = '{(DATA / 'temp').as_posix()}'
""")

FOLD = "fold1"
CUTOFF = "2026-09-01"

FOLDER = DATA / FOLD


# 1. 构建历史物流数据

con.execute(f"""
    CREATE VIEW history AS

    WITH raw AS (
        SELECT
            pkg_no,
            lgs_company_nm,
            shpp_chnl,

            CAST(pay_time AS TIMESTAMP) AS pay,
            CAST(issue_time AS TIMESTAMP) AS issue,
            CAST(sign_time AS TIMESTAMP) AS sign,

            TRY_CAST(
                goods_send_time AS TIMESTAMP
            ) AS goods_send,

            TRY_CAST(
                accept_time AS TIMESTAMP
            ) AS accept,

            CAST(y_total_hours AS DOUBLE) AS y

        FROM read_parquet(
            '{(FOLDER / "train.parquet").as_posix()}'
        )
    ),

    durations AS (
        SELECT
            *,

            EPOCH(sign - issue)
                / 3600.0 AS remaining,

            EPOCH(goods_send - issue)
                / 3600.0 AS warehouse,

            EPOCH(accept - goods_send)
                / 3600.0 AS transportation,

            EPOCH(sign - accept)
                / 3600.0 AS last_mile

        FROM raw
        WHERE sign < TIMESTAMP '{CUTOFF}'
    )

    SELECT
        pkg_no,
        lgs_company_nm,
        shpp_chnl,
        y,
        remaining,

        CAST(sign AS DATE) + 1
            AS available_date,

        CASE
            WHEN goods_send BETWEEN issue AND sign
            THEN warehouse
            ELSE NULL
        END AS warehouse,

        CASE
            WHEN goods_send >= issue
              AND accept BETWEEN goods_send AND sign
            THEN transportation
            ELSE NULL
        END AS transportation,

        CASE
            WHEN accept BETWEEN issue AND sign
            THEN last_mile
            ELSE NULL
        END AS last_mile

    FROM durations
""")


# 2. 检查物流环节耗时

print("\n===== Historical Stage Quality =====")

records = []

for col in [
    "remaining",
    "warehouse",
    "transportation",
    "last_mile"
]:

    result = con.execute(f"""
        SELECT
            COUNT(*) AS n,
            COUNT({col}) AS valid_n,

            COUNT({col}) * 100.0
                / COUNT(*) AS valid_pct,

            AVG({col}) AS mean,

            QUANTILE_CONT({col}, 0.50) AS p50,
            QUANTILE_CONT({col}, 0.90) AS p90,
            QUANTILE_CONT({col}, 0.97) AS p97,

            MAX({col}) AS max

        FROM history
    """).df()

    result["stage"] = col
    records.append(result)

import pandas as pd

quality = pd.concat(records, ignore_index=True)

print(quality.round(4).to_string(index=False))

quality.to_csv(
    OUTPUT / "14_stage_quality.csv",
    index=False
)


# 3. 构建每日累计历史快照

metrics = [
    ("y", "total"),
    ("remaining", "remaining"),
    ("warehouse", "warehouse"),
    ("transportation", "transportation"),
    ("last_mile", "last_mile")
]

groupings = {
    "carrier": ["lgs_company_nm"],

    "channel": [
        "lgs_company_nm",
        "shpp_chnl"
    ]
}

for prefix, cols in groupings.items():

    keys = ", ".join(cols)

    daily_metrics = []

    cumulative_metrics = []

    for source, name in metrics:

        daily_metrics.extend([
            f"SUM({source}) AS sum_{name}",
            f"COUNT({source}) AS count_{name}"
        ])

        cumulative_metrics.append(f"""
            CAST(
                SUM(sum_{name}) OVER w
                / NULLIF(
                    SUM(count_{name}) OVER w, 0
                )
                AS FLOAT
            ) AS hist_{prefix}_{name}_mean
        """)

    daily_sql = ", ".join(daily_metrics)
    cumulative_sql = ", ".join(cumulative_metrics)

    con.execute(f"""
        CREATE TABLE hist_{prefix} AS

        WITH daily AS (
            SELECT
                {keys},
                available_date,

                COUNT(*) AS n,

                SUM(
                    CASE WHEN y > 336
                    THEN 1 ELSE 0 END
                ) AS severe_n,

                {daily_sql}

            FROM history

            GROUP BY
                {keys},
                available_date
        )

        SELECT
            {keys},
            available_date,

            SUM(n) OVER w
                AS hist_{prefix}_count,

            CAST(
                SUM(severe_n) OVER w
                / SUM(n) OVER w
                AS FLOAT
            ) AS hist_{prefix}_over14_rate,

            {cumulative_sql}

        FROM daily

        WINDOW w AS (
            PARTITION BY {keys}

            ORDER BY available_date

            ROWS BETWEEN
                UNBOUNDED PRECEDING
                AND CURRENT ROW
        )
    """)

    print(f"\n===== {prefix} History =====")

    print(con.execute(f"""
        SELECT
            COUNT(*) AS snapshot_rows,
            MIN(available_date) AS first_date,
            MAX(available_date) AS last_date
        FROM hist_{prefix}
    """).df().to_string(index=False))


# 4. 将历史快照匹配至训练集和验证集

datasets = {
    "train": (
        FOLDER / "train.parquet",
        FOLDER / "train_v1.parquet"
    ),

    "val": (
        FOLDER / "val_features.parquet",
        FOLDER / "val_v1.parquet"
    )
}

for name, (raw_path, v1_path) in datasets.items():

    print(f"\n===== Building {name} V2 =====")

    output_path = FOLDER / f"{name}_v2.parquet"

    if name == "train":

        asof_date = """
            CAST(issue_time AS DATE)
        """

    else:

        # 验证集使用切分日期之前的历史信息
        asof_date = f"""
            LEAST(
                CAST(issue_time AS DATE),
                DATE '{CUTOFF}'
            )
        """

    query = f"""
        WITH base AS (
            SELECT
                v.*,
                {asof_date} AS snapshot_date

            FROM read_parquet(
                '{v1_path.as_posix()}'
            ) v

            JOIN read_parquet(
                '{raw_path.as_posix()}'
            ) r USING (pkg_no)
        )

        SELECT
            b.* EXCLUDE (snapshot_date),

            c.* EXCLUDE (
                lgs_company_nm,
                available_date
            ),

            h.* EXCLUDE (
                lgs_company_nm,
                shpp_chnl,
                available_date
            )

        FROM base b

        ASOF LEFT JOIN hist_carrier c

            ON b.lgs_company_nm = c.lgs_company_nm

            AND b.snapshot_date >= c.available_date

        ASOF LEFT JOIN hist_channel h

            ON b.lgs_company_nm = h.lgs_company_nm

            AND b.shpp_chnl = h.shpp_chnl

            AND b.snapshot_date >= h.available_date
    """

    con.execute(f"""
        COPY ({query})
        TO '{output_path.as_posix()}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    expected_n = con.execute(f"""
        SELECT COUNT(*)
        FROM read_parquet('{v1_path.as_posix()}')
    """).fetchone()[0]

    check = con.execute(f"""
        SELECT
            COUNT(*) AS n,

            COUNT(DISTINCT pkg_no)
                AS unique_pkg,

            AVG(
                (hist_carrier_count IS NULL)::INT
            ) * 100 AS carrier_missing_pct,

            AVG(
                (hist_channel_count IS NULL)::INT
            ) * 100 AS channel_missing_pct,

            AVG(hist_carrier_count)
                AS mean_carrier_history,

            AVG(hist_channel_count)
                AS mean_channel_history

        FROM read_parquet(
            '{output_path.as_posix()}'
        )
    """).df()

    print(check.round(4).to_string(index=False))

    assert check.loc[0, "n"] == expected_n

    assert check.loc[0, "unique_pkg"] == expected_n

    schema = con.execute(f"""
        DESCRIBE SELECT *
        FROM read_parquet(
            '{output_path.as_posix()}'
        )
    """).df()

    print(f"Columns: {len(schema)}")

    print(
        f"Size: "
        f"{output_path.stat().st_size / 1024**2:.2f} MB"
    )


print(
    f"\nTotal elapsed: "
    f"{time.time() - start:.2f} seconds"
)

con.close()