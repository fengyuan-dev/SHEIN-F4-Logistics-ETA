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
WINDOW = 7
MIN_COUNT = 30

FOLDER = DATA / FOLD


# 1. 构建历史物流事件数据
# 不要求整个包裹在截止日前完成签收
# 仅要求相应物流阶段已经完成

con.execute(f"""
    CREATE VIEW raw_history AS

    SELECT
        pkg_no,
        lgs_company_nm,
        shpp_chnl,

        CAST(issue_time AS TIMESTAMP) AS issue,

        TRY_CAST(
            goods_send_time AS TIMESTAMP
        ) AS goods_send,

        TRY_CAST(
            accept_time AS TIMESTAMP
        ) AS accept,

        TRY_CAST(
            sign_time AS TIMESTAMP
        ) AS sign

    FROM read_parquet(
        '{(DATA / "train_202608_0920.parquet").as_posix()}'
    )

    WHERE CAST(issue_time AS TIMESTAMP)
        < TIMESTAMP '{CUTOFF}'
""")


# 2. 按物流阶段分别确定可用时间

con.execute(f"""
    CREATE TABLE stage_events AS

    SELECT
        lgs_company_nm,
        shpp_chnl,

        CAST(goods_send AS DATE) AS event_date,

        'warehouse' AS stage,

        EPOCH(goods_send - issue)
            / 3600.0 AS duration

    FROM raw_history

    WHERE goods_send >= issue

      AND goods_send < TIMESTAMP '{CUTOFF}'


    UNION ALL


    SELECT
        lgs_company_nm,
        shpp_chnl,

        CAST(accept AS DATE) AS event_date,

        'transportation' AS stage,

        EPOCH(accept - goods_send)
            / 3600.0 AS duration

    FROM raw_history

    WHERE goods_send >= issue

      AND accept >= goods_send

      AND accept < TIMESTAMP '{CUTOFF}'


    UNION ALL


    SELECT
        lgs_company_nm,
        shpp_chnl,

        CAST(sign AS DATE) AS event_date,

        'last_mile' AS stage,

        EPOCH(sign - accept)
            / 3600.0 AS duration

    FROM raw_history

    WHERE accept >= issue

      AND sign >= accept

      AND sign < TIMESTAMP '{CUTOFF}'
""")


# 3. 物流阶段统计核验

print("\n===== Stage Event Quality =====")

quality = con.execute("""
    SELECT
        stage,
        COUNT(*) AS n,
        MIN(event_date) AS first_date,
        MAX(event_date) AS last_date,
        AVG(duration) AS mean,
        QUANTILE_CONT(duration, 0.90) AS p90,
        QUANTILE_CONT(duration, 0.97) AS p97

    FROM stage_events

    GROUP BY stage

    ORDER BY stage
""").df()

print(quality.to_string(index=False))

quality.to_csv(
    OUTPUT / "20_stage_event_quality.csv",
    index=False
)


# 4. 构建7天滚动历史统计
# 某日快照仅使用此前7个完整自然日的数据

groupings = {
    "carrier": ["lgs_company_nm"],

    "channel": [
        "lgs_company_nm",
        "shpp_chnl"
    ]
}

stages = [
    "warehouse",
    "transportation",
    "last_mile"
]

for prefix, cols in groupings.items():

    keys = ", ".join(cols)

    feature_sql = []

    for stage in stages:

        feature_sql.append(f"""
            CAST(
                CASE
                    WHEN SUM(n) FILTER (
                        WHERE stage = '{stage}'
                    ) >= {MIN_COUNT}

                    THEN

                        SUM(total_duration) FILTER (
                            WHERE stage = '{stage}'
                        )

                        /

                        NULLIF(
                            SUM(n) FILTER (
                                WHERE stage = '{stage}'
                            ), 0
                        )

                    ELSE NULL
                END

                AS FLOAT

            ) AS hist_{prefix}_{stage}_mean
        """)

    features = ", ".join(feature_sql)

    con.execute(f"""
        CREATE TABLE rolling_{prefix} AS

        WITH daily AS (
            SELECT
                {keys},
                event_date,
                stage,

                COUNT(*) AS n,

                SUM(duration)
                    AS total_duration

            FROM stage_events

            GROUP BY
                {keys},
                event_date,
                stage
        ),

        expanded AS (
            SELECT
                {keys},
                stage,
                n,
                total_duration,

                event_date
                    + CAST(offset_day AS INTEGER)
                    AS snapshot_date

            FROM daily

            CROSS JOIN RANGE(
                1, {WINDOW + 1}
            ) AS offsets(offset_day)
        )

        SELECT
            {keys},
            snapshot_date,

            {features}

        FROM expanded

        WHERE snapshot_date
            <= DATE '{CUTOFF}'

          AND snapshot_date
            >= DATE '2026-08-01' + {WINDOW}

        GROUP BY
            {keys},
            snapshot_date
    """)

    print(f"\n===== Rolling {prefix} =====")

    print(con.execute(f"""
        SELECT
            COUNT(*) AS snapshot_rows,

            MIN(snapshot_date) AS first_date,

            MAX(snapshot_date) AS last_date

        FROM rolling_{prefix}
    """).df().to_string(index=False))


# 5. 匹配历史快照

datasets = {
    "train": FOLDER / "train.parquet",

    "val": FOLDER / "val_features.parquet"
}

for name, raw_path in datasets.items():

    print(f"\n===== Building {name} V3 =====")

    v1_path = FOLDER / f"{name}_v1.parquet"

    output_path = FOLDER / f"{name}_v3.parquet"

    if name == "train":

        snapshot_date = """
            CAST(r.issue_time AS DATE)
        """

    else:

        snapshot_date = f"""
            LEAST(
                CAST(r.issue_time AS DATE),
                DATE '{CUTOFF}'
            )
        """

    query = f"""
        WITH base AS (
            SELECT
                v.*,

                {snapshot_date}
                    AS snapshot_date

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
                snapshot_date
            ),

            h.* EXCLUDE (
                lgs_company_nm,
                shpp_chnl,
                snapshot_date
            )

        FROM base b

        LEFT JOIN rolling_carrier c

            ON b.lgs_company_nm = c.lgs_company_nm

           AND b.snapshot_date = c.snapshot_date

        LEFT JOIN rolling_channel h

            ON b.lgs_company_nm = h.lgs_company_nm

           AND b.shpp_chnl = h.shpp_chnl

           AND b.snapshot_date = h.snapshot_date
    """

    con.execute(f"""
        COPY ({query})

        TO '{output_path.as_posix()}'

        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)


    # 6. 数据核验

    expected_n = con.execute(f"""
        SELECT COUNT(*)

        FROM read_parquet(
            '{v1_path.as_posix()}'
        )
    """).fetchone()[0]

    check = con.execute(f"""
        SELECT
            COUNT(*) AS n,

            COUNT(DISTINCT pkg_no)
                AS unique_pkg

        FROM read_parquet(
            '{output_path.as_posix()}'
        )
    """).df()

    assert check.loc[0, "n"] == expected_n

    assert check.loc[0, "unique_pkg"] == expected_n

    schema = con.execute(f"""
        DESCRIBE SELECT *

        FROM read_parquet(
            '{output_path.as_posix()}'
        )
    """).df()

    print(check.to_string(index=False))

    print(f"Columns: {len(schema)}")

    print(
        f"Size: "
        f"{output_path.stat().st_size / 1024**2:.2f} MB"
    )


    # 7. 历史特征缺失率

    print("\nHistorical Feature Coverage:")

    history_cols = [
        c for c in schema["column_name"]
        if c.startswith("hist_")
    ]

    assert len(history_cols) == 6

    records = []

    for col in history_cols:

        result = con.execute(f"""
            SELECT

                AVG(
                    ({col} IS NULL)::INT
                ) * 100 AS missing_pct,

                AVG({col}) AS mean,

                STDDEV_POP({col}) AS std

            FROM read_parquet(
                '{output_path.as_posix()}'
            )
        """).df()

        result["feature"] = col

        records.append(result)

    import pandas as pd

    summary = pd.concat(
        records,
        ignore_index=True
    )

    print(summary[[
        "feature",
        "missing_pct",
        "mean",
        "std"
    ]].round(4).to_string(index=False))

    summary.to_csv(
        OUTPUT / f"20_{name}_history_profile.csv",
        index=False
    )


print(
    f"\nTotal elapsed: "
    f"{time.time() - start:.2f} seconds"
)

con.close()