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

MIN_COUNT = 100


for dataset in [
    "offline_fold1",
    "offline_fold2",
    "offline_fold3",
    "full_test"
]:

    print(f"\n===== Dataset: {dataset} =====")

    folder = DATA / dataset

    save_folder = OUTPUT / dataset

    save_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    train_path = folder / "train.parquet"
    val_path = folder / "val_features.parquet"


    # 1. 读取训练样本

    con.execute(f"""
        CREATE OR REPLACE VIEW train AS

        SELECT
            lgs_company_nm,
            shpp_chnl,
            shpp_prvn_nm,

            EPOCH(
                CAST(sign_time AS TIMESTAMP)
                -
                CAST(issue_time AS TIMESTAMP)
            ) / 3600.0 AS z

        FROM read_parquet(
            '{train_path.as_posix()}'
        )
    """)


    # 2. 读取待预测包裹

    con.execute(f"""
        CREATE OR REPLACE VIEW val AS

        SELECT
            pkg_no,
            lgs_company_nm,
            shpp_chnl,
            shpp_prvn_nm,

            EPOCH(
                CAST(issue_time AS TIMESTAMP)
                -
                CAST(pay_time AS TIMESTAMP)
            ) / 3600.0 AS d

        FROM read_parquet(
            '{val_path.as_posix()}'
        )
    """)


    # 3. 全局剩余时效分位数

    con.execute("""
        CREATE OR REPLACE TABLE global_stats AS

        SELECT

            GREATEST(
                QUANTILE_CONT(z, 0.90),
                QUANTILE_CONT(z, 0.97) - 24
            ) AS global_promise

        FROM train
    """)


    # 4. 服务商级统计

    con.execute("""
        CREATE OR REPLACE TABLE carrier_stats AS

        SELECT

            lgs_company_nm,

            COUNT(*) AS carrier_n,

            GREATEST(
                QUANTILE_CONT(z, 0.90),
                QUANTILE_CONT(z, 0.97) - 24
            ) AS carrier_promise

        FROM train

        GROUP BY lgs_company_nm
    """)


    # 5. 服务商、渠道、目的州联合统计

    con.execute(f"""
        CREATE OR REPLACE TABLE province_stats AS

        SELECT

            lgs_company_nm,
            shpp_chnl,
            shpp_prvn_nm,

            COUNT(*) AS group_n,

            GREATEST(
                QUANTILE_CONT(z, 0.90),
                QUANTILE_CONT(z, 0.97) - 24
            ) AS group_promise

        FROM train

        GROUP BY
            lgs_company_nm,
            shpp_chnl,
            shpp_prvn_nm

        HAVING COUNT(*) >= {MIN_COUNT}
    """)


    # 6. 匹配统计预测结果

    con.execute("""
        CREATE OR REPLACE TABLE prediction AS

        SELECT

            v.pkg_no,

            v.lgs_company_nm,

            GREATEST(
                v.d + COALESCE(
                    p.group_promise,
                    c.carrier_promise,
                    g.global_promise
                ),
                0.001
            ) AS pred_hours,

            CASE

                WHEN p.group_promise IS NOT NULL
                    THEN 'province'

                WHEN c.carrier_promise IS NOT NULL
                    THEN 'carrier'

                ELSE 'global'

            END AS fallback_level

        FROM val v

        LEFT JOIN province_stats p

            ON v.lgs_company_nm = p.lgs_company_nm

            AND v.shpp_chnl = p.shpp_chnl

            AND v.shpp_prvn_nm = p.shpp_prvn_nm

        LEFT JOIN carrier_stats c

            ON v.lgs_company_nm = c.lgs_company_nm

        CROSS JOIN global_stats g
    """)


    # 7. 数据核验

    n, unique_n, invalid_n = con.execute("""
        SELECT

            COUNT(*),

            COUNT(DISTINCT pkg_no),

            COUNT(*) FILTER (
                WHERE pred_hours IS NULL

                OR NOT ISFINITE(pred_hours)

                OR pred_hours <= 0
            )

        FROM prediction
    """).fetchone()

    expected_n = con.execute("""
        SELECT COUNT(*) FROM val
    """).fetchone()[0]

    assert n == expected_n
    assert n == unique_n
    assert invalid_n == 0

    print(f"Prediction rows: {n:,}")

    print(f"Invalid predictions: {invalid_n}")


    # 8. 回退情况

    print("\n===== Fallback Summary =====")

    print(con.execute("""
        SELECT

            fallback_level,

            COUNT(*) AS n,

            COUNT(*) * 100.0 /
                SUM(COUNT(*)) OVER () AS pct,

            AVG(pred_hours) AS mean_prediction

        FROM prediction

        GROUP BY fallback_level

        ORDER BY n DESC
    """).df().round(4).to_string(index=False))


    # 9. 预测分布

    print("\n===== Prediction Profile =====")

    print(con.execute("""
        SELECT

            AVG(pred_hours) AS mean,

            STDDEV_POP(pred_hours) AS std,

            MIN(pred_hours) AS min,

            QUANTILE_CONT(
                pred_hours, 0.25
            ) AS p25,

            QUANTILE_CONT(
                pred_hours, 0.50
            ) AS p50,

            QUANTILE_CONT(
                pred_hours, 0.75
            ) AS p75,

            MAX(pred_hours) AS max

        FROM prediction
    """).df().round(4).to_string(index=False))


    # 10. 保存预测文件

    output_path = (
        save_folder /
        "B08_province_remaining.csv"
    )

    con.execute(f"""
        COPY (

            SELECT
                pkg_no,
                pred_hours

            FROM prediction

        )

        TO '{output_path.as_posix()}'

        (FORMAT CSV, HEADER)
    """)

    print(f"\nSaved: {output_path}")


print(
    f"\nTotal elapsed: "
    f"{time.time() - start:.2f} seconds"
)

con.close()