from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"
REPORTS = ROOT / "reports"

start = time.time()

con = duckdb.connect()

con.execute("SET memory_limit = '6GB'")
con.execute("SET threads = 8")

con.execute(f"""
    SET temp_directory = '{(DATA / 'temp').as_posix()}'
""")

con.execute(f"""
    CREATE VIEW train AS
    SELECT
        lgs_company_nm,
        shpp_chnl,
        stk_cate_tp_nm,
        shpp_prvn_nm,
        CAST(weight AS DOUBLE) AS weight,
        CAST(pkg_goods_cnt AS DOUBLE) AS goods,
        CAST(y_total_hours AS DOUBLE) AS y,

        EPOCH(
            CAST(issue_time AS TIMESTAMP) -
            CAST(pay_time AS TIMESTAMP)
        ) / 3600.0 AS d,

        EPOCH(
            CAST(sign_time AS TIMESTAMP) -
            CAST(issue_time AS TIMESTAMP)
        ) / 3600.0 AS z

    FROM read_parquet(
        '{(DATA / "train_202608_0920.parquet").as_posix()}'
    )
""")


# 1. 时效拆分与合法性检查

print("\n===== Duration Decomposition =====")

summary = con.execute("""
    SELECT
        COUNT(*) AS n,
        AVG(y) AS mean_total,
        AVG(d) AS mean_known,
        AVG(z) AS mean_remaining,
        AVG(d) / AVG(y) * 100 AS known_share_pct,
        STDDEV_SAMP(y) AS std_total,
        STDDEV_SAMP(z) AS std_remaining,
        COUNT(*) FILTER (WHERE z < 0) AS negative_remaining,
        COUNT(*) FILTER (WHERE z = 0) AS zero_remaining,
        MIN(z) AS min_remaining,
        MAX(z) AS max_remaining,
        MAX(ABS(y - d - z)) AS max_difference
    FROM train
""").df()

print(summary.T.to_string(header=False))

summary.to_csv(
    OUTPUT / "06_duration_decomposition.csv",
    index=False
)


# 2. 数值特征相关性分析

print("\n===== Numerical Correlations =====")

correlations = con.execute("""
    SELECT
        CORR(d, y) AS known_total,
        CORR(d, z) AS known_remaining,
        CORR(weight, y) AS weight_total,
        CORR(LN(1 + weight), y) AS log_weight_total,
        CORR(LN(1 + weight), z) AS log_weight_remaining,
        CORR(goods, y) AS goods_total,
        CORR(goods, z) AS goods_remaining
    FROM train
""").df()

print(correlations.T.to_string(header=False))

correlations.to_csv(
    OUTPUT / "06_correlations.csv",
    index=False
)


# 3. 不同已知耗时区间的时效分析

print("\n===== Pay-to-Issue Buckets =====")

duration = con.execute("""
    WITH t AS (
        SELECT *,
            CASE
                WHEN d <= 1 THEN '01. <=1h'
                WHEN d <= 6 THEN '02. 1-6h'
                WHEN d <= 12 THEN '03. 6-12h'
                WHEN d <= 24 THEN '04. 12-24h'
                WHEN d <= 48 THEN '05. 24-48h'
                WHEN d <= 72 THEN '06. 48-72h'
                ELSE '07. >72h'
            END AS bucket
        FROM train
    )
    SELECT
        bucket,
        COUNT(*) AS n,
        AVG(d) AS mean_known,
        AVG(y) AS mean_total,
        AVG(z) AS mean_remaining,
        QUANTILE_CONT(z, 0.90) AS remaining_p90,
        QUANTILE_CONT(z, 0.97) AS remaining_p97
    FROM t
    GROUP BY bucket
    ORDER BY bucket
""").df()

print(duration.round(4).to_string(index=False))

duration.to_csv(
    OUTPUT / "06_duration_buckets.csv",
    index=False
)


# 4. 服务商剩余时效分析

print("\n===== Carrier Remaining Duration =====")

carrier = con.execute("""
    SELECT
        lgs_company_nm,
        COUNT(*) AS n,
        AVG(d) AS mean_known,
        AVG(y) AS mean_total,
        AVG(z) AS mean_remaining,
        STDDEV_SAMP(z) AS remaining_std,
        QUANTILE_CONT(z, 0.50) AS p50,
        QUANTILE_CONT(z, 0.90) AS p90,
        QUANTILE_CONT(z, 0.97) AS p97,
        CORR(d, z) AS corr_known_remaining
    FROM train
    GROUP BY lgs_company_nm
    ORDER BY n DESC
""").df()

print(carrier.round(4).to_string(index=False))

carrier.to_csv(
    OUTPUT / "06_carrier_remaining.csv",
    index=False
)


# 5. 重量区间分析

print("\n===== Weight Buckets =====")

weight = con.execute("""
    WITH t AS (
        SELECT *,
            CASE
                WHEN weight <= 100 THEN '01. <=100g'
                WHEN weight <= 500 THEN '02. 100-500g'
                WHEN weight <= 1000 THEN '03. 500-1000g'
                WHEN weight <= 3000 THEN '04. 1-3kg'
                WHEN weight <= 5000 THEN '05. 3-5kg'
                WHEN weight <= 10000 THEN '06. 5-10kg'
                WHEN weight <= 30000 THEN '07. 10-30kg'
                ELSE '08. >30kg'
            END AS bucket
        FROM train
    )
    SELECT
        bucket,
        COUNT(*) AS n,
        AVG(y) AS mean_total,
        AVG(z) AS mean_remaining,
        QUANTILE_CONT(z, 0.90) AS p90,
        QUANTILE_CONT(z, 0.97) AS p97
    FROM t
    GROUP BY bucket
    ORDER BY bucket
""").df()

print(weight.round(4).to_string(index=False))

weight.to_csv(
    OUTPUT / "06_weight_buckets.csv",
    index=False
)


# 6. 总时效 vs 剩余时效预测
# 训练集内描述性实验

print("\n===== Total vs Remaining Prediction =====")

groupings = {
    "Carrier": [
        "lgs_company_nm"
    ],
    "Carrier + Channel": [
        "lgs_company_nm",
        "shpp_chnl"
    ],
    "Carrier + Channel + Province": [
        "lgs_company_nm",
        "shpp_chnl",
        "shpp_prvn_nm"
    ]
}

global_mean = summary.loc[0, "mean_total"]

results = []

for target in ["y", "z"]:

    fallback = con.execute(f"""
        SELECT
            lgs_company_nm,
            GREATEST(
                QUANTILE_CONT({target}, 0.90),
                QUANTILE_CONT({target}, 0.97) - 24
            ) AS base_T
        FROM train
        GROUP BY lgs_company_nm
    """).df()

    con.register("fallback", fallback)

    for method, cols in groupings.items():

        keys = ", ".join(cols)

        group = con.execute(f"""
            SELECT
                {keys},
                COUNT(*) AS n,
                GREATEST(
                    QUANTILE_CONT({target}, 0.90),
                    QUANTILE_CONT({target}, 0.97) - 24
                ) AS T
            FROM train
            GROUP BY {keys}
            HAVING COUNT(*) >= 100
        """).df()

        con.register("promises", group)

        if target == "z":
            prediction = "t.d + COALESCE(p.T, f.base_T)"
        else:
            prediction = "COALESCE(p.T, f.base_T)"

        detail = con.execute(f"""
            WITH predictions AS (
                SELECT
                    t.lgs_company_nm,
                    t.y,
                    GREATEST(
                        0.001,
                        {prediction}
                    ) AS T
                FROM train t
                LEFT JOIN promises p USING ({keys})
                LEFT JOIN fallback f USING (lgs_company_nm)
            )
            SELECT
                lgs_company_nm,
                COUNT(*) AS n,
                AVG(T) AS mean_T,
                AVG((y <= T)::INT) AS r,
                AVG((y - T > 24)::INT) AS s
            FROM predictions
            GROUP BY lgs_company_nm
        """).df()

        mean_T = np.average(
            detail["mean_T"],
            weights=detail["n"]
        )

        me = abs(mean_T - global_mean)

        pen_on = (
            500 * np.maximum(0, 0.90 - detail["r"])
        ).sum()

        pen_sev = (
            500 * np.maximum(0, detail["s"] - 0.03)
        ).sum()

        results.append({
            "method": method,
            "target": "Total" if target == "y" else "Remaining",
            "mean_T": mean_T,
            "ME": me,
            "pen_ontime": pen_on,
            "pen_severe": pen_sev,
            "A": me + pen_on + pen_sev
        })

        con.unregister("promises")

    con.unregister("fallback")

results = pd.DataFrame(results).sort_values("A")

print(results.round(4).to_string(index=False))

results.to_csv(
    OUTPUT / "06_target_comparison.csv",
    index=False
)


# 7. LSP_0004 地理差异分析

print("\n===== LSP_0004 Province Analysis =====")

risk = con.execute("""
    SELECT
        shpp_prvn_nm,
        COUNT(*) AS n,
        AVG(y) AS mean,
        QUANTILE_CONT(y, 0.90) AS p90,
        QUANTILE_CONT(y, 0.97) AS p97,
        AVG((y > 336)::INT) * 100 AS over_14d
    FROM train
    WHERE lgs_company_nm = 'LSP_0004'
    GROUP BY shpp_prvn_nm
    HAVING COUNT(*) >= 100
    ORDER BY n DESC
""").df()

print(risk.head(20).round(4).to_string(index=False))

risk.to_csv(
    OUTPUT / "06_lsp0004_province.csv",
    index=False
)


# 8. 绘制时效拆分图

duration.set_index("bucket")[
    ["mean_known", "mean_remaining"]
].plot(
    kind="bar",
    stacked=True,
    figsize=(11, 6)
)

plt.ylabel("Hours")
plt.title("Known and Remaining Duration")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()

plt.savefig(
    REPORTS / "06_duration_decomposition.png",
    dpi=200
)

plt.close()

print(f"\nTotal elapsed: {time.time() - start:.2f} seconds")

con.close()