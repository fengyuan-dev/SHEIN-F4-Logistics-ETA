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
    SELECT *,
        CAST(y_total_hours AS DOUBLE) AS y
    FROM read_parquet(
        '{(DATA / "train_202608_0920.parquet").as_posix()}'
    )
""")

con.execute(f"""
    CREATE VIEW test AS
    SELECT *
    FROM read_parquet(
        '{(DATA / "test_202609.parquet").as_posix()}'
    )
""")


# 1. 特征的组间方差解释率

print("\n===== Feature Variance Explanation =====")

features = [
    "lgs_company_nm",
    "shpp_chnl",
    "stk_cate_tp_nm",
    "shpp_prvn_nm",
    "shpp_city_nm",
    "mode_category",
    "business_tp",
    "operation_type",
    "route_cat",
    "start_airport_cd",
    "end_airport_cd",
    "combine_flag",
    "combine_type",
    "sale_area",
    "send_country_nm"
]

global_mean, total_ss = con.execute("""
    SELECT AVG(y), VAR_POP(y) * COUNT(*)
    FROM train
""").fetchone()

carrier_ss = con.execute("""
    SELECT SUM(VAR_POP(y) * n)
    FROM (
        SELECT
            lgs_company_nm,
            COUNT(*) AS n,
            LIST(y) AS values_y
        FROM train
        GROUP BY lgs_company_nm
    )
    CROSS JOIN UNNEST(values_y) AS t(y)
    GROUP BY lgs_company_nm, n
""").fetchall() if False else None

# 服务商组内平方和
carrier_within_ss = con.execute("""
    SELECT SUM(ss)
    FROM (
        SELECT
            VAR_POP(y) * COUNT(*) AS ss
        FROM train
        GROUP BY lgs_company_nm
    )
""").fetchone()[0]

records = []

for col in features:

    group = con.execute(f"""
        SELECT
            COALESCE("{col}", '__MISSING__') AS category,
            COUNT(*) AS n,
            AVG(y) AS mean,
            STDDEV_SAMP(y) AS std,
            QUANTILE_CONT(y, 0.90) AS p90,
            QUANTILE_CONT(y, 0.97) AS p97
        FROM train
        GROUP BY category
        ORDER BY n DESC
    """).df()

    between_ss = (
        group["n"] *
        (group["mean"] - global_mean) ** 2
    ).sum()

    eta2 = between_ss / total_ss

    # 加入该特征后剩余的组内变异
    joint_within_ss = con.execute(f"""
        SELECT SUM(ss)
        FROM (
            SELECT
                VAR_POP(y) * COUNT(*) AS ss
            FROM train
            GROUP BY
                lgs_company_nm,
                COALESCE("{col}", '__MISSING__')
        )
    """).fetchone()[0]

    incremental_eta2 = (
        carrier_within_ss - joint_within_ss
    ) / total_ss

    records.append({
        "feature": col,
        "categories": len(group),
        "eta2": eta2,
        "incremental_eta2_given_carrier": incremental_eta2,
        "small_group_rows_pct":
            group.loc[group["n"] < 100, "n"].sum()
            / group["n"].sum() * 100
    })

    group.to_csv(
        OUTPUT / f"05_group_{col}.csv",
        index=False
    )

importance = pd.DataFrame(records)

importance = importance.sort_values(
    "incremental_eta2_given_carrier",
    ascending=False
)

print(importance.round(6).to_string(index=False))

importance.to_csv(
    OUTPUT / "05_feature_eta2.csv",
    index=False
)


# 2. LSP_0004 内部物流渠道分析

print("\n===== LSP_0004 Channel Analysis =====")

risk_channel = con.execute("""
    SELECT
        shpp_chnl,
        COUNT(*) AS n,
        COUNT(*) * 100.0 /
            SUM(COUNT(*)) OVER () AS share_pct,
        AVG(y) AS mean,
        STDDEV_SAMP(y) AS std,
        QUANTILE_CONT(y, 0.90) AS p90,
        QUANTILE_CONT(y, 0.97) AS p97,
        AVG((y > 336)::INT) * 100 AS over_14d_pct,
        AVG((y > 504)::INT) * 100 AS over_21d_pct
    FROM train
    WHERE lgs_company_nm = 'LSP_0004'
    GROUP BY shpp_chnl
    ORDER BY n DESC
""").df()

print(
    risk_channel.head(20)
    .round(4)
    .to_string(index=False)
)

risk_channel.to_csv(
    OUTPUT / "05_lsp0004_channel.csv",
    index=False
)


# 3. 服务商内部渠道数量与样本覆盖率

print("\n===== Carrier-Channel Structure =====")

structure = con.execute("""
    WITH t AS (
        SELECT
            lgs_company_nm,
            shpp_chnl,
            COUNT(*) AS n
        FROM train
        GROUP BY lgs_company_nm, shpp_chnl
    )
    SELECT
        lgs_company_nm,
        COUNT(*) AS channel_count,
        SUM(n) AS total_n,
        MAX(n) * 100.0 / SUM(n)
            AS largest_channel_pct,
        SUM(
            CASE WHEN n < 100 THEN n ELSE 0 END
        ) * 100.0 / SUM(n) AS small_channel_pct
    FROM t
    GROUP BY lgs_company_nm
    ORDER BY total_n DESC
""").df()

print(structure.round(4).to_string(index=False))

structure.to_csv(
    OUTPUT / "05_carrier_channel_structure.csv",
    index=False
)


# 4. 分组粒度实验
# 小样本组回退到服务商级统计
# 仅用于训练集内描述性比较

print("\n===== Group Granularity Experiment =====")

carrier = con.execute("""
    SELECT
        lgs_company_nm,
        QUANTILE_CONT(y, 0.90) AS p90,
        QUANTILE_CONT(y, 0.97) AS p97
    FROM train
    GROUP BY lgs_company_nm
""").df()

carrier["T"] = np.maximum(
    carrier["p90"],
    carrier["p97"] - 24
)

con.register(
    "carrier_promises",
    carrier[["lgs_company_nm", "T"]]
)

groupings = {
    "Carrier": ["lgs_company_nm"],
    "Carrier + Channel": [
        "lgs_company_nm", "shpp_chnl"
    ],
    "Carrier + Warehouse": [
        "lgs_company_nm", "stk_cate_tp_nm"
    ],
    "Carrier + Province": [
        "lgs_company_nm", "shpp_prvn_nm"
    ],
    "Carrier + City": [
        "lgs_company_nm", "shpp_city_nm"
    ],
    "Carrier + Mode": [
        "lgs_company_nm", "mode_category"
    ],
    "Carrier + Channel + Province": [
        "lgs_company_nm", "shpp_chnl",
        "shpp_prvn_nm"
    ],
    "Carrier + Channel + Warehouse": [
        "lgs_company_nm", "shpp_chnl",
        "stk_cate_tp_nm"
    ]
}

MIN_GROUP_SIZE = 100

results = []

for method, cols in groupings.items():

    keys = ", ".join(cols)

    group = con.execute(f"""
        SELECT
            {keys},
            COUNT(*) AS n,
            QUANTILE_CONT(y, 0.90) AS p90,
            QUANTILE_CONT(y, 0.97) AS p97
        FROM train
        GROUP BY {keys}
    """).df()

    group["T"] = np.maximum(
        group["p90"],
        group["p97"] - 24
    )

    promises = group.loc[
        group["n"] >= MIN_GROUP_SIZE,
        cols + ["T"]
    ]

    con.register("promises", promises)

    detail = con.execute(f"""
        WITH predictions AS (
            SELECT
                t.lgs_company_nm,
                t.y,
                COALESCE(p.T, c.T) AS T
            FROM train t
            LEFT JOIN promises p USING ({keys})
            LEFT JOIN carrier_promises c
                USING (lgs_company_nm)
        )
        SELECT
            lgs_company_nm,
            COUNT(*) AS n,
            AVG(y) AS mean_y,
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
        "groups": len(group),
        "valid_groups": len(promises),
        "fallback_pct":
            group.loc[
                group["n"] < MIN_GROUP_SIZE, "n"
            ].sum() / group["n"].sum() * 100,
        "mean_T": mean_T,
        "ME": me,
        "pen_ontime": pen_on,
        "pen_severe": pen_sev,
        "A": me + pen_on + pen_sev
    })

    con.unregister("promises")

results = pd.DataFrame(results).sort_values("A")

print(results.round(4).to_string(index=False))

results.to_csv(
    OUTPUT / "05_group_granularity.csv",
    index=False
)


# 5. 测试集构成调整后的均值估计

print("\n===== Test Mean Estimate =====")

estimate = con.execute("""
    WITH tr AS (
        SELECT
            lgs_company_nm,
            AVG(y) AS historical_mean
        FROM train
        GROUP BY lgs_company_nm
    ),
    te AS (
        SELECT
            lgs_company_nm,
            COUNT(*) AS n
        FROM test
        GROUP BY lgs_company_nm
    )
    SELECT
        SUM(tr.historical_mean * te.n)
        / SUM(te.n) AS estimated_test_mean
    FROM tr
    JOIN te USING (lgs_company_nm)
""").fetchone()[0]

print(f"Train mean: {global_mean:.4f}")
print(f"Estimated test mean: {estimate:.4f}")
print(f"Difference: {estimate - global_mean:.4f}")


# 6. 特征方差解释率可视化

plot_data = importance.sort_values("eta2")

plt.figure(figsize=(10, 7))
plt.barh(
    plot_data["feature"],
    plot_data["eta2"] * 100
)
plt.xlabel("Explained Variance (%)")
plt.title("Feature Variance Explanation")
plt.tight_layout()

plt.savefig(
    REPORTS / "05_feature_eta2.png",
    dpi=200
)

plt.close()

print(f"\nTotal elapsed: {time.time() - start:.2f} seconds")

con.close()