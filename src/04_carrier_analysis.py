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
        CAST(y_total_hours AS DOUBLE) AS y
    FROM read_parquet(
        '{(DATA / "train_202608_0920.parquet").as_posix()}'
    )
""")

con.execute(f"""
    CREATE VIEW test AS
    SELECT lgs_company_nm
    FROM read_parquet(
        '{(DATA / "test_202609.parquet").as_posix()}'
    )
""")


# 1. 服务商时效分布

print("\n===== Carrier Label Distribution =====")

carrier = con.execute("""
    SELECT
        lgs_company_nm,
        COUNT(*) AS n,
        COUNT(*) * 100.0 /
            SUM(COUNT(*)) OVER () AS share_pct,

        AVG(y) AS mean,
        STDDEV_SAMP(y) AS std,

        QUANTILE_CONT(y, 0.50) AS p50,
        QUANTILE_CONT(y, 0.90) AS p90,
        QUANTILE_CONT(y, 0.95) AS p95,
        QUANTILE_CONT(y, 0.97) AS p97,
        QUANTILE_CONT(y, 0.99) AS p99,

        MAX(y) AS max,
        SKEWNESS(y) AS skewness

    FROM train
    GROUP BY lgs_company_nm
    ORDER BY n DESC
""").df()

print(carrier.round(4).to_string(index=False))

carrier.to_csv(
    OUTPUT / "04_carrier_distribution.csv",
    index=False
)


# 2. 服务商长尾风险

print("\n===== Carrier Tail Risk =====")

tail = con.execute("""
    SELECT
        lgs_company_nm,
        COUNT(*) AS n,
        AVG((y > 240)::INT) * 100 AS over_10d,
        AVG((y > 336)::INT) * 100 AS over_14d,
        AVG((y > 504)::INT) * 100 AS over_21d,
        AVG((y > 720)::INT) * 100 AS over_30d,
        AVG((y > 1080)::INT) * 100 AS over_45d

    FROM train
    GROUP BY lgs_company_nm
    ORDER BY n DESC
""").df()

print(tail.round(4).to_string(index=False))

tail.to_csv(
    OUTPUT / "04_carrier_tail_risk.csv",
    index=False
)


# 3. 服务商构成漂移

print("\n===== Carrier Share Shift =====")

shift = con.execute("""
    WITH tr AS (
        SELECT
            lgs_company_nm,
            COUNT(*) AS train_n,
            COUNT(*) * 100.0 /
                SUM(COUNT(*)) OVER () AS train_pct
        FROM train
        GROUP BY lgs_company_nm
    ),
    te AS (
        SELECT
            lgs_company_nm,
            COUNT(*) AS test_n,
            COUNT(*) * 100.0 /
                SUM(COUNT(*)) OVER () AS test_pct
        FROM test
        GROUP BY lgs_company_nm
    )
    SELECT
        tr.*,
        te.test_n,
        te.test_pct,
        te.test_pct - tr.train_pct AS share_diff_pp
    FROM tr
    JOIN te USING (lgs_company_nm)
    ORDER BY train_n DESC
""").df()

print(shift.round(4).to_string(index=False))

shift.to_csv(
    OUTPUT / "04_carrier_share_shift.csv",
    index=False
)


# 4. Global P97 罚分来源

print("\n===== Global P97 Penalty Diagnosis =====")

global_p97 = con.execute("""
    SELECT QUANTILE_CONT(y, 0.97)
    FROM train
""").fetchone()[0]

diagnosis = con.execute(f"""
    SELECT
        lgs_company_nm,
        COUNT(*) AS n,
        AVG((y <= {global_p97})::INT) AS r,
        AVG((y - {global_p97} > 24)::INT) AS s

    FROM train
    GROUP BY lgs_company_nm
""").df()

diagnosis["pen_ontime"] = (
    500 * np.maximum(0, 0.90 - diagnosis["r"])
)

diagnosis["pen_severe"] = (
    500 * np.maximum(0, diagnosis["s"] - 0.03)
)

diagnosis["total_penalty"] = (
    diagnosis["pen_ontime"] +
    diagnosis["pen_severe"]
)

diagnosis["ontime_pct"] = diagnosis["r"] * 100
diagnosis["severe_pct"] = diagnosis["s"] * 100

diagnosis = diagnosis.sort_values(
    "total_penalty",
    ascending=False
)

print(diagnosis[[
    "lgs_company_nm",
    "n",
    "ontime_pct",
    "severe_pct",
    "pen_ontime",
    "pen_severe",
    "total_penalty"
]].round(4).to_string(index=False))

diagnosis.to_csv(
    OUTPUT / "04_global_p97_diagnosis.csv",
    index=False
)


# 5. 服务商级固定承诺实验
# 注意：仅为训练集描述性实验

print("\n===== Carrier Promise Experiment =====")

carrier["joint"] = np.maximum(
    carrier["p90"],
    carrier["p97"] - 24
)

methods = {
    "Carrier Mean": "mean",
    "Carrier P50": "p50",
    "Carrier P90": "p90",
    "Carrier P95": "p95",
    "Carrier P97": "p97",
    "Carrier Joint": "joint"
}

results = []
details = []

for method, col in methods.items():

    promises = carrier[
        ["lgs_company_nm", col]
    ].rename(columns={col: "T"})

    con.register("promises", promises)

    group = con.execute("""
        SELECT
            t.lgs_company_nm,
            COUNT(*) AS n,
            AVG(t.y) AS mean_y,
            AVG(p.T) AS mean_T,
            AVG((t.y <= p.T)::INT) AS r,
            AVG((t.y - p.T > 24)::INT) AS s

        FROM train t
        JOIN promises p USING (lgs_company_nm)
        GROUP BY t.lgs_company_nm
    """).df()

    mean_y = np.average(
        group["mean_y"],
        weights=group["n"]
    )

    mean_T = np.average(
        group["mean_T"],
        weights=group["n"]
    )

    me = abs(mean_T - mean_y)

    group["pen_ontime"] = (
        500 * np.maximum(0, 0.90 - group["r"])
    )

    group["pen_severe"] = (
        500 * np.maximum(0, group["s"] - 0.03)
    )

    pen_on = group["pen_ontime"].sum()
    pen_sev = group["pen_severe"].sum()

    results.append({
        "method": method,
        "mean_T": mean_T,
        "ME": me,
        "pen_ontime": pen_on,
        "pen_severe": pen_sev,
        "B": me + pen_on,
        "A": me + pen_on + pen_sev
    })

    group["method"] = method
    details.append(group)

    con.unregister("promises")


results = pd.DataFrame(results).sort_values("A")

print(results.round(4).to_string(index=False))

results.to_csv(
    OUTPUT / "04_carrier_promise_results.csv",
    index=False
)

pd.concat(details, ignore_index=True).to_csv(
    OUTPUT / "04_carrier_promise_details.csv",
    index=False
)


# 6. 服务商分位数图

plot_data = carrier.set_index(
    "lgs_company_nm"
)[["mean", "p50", "p90", "p97"]]

plot_data.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.ylabel("Hours")
plt.title("Delivery Duration by Carrier")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    REPORTS / "04_carrier_quantiles.png",
    dpi=200
)

plt.close()


# 7. 服务商构成变化图

shift.set_index("lgs_company_nm")[
    ["train_pct", "test_pct"]
].plot(
    kind="bar",
    figsize=(11, 5)
)

plt.ylabel("Share (%)")
plt.title("Carrier Share: Train vs Test")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    REPORTS / "04_carrier_share_shift.png",
    dpi=200
)

plt.close()


print(f"\nTotal elapsed: {time.time() - start:.2f} seconds")

con.close()