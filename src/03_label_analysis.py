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

REPORTS.mkdir(exist_ok=True)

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
    SELECT
        lgs_company_nm,
        CAST(y_total_hours AS DOUBLE) AS y
    FROM read_parquet(
        '{(DATA / "train_202608_0920.parquet").as_posix()}'
    )
""")


# 1. Label 描述性统计

print("\n===== Label Distribution =====")

summary = con.execute("""
    SELECT
        COUNT(*) AS n,
        MIN(y) AS min,
        AVG(y) AS mean,
        STDDEV_SAMP(y) AS std,
        QUANTILE_CONT(y, 0.01) AS p01,
        QUANTILE_CONT(y, 0.10) AS p10,
        QUANTILE_CONT(y, 0.25) AS p25,
        QUANTILE_CONT(y, 0.50) AS p50,
        QUANTILE_CONT(y, 0.75) AS p75,
        QUANTILE_CONT(y, 0.90) AS p90,
        QUANTILE_CONT(y, 0.95) AS p95,
        QUANTILE_CONT(y, 0.97) AS p97,
        QUANTILE_CONT(y, 0.99) AS p99,
        QUANTILE_CONT(y, 0.999) AS p999,
        MAX(y) AS max,
        SKEWNESS(y) AS skewness
    FROM train
""").df()

print(summary.T.to_string(header=False))

summary.to_csv(
    OUTPUT / "03_label_summary.csv",
    index=False
)


# 2. 不同时效区间的样本分布

print("\n===== Delivery Duration Buckets =====")

buckets = con.execute("""
    WITH t AS (
        SELECT
            CASE
                WHEN y <= 72 THEN '01. <=3 days'
                WHEN y <= 120 THEN '02. 3-5 days'
                WHEN y <= 168 THEN '03. 5-7 days'
                WHEN y <= 240 THEN '04. 7-10 days'
                WHEN y <= 336 THEN '05. 10-14 days'
                WHEN y <= 504 THEN '06. 14-21 days'
                WHEN y <= 720 THEN '07. 21-30 days'
                WHEN y <= 1080 THEN '08. 30-45 days'
                ELSE '09. >45 days'
            END AS bucket,
            y
        FROM train
    )
    SELECT
        bucket,
        COUNT(*) AS n,
        COUNT(*) * 100.0 / SUM(COUNT(*)) OVER () AS pct,
        AVG(y) AS mean_hours
    FROM t
    GROUP BY bucket
    ORDER BY bucket
""").df()

print(buckets.to_string(index=False))

buckets.to_csv(
    OUTPUT / "03_label_buckets.csv",
    index=False
)


# 3. 长尾样本占比

print("\n===== Tail Risk =====")

tail = con.execute("""
    SELECT
        AVG((y > 168)::INT) * 100 AS over_7d_pct,
        AVG((y > 240)::INT) * 100 AS over_10d_pct,
        AVG((y > 336)::INT) * 100 AS over_14d_pct,
        AVG((y > 504)::INT) * 100 AS over_21d_pct,
        AVG((y > 720)::INT) * 100 AS over_30d_pct,
        AVG((y > 1080)::INT) * 100 AS over_45d_pct
    FROM train
""").df()

print(tail.T.to_string(header=False))

tail.to_csv(
    OUTPUT / "03_tail_risk.csv",
    index=False
)


# 4. 固定承诺时效实验
# 注意：这是训练集上的描述性实验，不是正式验证成绩

print("\n===== Constant Promise Experiment =====")

mean_y = summary.loc[0, "mean"]
p50 = summary.loc[0, "p50"]
p90 = summary.loc[0, "p90"]
p95 = summary.loc[0, "p95"]
p97 = summary.loc[0, "p97"]

candidates = {
    "Global Mean": mean_y,
    "Global P50": p50,
    "Global P90": p90,
    "Global P95": p95,
    "Global P97": p97,
    "P90 & P97-24": max(p90, p97 - 24)
}

records = []

for name, T in candidates.items():

    group = con.execute(f"""
        SELECT
            lgs_company_nm,
            COUNT(*) AS n,
            AVG((y <= {T})::INT) AS r,
            AVG((y - {T} > 24)::INT) AS s
        FROM train
        GROUP BY lgs_company_nm
    """).df()

    me = abs(T - mean_y)

    pen_on = (
        500 * np.maximum(0, 0.90 - group["r"])
    ).sum()

    pen_sev = (
        500 * np.maximum(0, group["s"] - 0.03)
    ).sum()

    records.append({
        "method": name,
        "T_hours": T,
        "ME": me,
        "pen_ontime": pen_on,
        "pen_severe": pen_sev,
        "B": me + pen_on,
        "A": me + pen_on + pen_sev
    })

results = pd.DataFrame(records)

print(
    results.sort_values("A")
    .round(4)
    .to_string(index=False)
)

results.to_csv(
    OUTPUT / "03_constant_promise.csv",
    index=False
)


# 5. 绘制时效区间分布

plt.figure(figsize=(11, 5))

plt.bar(
    buckets["bucket"],
    buckets["pct"]
)

plt.xticks(rotation=35, ha="right")
plt.ylabel("Percentage (%)")
plt.title("Delivery Duration Distribution")
plt.tight_layout()

plt.savefig(
    REPORTS / "03_delivery_buckets.png",
    dpi=200
)

plt.close()


# 6. 绘制 Label 直方图

hist = con.execute("""
    SELECT
        FLOOR(y / 12) * 12 AS bin_start,
        COUNT(*) AS n
    FROM train
    GROUP BY bin_start
    ORDER BY bin_start
""").df()

# 展示主体分布：30天以内
main_hist = hist[hist["bin_start"] < 720]

plt.figure(figsize=(11, 5))

plt.bar(
    main_hist["bin_start"],
    main_hist["n"],
    width=11
)

plt.axvline(mean_y, linestyle="--", label="Mean")
plt.axvline(p50, linestyle="--", label="P50")
plt.axvline(p90, linestyle="--", label="P90")
plt.axvline(p97, linestyle="--", label="P97")

plt.xlabel("Delivery Time (Hours)")
plt.ylabel("Number of Packages")
plt.title("Delivery Time Distribution: First 30 Days")
plt.legend()
plt.tight_layout()

plt.savefig(
    REPORTS / "03_label_histogram.png",
    dpi=200
)

plt.close()


# 7. 绘制完整长尾分布（对数纵轴）

plt.figure(figsize=(11, 5))

plt.bar(
    hist["bin_start"],
    hist["n"],
    width=11
)

plt.yscale("log")
plt.xlabel("Delivery Time (Hours)")
plt.ylabel("Package Count (Log Scale)")
plt.title("Full Delivery Time Distribution")
plt.tight_layout()

plt.savefig(
    REPORTS / "03_label_long_tail.png",
    dpi=200
)

plt.close()

print(f"\nTotal elapsed: {time.time() - start:.2f} seconds")

con.close()