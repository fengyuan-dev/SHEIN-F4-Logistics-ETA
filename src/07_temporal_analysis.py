from pathlib import Path
import duckdb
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
        pkg_no,
        lgs_company_nm,
        shpp_chnl,
        CAST(pay_time AS TIMESTAMP) AS pay,
        CAST(issue_time AS TIMESTAMP) AS issue,
        CAST(sign_time AS TIMESTAMP) AS sign,
        CAST(y_total_hours AS DOUBLE) AS y,
        EPOCH(
            CAST(sign_time AS TIMESTAMP) -
            CAST(issue_time AS TIMESTAMP)
        ) / 3600.0 AS z
    FROM read_parquet(
        '{(DATA / "train_202608_0920.parquet").as_posix()}'
    )
""")


# 1. 每日物流时效趋势

print("\n===== Daily Delivery Trend =====")

daily = con.execute("""
    SELECT
        CAST(pay AS DATE) AS pay_date,
        COUNT(*) AS n,
        AVG(y) AS mean,
        AVG(z) AS remaining_mean,
        QUANTILE_CONT(y, 0.50) AS p50,
        QUANTILE_CONT(y, 0.90) AS p90,
        QUANTILE_CONT(y, 0.97) AS p97,
        QUANTILE_CONT(y, 0.99) AS p99,
        MAX(y) AS max_hours,
        AVG((y > 720)::INT) * 100 AS over_30d_pct,
        AVG((y > 1080)::INT) * 100 AS over_45d_pct
    FROM train
    GROUP BY pay_date
    ORDER BY pay_date
""").df()

print(daily.round(4).to_string(index=False))

daily.to_csv(
    OUTPUT / "07_daily_trend.csv",
    index=False
)


# 2. 每周服务商时效趋势

print("\n===== Weekly Carrier Trend =====")

weekly = con.execute("""
    SELECT
        DATE_TRUNC('week', pay) AS week,
        lgs_company_nm,
        COUNT(*) AS n,
        AVG(y) AS mean,
        QUANTILE_CONT(y, 0.90) AS p90,
        QUANTILE_CONT(y, 0.97) AS p97,
        AVG((y > 336)::INT) * 100 AS over_14d_pct
    FROM train
    GROUP BY week, lgs_company_nm
    ORDER BY lgs_company_nm, week
""").df()

print(weekly.round(4).to_string(index=False))

weekly.to_csv(
    OUTPUT / "07_weekly_carrier_trend.csv",
    index=False
)


# 3. 人为模拟右截断偏差
# 使用观察窗口相对充分的8月初数据
# 人为删除超过指定观察窗口才签收的包裹

print("\n===== Right Truncation Simulation =====")

records = []

for days in [90, 60, 45, 30, 21, 14, 10, 7]:

    result = con.execute(f"""
        SELECT
            COUNT(*) AS n,
            AVG(y) AS mean,
            QUANTILE_CONT(y, 0.90) AS p90,
            QUANTILE_CONT(y, 0.97) AS p97,
            QUANTILE_CONT(y, 0.99) AS p99
        FROM train
        WHERE pay < TIMESTAMP '2026-08-08'
          AND y <= {days * 24}
    """).fetchone()

    records.append({
        "observation_days": days,
        "n": result[0],
        "mean": result[1],
        "p90": result[2],
        "p97": result[3],
        "p99": result[4]
    })

truncation = pd.DataFrame(records)

base_n = truncation.loc[0, "n"]
base_mean = truncation.loc[0, "mean"]

truncation["retention_pct"] = (
    truncation["n"] / base_n * 100
)

truncation["mean_bias"] = (
    truncation["mean"] - base_mean
)

print(truncation.round(4).to_string(index=False))

truncation.to_csv(
    OUTPUT / "07_truncation_simulation.csv",
    index=False
)


# 4. 不同时间切分点的标签可用性

print("\n===== Label Availability by Cutoff =====")

records = []

for cutoff in [
    "2026-08-25",
    "2026-09-01",
    "2026-09-05",
    "2026-09-08",
    "2026-09-12",
    "2026-09-15"
]:

    result = con.execute(f"""
        SELECT
            COUNT(*) FILTER (
                WHERE pay < TIMESTAMP '{cutoff}'
            ) AS historical_n,

            COUNT(*) FILTER (
                WHERE pay < TIMESTAMP '{cutoff}'
                  AND sign < TIMESTAMP '{cutoff}'
            ) AS available_n,

            AVG(y) FILTER (
                WHERE pay < TIMESTAMP '{cutoff}'
            ) AS historical_mean,

            AVG(y) FILTER (
                WHERE pay < TIMESTAMP '{cutoff}'
                  AND sign < TIMESTAMP '{cutoff}'
            ) AS available_mean

        FROM train
    """).fetchone()

    records.append({
        "cutoff": cutoff,
        "historical_n": result[0],
        "available_n": result[1],
        "available_pct": result[1] / result[0] * 100,
        "historical_mean": result[2],
        "available_mean": result[3],
        "mean_bias": result[3] - result[2]
    })

availability = pd.DataFrame(records)

print(availability.round(4).to_string(index=False))

availability.to_csv(
    OUTPUT / "07_label_availability.csv",
    index=False
)


# 5. 候选验证集划分方案
# 按支付日期划分验证侧
# 训练侧只保留切分时刻之前签收的包裹

print("\n===== Validation Split Candidates =====")

windows = [
    ("2026-09-01", "2026-09-10"),
    ("2026-09-05", "2026-09-14"),
    ("2026-09-08", "2026-09-17"),
    ("2026-09-12", "2026-09-21")
]

records = []

for begin, end in windows:

    result = con.execute(f"""
        SELECT
            COUNT(*) FILTER (
                WHERE pay < TIMESTAMP '{begin}'
                  AND sign < TIMESTAMP '{begin}'
            ) AS train_n,

            COUNT(*) FILTER (
                WHERE pay >= TIMESTAMP '{begin}'
                  AND pay < TIMESTAMP '{end}'
            ) AS val_n,

            AVG(y) FILTER (
                WHERE pay >= TIMESTAMP '{begin}'
                  AND pay < TIMESTAMP '{end}'
            ) AS val_mean,

            COUNT(DISTINCT lgs_company_nm) FILTER (
                WHERE pay >= TIMESTAMP '{begin}'
                  AND pay < TIMESTAMP '{end}'
            ) AS val_carriers

        FROM train
    """).fetchone()

    records.append({
        "val_start": begin,
        "val_end_exclusive": end,
        "train_n": result[0],
        "val_n": result[1],
        "val_mean": result[2],
        "val_carriers": result[3]
    })

splits = pd.DataFrame(records)

print(splits.round(4).to_string(index=False))

splits.to_csv(
    OUTPUT / "07_split_candidates.csv",
    index=False
)


# 6. 每日时效趋势图

plt.figure(figsize=(12, 6))

for col in ["mean", "p50", "p90", "p97", "p99"]:
    plt.plot(daily["pay_date"], daily[col], label=col)

plt.xlabel("Payment Date")
plt.ylabel("Hours")
plt.title("Daily Delivery Duration Trend")
plt.legend()
plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig(
    REPORTS / "07_daily_trend.png",
    dpi=200
)

plt.close()


# 7. 服务商每周P97趋势

plt.figure(figsize=(12, 6))

for carrier, group in weekly.groupby("lgs_company_nm"):
    plt.plot(
        group["week"],
        group["p97"],
        marker="o",
        label=carrier
    )

plt.xlabel("Week")
plt.ylabel("P97 Hours")
plt.title("Weekly Carrier P97 Trend")
plt.legend(ncol=2)
plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig(
    REPORTS / "07_carrier_p97_trend.png",
    dpi=200
)

plt.close()


# 8. 右截断偏差图

plt.figure(figsize=(10, 6))

for col in ["mean", "p90", "p97", "p99"]:
    plt.plot(
        truncation["observation_days"],
        truncation[col],
        marker="o",
        label=col
    )

plt.xlabel("Observation Window (Days)")
plt.ylabel("Hours")
plt.title("Right Truncation Simulation")
plt.legend()
plt.tight_layout()

plt.savefig(
    REPORTS / "07_truncation_bias.png",
    dpi=200
)

plt.close()

print(f"\nTotal elapsed: {time.time() - start:.2f} seconds")

con.close()