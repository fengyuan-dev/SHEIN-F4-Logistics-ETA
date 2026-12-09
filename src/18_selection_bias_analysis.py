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
con.execute("SET preserve_insertion_order = false")

con.execute(f"""
    SET temp_directory = '{(DATA / 'temp').as_posix()}'
""")

CUTOFF = "2026-09-01"

FOLDER = DATA / "fold1"


# 1. 构建历史候选样本
# 保留所有切分前流入的包裹，用于事后诊断
# 包括切分时尚未签收的包裹

con.execute(f"""
    CREATE VIEW historical AS

    WITH raw AS (
        SELECT
            pkg_no,
            lgs_company_nm,
            shpp_chnl,

            CAST(pay_time AS TIMESTAMP) AS pay,
            CAST(issue_time AS TIMESTAMP) AS issue,
            CAST(sign_time AS TIMESTAMP) AS sign,

            CAST(y_total_hours AS DOUBLE) AS y

        FROM read_parquet(
            '{(DATA / "train_202608_0920.parquet").as_posix()}'
        )
    )

    SELECT
        *,

        CAST(issue AS DATE) AS issue_date,

        EPOCH(sign - issue) / 3600.0 AS z,

        EPOCH(
            TIMESTAMP '{CUTOFF}' - issue
        ) / 3600.0 AS available_hours,

        sign < TIMESTAMP '{CUTOFF}'
            AS selected

    FROM raw

    WHERE issue < TIMESTAMP '{CUTOFF}'
""")


# 2. 每日训练样本选择偏差

print("\n===== Daily Selection Bias =====")

daily = con.execute("""
    SELECT
        issue_date,

        COUNT(*) AS full_n,

        COUNT(*) FILTER (
            WHERE selected
        ) AS selected_n,

        AVG(selected::INT) * 100
            AS retention_pct,

        AVG(z) AS full_mean,

        AVG(z) FILTER (
            WHERE selected
        ) AS selected_mean,

        QUANTILE_CONT(z, 0.97)
            AS full_p97,

        QUANTILE_CONT(z, 0.97)
            FILTER (WHERE selected)
            AS selected_p97

    FROM historical

    GROUP BY issue_date

    ORDER BY issue_date
""").df()

daily["mean_bias"] = (
    daily["selected_mean"]
    - daily["full_mean"]
)

daily["p97_bias"] = (
    daily["selected_p97"]
    - daily["full_p97"]
)

print(
    daily.round(4).to_string(index=False)
)

daily.to_csv(
    OUTPUT / "18_daily_selection_bias.csv",
    index=False
)


# 3. 根据距离切分日期的时间进行分组

print("\n===== Selection Bias by Observation Window =====")

window = con.execute("""
    WITH buckets AS (
        SELECT
            *,

            CASE
                WHEN available_hours <= 72
                    THEN '01. <=3d'

                WHEN available_hours <= 168
                    THEN '02. 3-7d'

                WHEN available_hours <= 240
                    THEN '03. 7-10d'

                WHEN available_hours <= 336
                    THEN '04. 10-14d'

                WHEN available_hours <= 504
                    THEN '05. 14-21d'

                ELSE '06. >21d'
            END AS bucket

        FROM historical
    )

    SELECT
        bucket,

        COUNT(*) AS full_n,

        COUNT(*) FILTER (
            WHERE selected
        ) AS selected_n,

        AVG(selected::INT) * 100
            AS retention_pct,

        AVG(z) AS full_mean,

        AVG(z) FILTER (
            WHERE selected
        ) AS selected_mean,

        QUANTILE_CONT(z, 0.97)
            AS full_p97,

        QUANTILE_CONT(z, 0.97)
            FILTER (WHERE selected)
            AS selected_p97

    FROM buckets

    GROUP BY bucket

    ORDER BY bucket
""").df()

window["mean_bias"] = (
    window["selected_mean"]
    - window["full_mean"]
)

window["p97_bias"] = (
    window["selected_p97"]
    - window["full_p97"]
)

print(
    window.round(4).to_string(index=False)
)

window.to_csv(
    OUTPUT / "18_window_selection_bias.csv",
    index=False
)


# 4. 不同服务商的选择偏差

print("\n===== Carrier Selection Bias =====")

carrier = con.execute("""
    SELECT
        lgs_company_nm,

        COUNT(*) AS full_n,

        COUNT(*) FILTER (
            WHERE selected
        ) AS selected_n,

        AVG(selected::INT) * 100
            AS retention_pct,

        AVG(z) AS full_mean,

        AVG(z) FILTER (
            WHERE selected
        ) AS selected_mean,

        QUANTILE_CONT(z, 0.97)
            AS full_p97,

        QUANTILE_CONT(z, 0.97)
            FILTER (WHERE selected)
            AS selected_p97

    FROM historical

    GROUP BY lgs_company_nm

    ORDER BY lgs_company_nm
""").df()

carrier["mean_bias"] = (
    carrier["selected_mean"]
    - carrier["full_mean"]
)

carrier["p97_bias"] = (
    carrier["selected_p97"]
    - carrier["full_p97"]
)

print(
    carrier.round(4).to_string(index=False)
)

carrier.to_csv(
    OUTPUT / "18_carrier_selection_bias.csv",
    index=False
)


# 5. 最近14天流入包裹的服务商选择偏差

print("\n===== Recent Carrier Selection Bias =====")

recent = con.execute("""
    SELECT
        lgs_company_nm,

        COUNT(*) AS full_n,

        COUNT(*) FILTER (
            WHERE selected
        ) AS selected_n,

        AVG(selected::INT) * 100
            AS retention_pct,

        AVG(z) AS full_mean,

        AVG(z) FILTER (
            WHERE selected
        ) AS selected_mean,

        QUANTILE_CONT(z, 0.97)
            AS full_p97,

        QUANTILE_CONT(z, 0.97)
            FILTER (WHERE selected)
            AS selected_p97

    FROM historical

    WHERE available_hours <= 336

    GROUP BY lgs_company_nm

    ORDER BY lgs_company_nm
""").df()

recent["mean_bias"] = (
    recent["selected_mean"]
    - recent["full_mean"]
)

recent["p97_bias"] = (
    recent["selected_p97"]
    - recent["full_p97"]
)

print(
    recent.round(4).to_string(index=False)
)

recent.to_csv(
    OUTPUT / "18_recent_carrier_bias.csv",
    index=False
)


# 6. 历史特征与时间选择偏差

print("\n===== History Feature Correlations =====")

correlations = con.execute(f"""
    SELECT
        CORR(
            v.hist_carrier_count,
            h.available_hours
        ) AS carrier_count_available,

        CORR(
            v.hist_channel_count,
            h.available_hours
        ) AS channel_count_available,

        CORR(
            v.hist_carrier_count,
            h.z
        ) AS carrier_count_target,

        CORR(
            v.hist_channel_count,
            h.z
        ) AS channel_count_target,

        CORR(
            v.hist_carrier_remaining_mean,
            h.available_hours
        ) AS carrier_mean_available,

        CORR(
            v.hist_channel_remaining_mean,
            h.available_hours
        ) AS channel_mean_available

    FROM read_parquet(
        '{(FOLDER / "train_v2.parquet").as_posix()}'
    ) v

    JOIN historical h USING (pkg_no)

    WHERE h.selected
""").df()

print(
    correlations.T.round(4).to_string(header=False)
)

correlations.to_csv(
    OUTPUT / "18_history_correlations.csv",
    index=False
)


# 7. 分服务商计算相关系数
# 避免不同服务商的规模和时效差异干扰分析

print("\n===== Within Carrier Correlations =====")

within = con.execute(f"""
    SELECT
        h.lgs_company_nm,

        COUNT(*) AS n,

        CORR(
            v.hist_carrier_count,
            h.available_hours
        ) AS count_available,

        CORR(
            v.hist_carrier_count,
            h.z
        ) AS count_target,

        CORR(
            v.hist_carrier_remaining_mean,
            h.available_hours
        ) AS mean_available,

        CORR(
            v.hist_carrier_remaining_mean,
            h.z
        ) AS mean_target

    FROM read_parquet(
        '{(FOLDER / "train_v2.parquet").as_posix()}'
    ) v

    JOIN historical h USING (pkg_no)

    WHERE h.selected

    GROUP BY h.lgs_company_nm

    ORDER BY h.lgs_company_nm
""").df()

print(
    within.round(4).to_string(index=False)
)

within.to_csv(
    OUTPUT / "18_within_carrier_correlations.csv",
    index=False
)


# 8. 按历史样本量分位数组进行诊断
# 在服务商内部进行分组

print("\n===== History Count Buckets =====")

count_buckets = con.execute(f"""
    WITH grouped AS (
        SELECT
            h.lgs_company_nm,

            h.available_hours,

            h.z,

            v.hist_carrier_count,

            NTILE(5) OVER (
                PARTITION BY h.lgs_company_nm
                ORDER BY v.hist_carrier_count
            ) AS count_bucket

        FROM read_parquet(
            '{(FOLDER / "train_v2.parquet").as_posix()}'
        ) v

        JOIN historical h USING (pkg_no)

        WHERE h.selected

          AND v.hist_carrier_count IS NOT NULL
    )

    SELECT
        count_bucket,

        COUNT(*) AS n,

        AVG(available_hours) / 24
            AS mean_observation_days,

        AVG(z) AS mean_remaining,

        QUANTILE_CONT(z, 0.90)
            AS remaining_p90,

        QUANTILE_CONT(z, 0.97)
            AS remaining_p97

    FROM grouped

    GROUP BY count_bucket

    ORDER BY count_bucket
""").df()

print(
    count_buckets.round(4).to_string(index=False)
)

count_buckets.to_csv(
    OUTPUT / "18_count_buckets.csv",
    index=False
)


# 9. 绘制每日选择偏差图

plt.figure(figsize=(12, 6))

plt.plot(
    daily["issue_date"],
    daily["full_mean"],
    label="Observed cohort mean"
)

plt.plot(
    daily["issue_date"],
    daily["selected_mean"],
    label="Available-label mean"
)

plt.plot(
    daily["issue_date"],
    daily["full_p97"],
    linestyle="--",
    label="Observed cohort P97"
)

plt.plot(
    daily["issue_date"],
    daily["selected_p97"],
    linestyle="--",
    label="Available-label P97"
)

plt.xlabel("Issue Date")
plt.ylabel("Remaining Hours")
plt.title("Training Label Selection Bias")
plt.legend()
plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig(
    REPORTS / "18_selection_bias.png",
    dpi=200
)

plt.close()


# 10. 绘制每日标签保留率

plt.figure(figsize=(12, 5))

plt.plot(
    daily["issue_date"],
    daily["retention_pct"],
    marker="o"
)

plt.xlabel("Issue Date")
plt.ylabel("Retention Rate (%)")
plt.title("Label Availability by Issue Date")
plt.ylim(0, 105)
plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig(
    REPORTS / "18_label_retention.png",
    dpi=200
)

plt.close()


print(
    f"\nTotal elapsed: "
    f"{time.time() - start:.2f} seconds"
)

con.close()