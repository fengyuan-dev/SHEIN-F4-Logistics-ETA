from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs"

v1 = pd.read_csv(
    OUTPUT / "12_lgb_v1_results.csv"
)

v2 = pd.read_csv(
    OUTPUT / "15_lgb_v2_results.csv"
)

comparison = v1.merge(
    v2,
    on="method",
    suffixes=("_v1", "_v2"),
    validate="one_to_one"
)

metrics = [
    "A",
    "ME",
    "pen_ontime",
    "pen_severe",
    "MAE",
    "RMSE"
]

for col in metrics:

    comparison[f"{col}_diff"] = (
        comparison[f"{col}_v2"]
        - comparison[f"{col}_v1"]
    )

comparison["A_improvement_pct"] = (
    (comparison["A_v1"] - comparison["A_v2"])
    / comparison["A_v1"] * 100
)

comparison = comparison.sort_values("A_v2")

print("\n===== V1 vs V2 Score Comparison =====")

print(comparison[[
    "method",
    "A_v1",
    "A_v2",
    "A_diff",
    "A_improvement_pct",
    "ME_diff",
    "pen_ontime_diff",
    "pen_severe_diff"
]].round(4).to_string(index=False))


print("\n===== Mean Model Comparison =====")

mean_models = comparison[
    comparison["method"].str.contains("_mean")
]

print(mean_models[[
    "method",
    "MAE_v1",
    "MAE_v2",
    "RMSE_v1",
    "RMSE_v2",
    "RMSE_diff",
    "ME_v1",
    "ME_v2"
]].round(4).to_string(index=False))


# 历史特征重要性分析

importance = pd.read_csv(
    OUTPUT / "15_lgb_v2_feature_importance.csv"
)

importance["is_history"] = (
    importance["feature"].str.startswith("hist_")
)

importance["gain_pct"] = (
    importance["gain"]
    / importance.groupby("model")["gain"].transform("sum")
    * 100
)

history_summary = importance.groupby(
    "model"
).apply(
    lambda x: x.loc[
        x["is_history"], "gain_pct"
    ].sum()
).reset_index(name="history_gain_pct")

print("\n===== Historical Feature Gain Share =====")

print(
    history_summary.round(4)
    .to_string(index=False)
)


print("\n===== M06 Historical Feature Importance =====")

history_detail = importance[
    (importance["model"] == "M06_remaining_p97")
    & importance["is_history"]
].sort_values(
    "gain_pct",
    ascending=False
)

print(history_detail[[
    "feature",
    "gain",
    "gain_pct",
    "split"
]].round(4).to_string(index=False))

comparison.to_csv(
    OUTPUT / "16_v1_v2_comparison.csv",
    index=False
)

history_summary.to_csv(
    OUTPUT / "16_history_gain_summary.csv",
    index=False
)