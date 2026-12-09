from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"

sys.path.insert(0, str(ROOT / "tools"))

from score import score

start = time.time()

SAVE = OUTPUT / "full_submission"
SAVE.mkdir(parents=True, exist_ok=True)

FOLDS = [
    "offline_fold1",
    "offline_fold2",
    "offline_fold3"
]

MODELS = [
    "B08",
    "E04",
    "Hybrid"
]

STRATEGIES = [
    "C01",
    "C02",
    "C03",
    "C04"
]


# 1. 读取基础预测结果

def load_data(dataset, with_truth=True):

    folder = DATA / dataset

    features = pd.read_parquet(
        folder / "val_v1.parquet",
        columns=[
            "pkg_no",
            "lgs_company_nm",
            "pay_to_issue_hours"
        ]
    )

    features["pkg_no"] = (
        features["pkg_no"].astype(str)
    )

    ml = pd.read_parquet(
        OUTPUT / dataset /
        "frozen" / "predictions.parquet",

        columns=[
            "pkg_no",
            "M01_total_mean",
            "E04_ensemble"
        ]
    )

    ml["pkg_no"] = ml["pkg_no"].astype(str)

    ml = ml.rename(columns={
        "E04_ensemble": "E04"
    })

    stat = pd.read_csv(
        OUTPUT / dataset /
        "B08_province_remaining.csv",

        dtype={"pkg_no": str}
    )

    stat = stat.rename(columns={
        "pred_hours": "B08"
    })

    assert features["pkg_no"].is_unique
    assert ml["pkg_no"].is_unique
    assert stat["pkg_no"].is_unique

    assert len(features) == len(ml)
    assert len(features) == len(stat)

    m = features.merge(
        ml,
        on="pkg_no",
        validate="one_to_one"
    )

    m = m.merge(
        stat,
        on="pkg_no",
        validate="one_to_one"
    )

    assert len(m) == len(features)

    m["Hybrid"] = (
        0.5 * m["B08"]
        + 0.5 * m["E04"]
    )

    m["dataset"] = dataset

    if with_truth:

        truth = pd.read_csv(
            folder / "val_truth.csv",
            dtype={"pkg_no": str}
        )

        assert truth["pkg_no"].is_unique
        assert len(truth) == len(m)

        m = m.merge(
            truth[[
                "pkg_no",
                "y_total_hours"
            ]],

            on="pkg_no",

            validate="one_to_one"
        )

        assert len(m) == len(features)

        assert np.isfinite(
            m["y_total_hours"]
        ).all()

    assert np.isfinite(
        m[MODELS].to_numpy()
    ).all()

    assert (m[MODELS] > 0).all().all()

    print(
        f"{dataset}: {len(m):,} rows"
    )

    return m


print("\n===== Loading Offline Predictions =====")

fold_data = {
    name: load_data(name)
    for name in FOLDS
}

oof = pd.concat(
    fold_data.values(),
    ignore_index=True
)

test = load_data(
    "full_test",
    with_truth=False
)

assert len(oof) == 2401389
assert len(test) == 911415

assert oof["pkg_no"].is_unique
assert test["pkg_no"].is_unique

assert set(oof["pkg_no"]).isdisjoint(
    set(test["pkg_no"])
)

groups = sorted(
    oof["lgs_company_nm"].unique()
)

assert len(groups) == 8

assert set(groups) == set(
    test["lgs_company_nm"].unique()
)

for name in FOLDS:

    assert set(
        fold_data[name]["lgs_company_nm"].unique()
    ) == set(groups)


# 2. 原始OOF预测成绩

def evaluate(data, pred):

    return score(
        data["lgs_company_nm"].to_numpy(),
        data["y_total_hours"].to_numpy(),
        np.asarray(pred)
    )


raw_records = []

for name in FOLDS:

    data = fold_data[name]

    for model in MODELS:

        result = evaluate(
            data,
            data[model]
        )

        raw_records.append({
            "dataset": name,
            "model": model,
            "mean_y":
                data["y_total_hours"].mean(),
            "mean_T": data[model].mean(),
            **result
        })

raw_results = pd.DataFrame(
    raw_records
)

print("\n===== Raw Offline Results =====")

print(
    raw_results.round(4)
    .to_string(index=False)
)

raw_results.to_csv(
    OUTPUT / "39_raw_oof_results.csv",
    index=False
)


# 3. 加权分位数

def weighted_quantile(
    values, weights, q
):

    order = np.argsort(values)

    values = values[order]
    weights = weights[order]

    cumulative = np.cumsum(
        weights
    )

    index = np.searchsorted(
        cumulative,
        q * cumulative[-1],
        side="left"
    )

    index = min(
        index, len(values) - 1
    )

    return float(values[index])


# 4. 选择校准批次

def select_batches(
    available_folds,
    strategy
):

    ordered = [
        name for name in FOLDS
        if name in available_folds
    ]

    if strategy == "C01":

        selected = ordered

    elif strategy == "C02":

        selected = ordered[-2:]

    elif strategy == "C03":

        selected = ordered[-1:]

    elif strategy == "C04":

        selected = ordered

    else:

        raise ValueError(strategy)

    data = pd.concat(
        [
            fold_data[name]
            for name in selected
        ],

        ignore_index=True
    )

    return data, selected


# 5. Exact残差校准

def fit_exact(
    data, model, strategy
):

    shifts = {}

    batch_weights = {
        "offline_fold1": 1.0,
        "offline_fold2": 2.0,
        "offline_fold3": 4.0
    }

    for g in groups:

        group = data[
            data["lgs_company_nm"] == g
        ]

        residual = (
            group["y_total_hours"]
            - group[model]
        ).to_numpy()

        if strategy == "C04":

            weights = group[
                "dataset"
            ].map(
                batch_weights
            ).to_numpy(dtype=np.float64)

            q90 = weighted_quantile(
                residual, weights, 0.90
            )

            q97 = weighted_quantile(
                residual, weights, 0.97
            )

        else:

            q90 = np.quantile(
                residual,
                0.90,
                method="higher"
            )

            q97 = np.quantile(
                residual,
                0.97,
                method="higher"
            )

        shifts[g] = max(
            q90,
            q97 - 24
        )

    return shifts


# 6. 官方评分优化
# 仅用于未加权E04校准

def optimize(data, model, initial):

    base = data[
        model
    ].to_numpy(dtype=np.float64)

    y = data[
        "y_total_hours"
    ].to_numpy(dtype=np.float64)

    carrier = data[
        "lgs_company_nm"
    ].to_numpy()

    residual = y - base

    base_bias = base.mean() - y.mean()

    distribution = {}

    for g in groups:

        idx = carrier == g

        distribution[g] = {
            "residual":
                np.sort(residual[idx]),

            "n": idx.sum(),

            "weight": idx.mean()
        }

    def objective(shifts):

        bias = base_bias
        penalty = 0.0

        for g in groups:

            info = distribution[g]

            e = info["residual"]
            n = info["n"]
            delta = shifts[g]

            bias += (
                info["weight"] * delta
            )

            r = np.searchsorted(
                e,
                delta,
                side="right"
            ) / n

            s = 1 - np.searchsorted(
                e,
                delta + 24,
                side="right"
            ) / n

            penalty += 500 * max(
                0, 0.90 - r
            )

            penalty += 500 * max(
                0, s - 0.03
            )

        return abs(bias) + penalty

    shifts = initial.copy()

    best = objective(shifts)

    for step in [4.0, 1.0, 0.25]:

        for epoch in range(3):

            improved = False

            for g in groups:

                old = shifts[g]

                low = initial[g] - 48
                high = initial[g] + 48

                local_best = best
                local_delta = old

                candidates = np.unique(
                    np.append(
                        np.arange(
                            low, high, step
                        ),
                        [old, low, high]
                    )
                )

                for delta in candidates:

                    shifts[g] = float(delta)

                    value = objective(
                        shifts
                    )

                    if value < local_best - 1e-9:

                        local_best = value
                        local_delta = float(delta)

                shifts[g] = local_delta

                if local_best < best - 1e-9:

                    best = local_best
                    improved = True

            if not improved:
                break

    return shifts


# 7. 应用校准参数
# 同时检查物理时间约束

def apply_shifts(
    data, model, shifts
):

    delta = data[
        "lgs_company_nm"
    ].map(shifts).to_numpy(
        dtype=np.float64
    )

    assert np.isfinite(delta).all()

    raw = (
        data[model].to_numpy(
            dtype=np.float64
        )
        + delta
    )

    lower = data[
        "pay_to_issue_hours"
    ].to_numpy(
        dtype=np.float64
    ) + 0.001

    clipped_n = (
        raw < lower
    ).sum()

    pred = np.maximum(
        raw, lower
    )

    assert np.isfinite(pred).all()
    assert (pred > 0).all()

    return pred, clipped_n


# 8. 定义13个候选方案

experiments = []

for model in MODELS:

    for strategy in STRATEGIES:

        experiments.append(
            (
                model,
                strategy,
                "Exact"
            )
        )

experiments.append(
    (
        "E04",
        "C02",
        "Optimized"
    )
)


def fit_strategy(
    data, model, strategy, decision
):

    shifts = fit_exact(
        data,
        model,
        strategy
    )

    if decision == "Optimized":

        shifts = optimize(
            data,
            model,
            shifts
        )

    return shifts


# 9. 跨批次留出诊断

diagnostic_records = []

for model, strategy, decision in experiments:

    candidate = (
        f"{model}_{strategy}_{decision}"
    )

    print(
        f"\n===== {candidate} =====",
        flush=True
    )

    for held_out in FOLDS:

        available = [
            name for name in FOLDS
            if name != held_out
        ]

        calibration, selected = (
            select_batches(
                available,
                strategy
            )
        )

        shifts = fit_strategy(
            calibration,
            model,
            strategy,
            decision
        )

        val = fold_data[held_out]

        pred, clipped_n = apply_shifts(
            val,
            model,
            shifts
        )

        result = evaluate(
            val,
            pred
        )

        diagnostic_records.append({

            "candidate": candidate,

            "model": model,

            "strategy": strategy,

            "decision": decision,

            "held_out": held_out,

            "calibration_batches":
                ",".join(selected),

            "calibration_n":
                len(calibration),

            "validation_n": len(val),

            "mean_T": pred.mean(),

            "clipped_n": clipped_n,

            **result
        })

        print(
            f"Held out={held_out}, "
            f"ME={result['ME']:.4f}, "
            f"Severe={result['pen_severe']:.4f}, "
            f"A={result['A']:.4f}, "
            f"Clipped={clipped_n}",
            flush=True
        )

        del calibration


# 10. 汇总跨批次表现

diagnostic = pd.DataFrame(
    diagnostic_records
)

diagnostic.to_csv(
    OUTPUT / "39_batch_diagnostics.csv",
    index=False
)

summary = diagnostic.groupby(
    [
        "candidate",
        "model",
        "strategy",
        "decision"
    ],

    as_index=False

).agg(

    mean_A=("A", "mean"),

    std_A=("A", "std"),

    worst_A=("A", "max"),

    mean_ME=("ME", "mean"),

    mean_pen_ontime=(
        "pen_ontime", "mean"
    ),

    mean_pen_severe=(
        "pen_severe", "mean"
    )
)

recent = diagnostic[
    diagnostic["held_out"]
    == "offline_fold3"
][[
    "candidate", "A"
]].rename(columns={
    "A": "recent_A"
})

summary = summary.merge(
    recent,
    on="candidate",
    validate="one_to_one"
)

# 主排序依据为三批次平均A
# 最近批次及最差批次用于辅助诊断

summary = summary.sort_values(
    [
        "mean_A",
        "worst_A",
        "recent_A"
    ]
)

summary.to_csv(
    OUTPUT / "39_calibration_comparison.csv",
    index=False
)

print("\n===== Calibration Strategy Comparison =====")

print(
    summary.round(4)
    .to_string(index=False)
)


# 11. 使用完整可选OOF批次
# 估计正式测试集校准参数

final_records = []
shift_records = []
carrier_records = []

for model, strategy, decision in experiments:

    candidate = (
        f"{model}_{strategy}_{decision}"
    )

    calibration, selected = (
        select_batches(
            FOLDS,
            strategy
        )
    )

    shifts = fit_strategy(
        calibration,
        model,
        strategy,
        decision
    )

    pred, clipped_n = apply_shifts(
        test,
        model,
        shifts
    )

    # 仅作校准集内拟合诊断

    cal_pred, cal_clipped = apply_shifts(
        calibration,
        model,
        shifts
    )

    cal_score = evaluate(
        calibration,
        cal_pred
    )

    # 正式测试集没有真实标签

    estimated_actual = test[
        "M01_total_mean"
    ].mean()

    final_records.append({

        "candidate": candidate,

        "calibration_n":
            len(calibration),

        "calibration_batches":
            ",".join(selected),

        "calibrated_A":
            cal_score["A"],

        "test_raw_mean":
            test[model].mean(),

        "test_final_mean":
            pred.mean(),

        "estimated_actual_mean":
            estimated_actual,

        "estimated_mean_gap":
            pred.mean() - estimated_actual,

        "test_min":
            pred.min(),

        "test_p50":
            np.quantile(pred, 0.50),

        "test_p97":
            np.quantile(pred, 0.97),

        "test_max":
            pred.max(),

        "test_over_30d_pct":
            (pred > 720).mean() * 100,

        "clipped_n":
            clipped_n
    })

    for g in groups:

        idx = (
            test["lgs_company_nm"]
            .to_numpy() == g
        )

        shift_records.append({

            "candidate": candidate,

            "lgs_company_nm": g,

            "delta": shifts[g]
        })

        carrier_records.append({

            "candidate": candidate,

            "lgs_company_nm": g,

            "n": idx.sum(),

            "raw_mean":
                test.loc[idx, model].mean(),

            "final_mean":
                pred[idx].mean(),

            "final_p97":
                np.quantile(
                    pred[idx], 0.97
                ),

            "max":
                pred[idx].max(),

            "over_30d_pct":
                (pred[idx] > 720).mean()
                * 100
        })

    submission = pd.DataFrame({

        "pkg_no": test["pkg_no"],

        "pred_hours": pred
    })

    assert len(submission) == 911415
    assert submission["pkg_no"].is_unique
    assert submission.notna().all().all()

    submission.to_csv(

        SAVE / f"{candidate}.csv",

        index=False,

        float_format="%.6f"
    )

    print(
        f"Saved {candidate}: "
        f"calibration A={cal_score['A']:.4f}, "
        f"test mean={pred.mean():.4f}"
    )

    del calibration


# 12. 输出最终候选结果

final = pd.DataFrame(
    final_records
)

shifts = pd.DataFrame(
    shift_records
)

details = pd.DataFrame(
    carrier_records
)

final = final.merge(

    summary[[
        "candidate",
        "mean_A",
        "std_A",
        "worst_A",
        "recent_A"
    ]],

    on="candidate",

    validate="one_to_one"
)

final = final.sort_values(
    [
        "mean_A",
        "worst_A",
        "recent_A"
    ]
)

final.to_csv(
    OUTPUT / "39_full_submission_summary.csv",
    index=False
)

shifts.to_csv(
    OUTPUT / "39_full_submission_shifts.csv",
    index=False
)

details.to_csv(
    OUTPUT / "39_full_carrier_details.csv",
    index=False
)

print("\n===== Full Submission Summary =====")

print(
    final[[
        "candidate",
        "calibration_n",
        "calibrated_A",
        "mean_A",
        "worst_A",
        "recent_A",
        "test_final_mean",
        "test_p97",
        "test_max",
        "clipped_n"
    ]].round(4).to_string(index=False)
)

print("\n===== Final Carrier Shifts =====")

print(
    shifts.pivot(

        index="lgs_company_nm",

        columns="candidate",

        values="delta"

    ).round(4).to_string()
)


# 13. 输出诊断排名第一的候选

best_candidate = final.iloc[0][
    "candidate"
]

print("\n===== Best Diagnostic Candidate =====")

print(
    final.iloc[0]
    .to_string()
)

print("\n===== Best Candidate Carrier Details =====")

print(

    details[
        details["candidate"]
        == best_candidate
    ].round(4).to_string(index=False)
)

print(
    f"\nTotal elapsed: "
    f"{time.time() - start:.2f} seconds"
)

print(
    "\nAll full-data candidates generated."
)

print(
    "Existing safe submission is unchanged."
)