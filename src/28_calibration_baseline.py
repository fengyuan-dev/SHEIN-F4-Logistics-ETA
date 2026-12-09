from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"

sys.path.insert(0, str(ROOT / "tools"))

from score import score

start = time.time()

con = duckdb.connect()
con.execute("SET memory_limit = '6GB'")
con.execute("SET threads = 8")

con.execute(f"""
    SET temp_directory = '{(DATA / 'temp').as_posix()}'
""")

FOLD = "calibration"
FOLDER = DATA / FOLD

MIN_GROUP_SIZE = 100

con.execute(f"""
    CREATE VIEW train AS
    SELECT
        pkg_no,
        lgs_company_nm,
        shpp_chnl,
        shpp_prvn_nm,
        CAST(y_total_hours AS DOUBLE) AS y,

        EPOCH(
            CAST(issue_time AS TIMESTAMP)
            - CAST(pay_time AS TIMESTAMP)
        ) / 3600.0 AS d,

        EPOCH(
            CAST(sign_time AS TIMESTAMP)
            - CAST(issue_time AS TIMESTAMP)
        ) / 3600.0 AS z

    FROM read_parquet(
        '{(FOLDER / "train.parquet").as_posix()}'
    )
""")

con.execute(f"""
    CREATE VIEW val AS
    SELECT
        pkg_no,
        lgs_company_nm,
        shpp_chnl,
        shpp_prvn_nm,

        EPOCH(
            CAST(issue_time AS TIMESTAMP)
            - CAST(pay_time AS TIMESTAMP)
        ) / 3600.0 AS d

    FROM read_parquet(
        '{(FOLDER / "val_features.parquet").as_posix()}'
    )
""")

truth = pd.read_csv(
    FOLDER / "val_truth.csv"
)

PRED_FOLDER = OUTPUT / FOLD
PRED_FOLDER.mkdir(exist_ok=True)

results = []
details = []


# 1. 统一评估函数

def evaluate(method, predictions):

    assert predictions["pkg_no"].is_unique

    assert len(predictions) == len(truth)

    m = truth.merge(
        predictions,
        on="pkg_no",
        validate="one_to_one"
    )

    assert len(m) == len(truth)

    assert np.isfinite(m["pred_hours"]).all()
    assert (m["pred_hours"] > 0).all()

    result = score(
        m["lgs_company_nm"],
        m["y_total_hours"],
        m["pred_hours"]
    )

    result["method"] = method

    result["mean_T"] = m["pred_hours"].mean()

    result["mean_y"] = m["y_total_hours"].mean()

    result["signed_bias"] = (
        result["mean_T"] - result["mean_y"]
    )

    results.append(result)

    # 各服务商详细评分

    m["ontime"] = (
        m["y_total_hours"] <= m["pred_hours"]
    )

    m["severe"] = (
        m["y_total_hours"] - m["pred_hours"] > 24
    )

    group = m.groupby("lgs_company_nm").agg(
        n=("pkg_no", "size"),
        mean_y=("y_total_hours", "mean"),
        mean_T=("pred_hours", "mean"),
        ontime_rate=("ontime", "mean"),
        severe_rate=("severe", "mean")
    ).reset_index()

    group["pen_ontime"] = (
        500 * np.maximum(
            0, 0.90 - group["ontime_rate"]
        )
    )

    group["pen_severe"] = (
        500 * np.maximum(
            0, group["severe_rate"] - 0.03
        )
    )

    group["method"] = method

    details.append(group)

    predictions.to_csv(
        PRED_FOLDER / f"{method}.csv",
        index=False
    )

    print(
        f"{method}: "
        f"ME={result['ME']:.4f}, "
        f"OnTime={result['pen_ontime']:.4f}, "
        f"Severe={result['pen_severe']:.4f}, "
        f"A={result['A']:.4f}",
        flush=True
    )


# 2. 全局统计预测

print("\n===== Global Baseline =====")

for method, expression in [
    ("B01_global_mean", "AVG(y)"),
    ("B02_global_p97", "QUANTILE_CONT(y, 0.97)")
]:

    T = con.execute(f"""
        SELECT {expression}
        FROM train
    """).fetchone()[0]

    predictions = con.execute(f"""
        SELECT
            pkg_no,
            {T} AS pred_hours
        FROM val
    """).df()

    evaluate(method, predictions)


# 3. 分组预测

print("\n===== Group Baseline =====")

groupings = [
    ["lgs_company_nm"],

    ["lgs_company_nm", "shpp_chnl"],

    [
        "lgs_company_nm",
        "shpp_chnl",
        "shpp_prvn_nm"
    ]
]

methods = {
    "y": [
        "B03_carrier_total",
        "B04_channel_total",
        "B05_province_total"
    ],

    "z": [
        "B06_carrier_remaining",
        "B07_channel_remaining",
        "B08_province_remaining"
    ]
}

for target in ["y", "z"]:

    # 全局回退值

    global_T = con.execute(f"""
        SELECT GREATEST(
            QUANTILE_CONT({target}, 0.90),
            QUANTILE_CONT({target}, 0.97) - 24
        )
        FROM train
    """).fetchone()[0]

    # 服务商级回退值

    carrier = con.execute(f"""
        SELECT
            lgs_company_nm,
            GREATEST(
                QUANTILE_CONT({target}, 0.90),
                QUANTILE_CONT({target}, 0.97) - 24
            ) AS T
        FROM train
        GROUP BY lgs_company_nm
    """).df()

    con.register("carrier", carrier)

    for method, cols in zip(
        methods[target], groupings
    ):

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

            HAVING COUNT(*) >= {MIN_GROUP_SIZE}
        """).df()

        con.register("promises", group)

        base = f"COALESCE(p.T, c.T, {global_T})"

        if target == "z":
            prediction = f"v.d + {base}"
        else:
            prediction = base

        predictions = con.execute(f"""
            SELECT
                v.pkg_no,

                GREATEST(
                    0.001,
                    {prediction}
                ) AS pred_hours

            FROM val v

            LEFT JOIN promises p
                USING ({keys})

            LEFT JOIN carrier c
                USING (lgs_company_nm)
        """).df()

        evaluate(method, predictions)

        con.unregister("promises")

    con.unregister("carrier")


# 4. 汇总结果

results = pd.DataFrame(results)

results = results[[
    "method",
    "mean_y",
    "mean_T",
    "signed_bias",
    "ME",
    "pen_ontime",
    "pen_severe",
    "B",
    "A"
]].sort_values("A")

print("\n===== Baseline Results =====")

print(
    results.round(4).to_string(index=False)
)

results.to_csv(
    OUTPUT / f"28_{FOLD}_baseline_results.csv",
    index=False
)


# 5. 输出服务商评分明细

details = pd.concat(
    details,
    ignore_index=True
)

details.to_csv(
    OUTPUT / f"28_{FOLD}_carrier_details.csv",
    index=False
)

best_method = results.iloc[0]["method"]

print(f"\n===== Best Method: {best_method} =====")

best_detail = details[
    details["method"] == best_method
].copy()

best_detail["ontime_pct"] = (
    best_detail["ontime_rate"] * 100
)

best_detail["severe_pct"] = (
    best_detail["severe_rate"] * 100
)

print(
    best_detail[[
        "lgs_company_nm",
        "n",
        "mean_y",
        "mean_T",
        "ontime_pct",
        "severe_pct",
        "pen_ontime",
        "pen_severe"
    ]].round(4).to_string(index=False)
)

print(
    f"\nTotal elapsed: {time.time() - start:.2f} seconds"
)

con.close()