from pathlib import Path
import duckdb
import time

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

start = time.time()

con = duckdb.connect()
con.execute("SET memory_limit = '6GB'")
con.execute("SET threads = 8")
con.execute("SET preserve_insertion_order = false")

con.execute(f"""
    SET temp_directory = '{(DATA / 'temp').as_posix()}'
""")

con.execute(f"""
    CREATE VIEW raw_train AS
    SELECT *
    FROM read_parquet(
        '{(DATA / "train_202608_0920.parquet").as_posix()}'
    )
""")

# 获取测试集字段，保证验证集输入字段与测试集一致

features = con.execute(f"""
    DESCRIBE SELECT *
    FROM read_parquet(
        '{(DATA / "test_202609.parquet").as_posix()}'
    )
""").df()["column_name"].tolist()

feature_sql = ", ".join(f'"{c}"' for c in features)

folds = {
    "fold1": ("2026-09-01", "2026-09-10"),
    "fold2": ("2026-09-12", "2026-09-21")
}

for name, (begin, end) in folds.items():

    print(f"\n===== {name} =====", flush=True)

    folder = DATA / name
    folder.mkdir(exist_ok=True)

    # 训练集：只保留切分前已经签收的包裹

    con.execute(f"""
        CREATE OR REPLACE VIEW fold_train AS
        SELECT *
        FROM raw_train
        WHERE CAST(pay_time AS TIMESTAMP)
                  < TIMESTAMP '{begin}'
          AND CAST(sign_time AS TIMESTAMP)
                  < TIMESTAMP '{begin}'
    """)

    # 验证集：按照支付日期划分，不过滤签收时间

    con.execute(f"""
        CREATE OR REPLACE VIEW fold_val AS
        SELECT *
        FROM raw_train
        WHERE CAST(pay_time AS TIMESTAMP)
                  >= TIMESTAMP '{begin}'
          AND CAST(pay_time AS TIMESTAMP)
                  < TIMESTAMP '{end}'
    """)

    # 保存完整训练集，供后续历史特征使用

    con.execute(f"""
        COPY (
            SELECT * FROM fold_train
        )
        TO '{(folder / "train.parquet").as_posix()}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    # 验证集仅保留预测时允许使用的23个字段

    con.execute(f"""
        COPY (
            SELECT {feature_sql}
            FROM fold_val
        )
        TO '{(folder / "val_features.parquet").as_posix()}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    # 验证集真实标签单独保存

    con.execute(f"""
        COPY (
            SELECT
                pkg_no,
                lgs_company_nm,
                CAST(y_total_hours AS DOUBLE)
                    AS y_total_hours
            FROM fold_val
        )
        TO '{(folder / "val_truth.csv").as_posix()}'
        (FORMAT CSV, HEADER)
    """)

    # 数据核验

    train_n = con.execute("""
        SELECT COUNT(*) FROM fold_train
    """).fetchone()[0]

    val_n = con.execute("""
        SELECT COUNT(*) FROM fold_val
    """).fetchone()[0]

    overlap = con.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT pkg_no FROM fold_train
            INTERSECT
            SELECT pkg_no FROM fold_val
        )
    """).fetchone()[0]

    leakage = con.execute(f"""
        SELECT COUNT(*)
        FROM fold_train
        WHERE CAST(sign_time AS TIMESTAMP)
              >= TIMESTAMP '{begin}'
    """).fetchone()[0]

    val_mean = con.execute("""
        SELECT AVG(CAST(y_total_hours AS DOUBLE))
        FROM fold_val
    """).fetchone()[0]

    carrier_count = con.execute("""
        SELECT COUNT(DISTINCT lgs_company_nm)
        FROM fold_val
    """).fetchone()[0]

    print(f"Train rows: {train_n:,}")
    print(f"Val rows: {val_n:,}")
    print(f"Overlap: {overlap}")
    print(f"Future label leakage: {leakage}")
    print(f"Val mean: {val_mean:.4f}")
    print(f"Val carriers: {carrier_count}")

    assert overlap == 0
    assert leakage == 0

    print("Validation split passed.")

print(f"\nTotal elapsed: {time.time() - start:.2f} seconds")

con.close()