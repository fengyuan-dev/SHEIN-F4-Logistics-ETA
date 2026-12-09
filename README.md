# SHEIN F4 · 包裹何时到？

队伍：youyou111（1人）。最终模型：E04 Raw，全量训练的双目标分位数融合；不额外做服务商残差校准。

## 1. 交付内容与目录

代码仓库：[SHEIN-F4-Logistics-ETA](https://github.com/fengyuan-dev/SHEIN-F4-Logistics-ETA)。仓库包含40个Python脚本、评分工具、46份实验汇总CSV及12张图表（实验结果提交版本：`1e224c2`）。原始数据及正式预测CSV不随仓库发布。

```text
SHEIN-F4/
  data/                  # 官方题包数据；仓库不包含
  src/                   # Step 01–40 脚本（含复用步骤）
  tools/score.py         # 官方评分脚本
  results/               # 46份实验汇总CSV
  reports/               # 12张实验图表及交付报告
  outputs/               # 本地生成的实验汇总与预测
  models/                # 本地训练生成的模型
  requirements.txt
  README.md
```

官方数据：`train_202608_0920.csv`（5,267,074行），`test_202609.csv`（911,415行）。从官方题包获取，放入项目根目录 `data/`。执行 `python .\src\01_data_init.py`，无需参数。DuckDB使用6GB内存、8线程，全部字段按VARCHAR读取，生成ZSTD压缩的Parquet并检查ID、时间和标签。脚本会跳过已存在的Parquet，复现应使用干净目录；即使已有Parquet也需保留原CSV供脚本读取大小。

## 2. 运行环境

Windows PowerShell，Python 3.14.7，Intel i7-14650HX、约16GB内存。主要依赖：NumPy 2.5.5、Pandas 3.1.2、DuckDB 2.0.1、LightGBM 4.7.0、PyArrow 26.0.1。scikit-learn 用于模型评估；其版本未锁定。随机种子2026。所有模型使用CPU；DuckDB内存限制6GB，训练脚本顺序运行。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```


## 3. 全量候选和最终审计复现路径

从项目根目录依次执行以下命令。若存在旧版时间安全预测，Step 40 同时生成相关对照统计。

```powershell
python .\src\01_data_init.py
python .\src\35_build_full_data.py
python .\src\25_build_final_features.py offline_fold1
python .\src\25_build_final_features.py offline_fold2
python .\src\25_build_final_features.py offline_fold3
python .\src\25_build_final_features.py full_test
python .\src\37_train_full_models.py offline_fold1
python .\src\37_train_full_models.py offline_fold2
python .\src\37_train_full_models.py offline_fold3
python .\src\37_train_full_models.py full_test
python .\src\38_statistical_full.py
python .\src\39_offline_calibration.py
python .\src\40_final_audit.py
```

35号脚本构建全量训练及三个互斥留出批次。25号生成V1特征。37号固定轮数训练（M01=836、M02=101、M03=102、M05=113、M06=104）。38号生成B08统计对照，39号生成13个校准候选，40号补入3个Raw候选并审计。四个模型训练批次实测约789秒（187.07+185.09+188.26+228.98），数据构建42.43秒、四次特征构建约11秒、统计预测5.40秒、校准85.35秒、审计91.95秒；不含原CSV转换，实际耗时依硬件而异。

最终预测：`outputs/full_submission/submission.csv`。时间安全对照版本：`outputs/submission/submission.csv`。

## 4. 研究实验复核索引

| 研究阶段 | 脚本步骤 | 汇总依据 |
|---|---|---|
| 数据质量及分布 | 01–07 | 03_label_summary.csv、04_carrier_distribution.csv、05_feature_eta2.csv、07_truncation_simulation.csv |
| 时间切分、统计及机器学习基准 | 08–13 | 09_fold1_baseline_results.csv、12_lgb_v1_results.csv |
| 历史特征、成熟度及滚动消融 | 14–21 | 17_history_ablation_results.csv、18_window_selection_bias.csv、19_maturity_results.csv、21_rolling_results.csv |
| 融合、评分优化及冻结验证 | 22–28 | 22_promise_ensemble_results.csv、23_score_optimization_results.csv、27_fold2_results.csv、28_final_baseline_comparison.csv |
| 时间安全预测及审计 | 29–34 | 29_dataset_summary.csv、34_submission_audit.csv |
| 全量数据、离线诊断及最终审计 | 35–40 | 35_full_dataset_summary.csv、39_raw_oof_results.csv、39_batch_diagnostics.csv、40_final_model_comparison.csv、40_final_submission_audit.csv |

27号文件原位置为 `outputs/final_validation/`，仓库 `results/` 中已提供其汇总副本。Step 30 与 Step 36 复用 Step 25，Step 28 包含三个统计对照脚本。34_submission_audit.csv 由34号脚本生成，不包含在仓库的46份汇总中。时间回测保留切分前签收标签；正式全量训练按赛题第六节允许使用全部官方训练标签。离线诊断不能替代时间验证或正式测试得分。

## 5. 结果文件校验

- 两列 `pkg_no,pred_hours`；911,415行，不含重复、缺失或多余ID。
- 预测值为有限正数，且大于支付至流入的已知耗时。
- 最终均值237.443954h，P97 377.436034h。
- 本次生成文件的 SHA256：`f127a0fe162e671b235f0da846e1070e973d839ab318021dcdafe32472787769`。

```powershell
Get-FileHash .\outputs\full_submission\submission.csv -Algorithm SHA256
```

官方评分脚本 `tools/score.py` 用于具有真实标签的验证集。测试集真实标签由主办方保管，因此本文所报告的评分均来自本地验证与离线诊断实验。仓库不包含赛事原始数据，复现需使用官方题包中的数据文件。
