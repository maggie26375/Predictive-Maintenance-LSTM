# Predictive Maintenance with LSTM (Fine-Tuned Summary)

本仓库基于 NASA C-MAPSS 风格涡扇发动机数据，使用 LSTM 做回归任务：
**预测发动机剩余寿命 RUL（Remaining Useful Life）**。

当前文档为本次 `src/lstm/regression-fine-tuned.py` 的实验总结与说明。

## 本次已完成的关键改动（Top 4）

相对原始 `regression.py`，已在 `regression-fine-tuned.py` 中完成以下优化：

1. **RUL 截断（业务向优化）**
   - `max_rul = 130`
   - 训练与测试的 RUL 都做了 `clip(upper=max_rul)`。
   - 目的：减少超长寿命样本对损失的主导，让模型更关注临近失效区间。

2. **优化器改为 Adam**
   - 从 `rmsprop` 改为 `Adam(learning_rate=0.001)`。
   - 目的：提升训练稳定性与收敛效率。

3. **增加 Baseline 对照**
   - 在测试评估中新增均值基线（`Baseline MAE`）。
   - 目的：验证 LSTM 是否真正优于简单策略。

4. **增加 Low-RUL MAE**
   - 新增低 RUL 区间（`RUL <= 30`）误差指标。
   - 目的：面向工业维护场景，突出临近故障区间的预测质量。

## 兼容性修复（Colab / 新版 Keras）

- 导入已统一为 `tensorflow.keras` 风格，避免 `keras.layers.core` 报错。
- 训练历史 MAE 键名已做兼容：
  - 支持 `mae/val_mae`
  - 也兼容 `mean_absolute_error/val_mean_absolute_error`

## 日志怎么看（你这次训练的含义）

从你提供的训练日志看，训练过程是健康的：

- 早期（1~40轮）`val_loss`、`val_mae` 持续下降，模型在稳定学习。
- 中后期出现明显性能跃升（约 50 轮后），验证集指标快速改善。
- 后期达到较好水平：
  - `val_mae` 下降到约 **7.46**
  - `val_r2_keras` 提升到约 **0.91**

这说明模型已经从“未学到有效模式”进入“可解释大部分方差”的状态。

## 关于你看到的 WARNING

### 1) `HDF5 file is legacy`

这是保存格式提示，不是错误，不影响训练正确性。  
原因：当前保存模型路径使用了 `.h5`。

如需去掉 warning，可把模型文件改为：

`../../Output/regression_model.keras`

### 2) 训练提前停止是否异常

若启用 `EarlyStopping`，训练不一定跑满 100 轮是正常行为。  
如果没触发 EarlyStopping，也可能跑到设定上限后结束。

## 快速运行说明

建议在 Colab 或本地使用 Python 3 + TensorFlow 2.x。

执行脚本：

```bash
python src/lstm/regression-fine-tuned.py
```

输出内容包括：

- 训练过程指标（loss/mae/r2 + val_*）
- 训练与测试预测文件（`Output/submit_train.csv`, `Output/submit_test.csv`）
- 曲线图（R2、MAE、loss、预测对比图）
- 额外评估：
  - `Baseline MAE`
  - `Low-RUL MAE`

## 当前结论

- 本次 fine-tuned 版本相对原始脚本具备更好的可解释性与实验规范性。
- 从日志看，模型训练是稳定且有效的，验证集指标达到可用水平。
- 下一步建议优先做：
  1. 按 `id` 分组划分验证集（避免样本泄漏）
  2. 对比不同 `sequence_length`（30/50/80）
  3. 统一模型保存为 `.keras` 格式

## 参考

- [Azure Predictive Maintenance LSTM Notebook](https://github.com/Azure/lstms_for_predictive_maintenance/blob/master/Deep%20Learning%20Basics%20for%20Predictive%20Maintenance.ipynb)
- [Azure Gallery Experiment (Regression)](https://gallery.azure.ai/Experiment/Predictive-Maintenance-Step-2A-of-3-train-and-evaluate-regression-models-2)
- [NASA Turbofan Dataset (C-MAPSS)](https://ti.arc.nasa.gov/tech/dash/pcoe/prognostic-data-repository/#turbofan)
