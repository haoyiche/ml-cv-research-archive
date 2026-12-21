# Multi-Element Spectrum Deep Learning

> 多元素光谱信号深度学习建模实验（**PyTorch**），与 `nuclide-spectrum-ml/` 同属光谱定量/分类研究方向，聚焦 **1D-CNN、BP 神经网络、LSTM 序列建模**及多元素联合实验（含 `Cu4400` 样本实验）。

## 脚本清单（8 个 `.py`）

- `1D卷积(2).py`：一维卷积神经网络光谱特征提取与建模
- `BP.py`：BP 神经网络基线建模
- `LSTM.py` / `LSTM_specyrum.py`：LSTM 序列建模与光谱时序化处理
- `mutli_elements_Cu4400.py`：多元素联合分析脚本
- `train.py` / `test.py` / `shicetest.py`：训练与测试评估入口

## 说明

- 全部脚本已通过 Python `ast.parse` 语法检查（`0 errors`）。
- 原始光谱数据表未随公开仓库分发，运行前需按本地数据路径配置输入。
