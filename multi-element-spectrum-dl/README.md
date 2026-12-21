# Multi-Element Spectrum Deep Learning

> 面向多元素能谱信号（含 `dataset_Cu.mat` / `Cu4400` 等多元素混合样本）的深度学习分类与定量分析实验。与 [`nuclide-spectrum-ml/`](../nuclide-spectrum-ml/) 同属光谱信号建模方向，但重点转向 **多标签分类（`BCEWithLogitsLoss`）** 与 **端到端卷积/循环序列建模**。

---

## 一、模型路线与对比框架

```mermaid
flowchart LR
    MAT["MATLAB 光谱数据<br/>(dataset_Cu.mat / matlab.mat)"] --> CNN["GammaSpectrumCNN<br/>(mutli_elements_Cu4400.py)<br/>Conv1d(k=7,s=3) ×2 → FC"]
    MAT --> MLP["MultiLabelMLP<br/>(BP.py)<br/>FC: input → 512 → 256 → C"]
    MAT --> LSTM1["LSTMModel 多标签<br/>(LSTM.py)<br/>BCEWithLogitsLoss"]
    MAT --> LSTM2["LSTMModel 多分类<br/>(LSTM_specyrum.py)<br/>CrossEntropyLoss"]
    MAT --> C1D["Conv1D 回归原型<br/>(1D卷积(2).py)"]
    CNN & MLP & LSTM1 & LSTM2 --> EVAL["混淆矩阵评估与可视化<br/>(shicetest.py: plot_confuse)"]
```

---

## 二、全部 8 个脚本逐文件详表

| 脚本 | 行数 | 核心类 / 函数 | 架构、损失与关键配置 |
| :--- | :---: | :--- | :--- |
| `mutli_elements_Cu4400.py` | 334 | `GammaSpectrumCNN` | **主实验 CNN 模型**：`Conv1d(1→32, k=7, s=3, p=1)` → `Conv1d(32→64, k=7, s=3, p=1)` → `Linear(64×107→32)` → `Linear(32→num_classes)`；`BCEWithLogitsLoss` 多标签损失，`Adam(weight_decay=1e-3)`。 |
| `BP.py` | 309 | `MultiLabelMLP` | 三层全连接多标签基线：`input_dim → 512 → 256 → num_classes`；`BCEWithLogitsLoss`，`Adam(weight_decay=1e-3)`。 |
| `LSTM.py` | 245 | `LSTMModel` | `nn.LSTM(batch_first=True)` + `Linear(hidden_size→num_classes)`；面向多元素共存任务的 **`BCEWithLogitsLoss`**，`Adam(lr=1e-3)`，100 epochs。 |
| `LSTM_specyrum.py` | 294 | `LSTMModel` | 与 `LSTM.py` 结构对应，改用 **`CrossEntropyLoss`** 面向互斥单标签多分类对照实验，`Adam(lr=1e-3)`，100 epochs。 |
| `1D卷积(2).py` | 306 | `Conv1DRegressionModel`（演进草稿） | 保留了单层/双层 `Conv1d(kernel_size=3)` 多版迭代草稿，记录早期通道数与全连接输入维度调整过程。 |
| `train.py` | 113 | 训练入口 | 模块化训练脚本，使用 `Adam(lr=configer.lr, weight_decay=1e-4)`。 |
| `test.py` | 78 | 测试入口 | 模型加载与推理验证脚本。 |
| `shicetest.py` | 129 | `plot_confuse` | 预测结果统计与混淆矩阵绘图工具。 |

---

## 三、运行前提与依赖

- **依赖库**：`torch`、`numpy`、`pandas`、`scipy`（用于 `scipy.io.loadmat` 读取 `.mat` 光谱矩阵）、`scikit-learn`、`matplotlib`。
- **数据说明**：本公开仓库不含 `dataset_Cu.mat` / `matlab.mat` 原始能谱文件；运行前请按对应脚本的数据键名准备本地 `.mat` 文件。
- **语法状态**：全部 8 个 `.py` 文件已通过 Python `ast.parse` 语法校验（`0 errors`）。
