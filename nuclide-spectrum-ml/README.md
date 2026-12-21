# 基于机器学习的石灰石含量预测（毕业论文配套实验代码）

> **本科毕业论文《基于机器学习的石灰石含量预测》（*Predicting Limestone Composition Using Machine Learning*）** 配套完整实验代码仓库（**28 个有效 `.py` 脚本**）。面向 **1,024 维能谱通道特征**（`特征0`～`特征1023`）预测石灰石中 **Ca、Mg、Si、O、C** 五种关键元素含量，涵盖 **传统机器学习**（SVR、随机森林、GBDT、XGBoost）与 **深度学习**（1D-CNN、MLP、SimpleRNN、稀疏自编码器）、**贝叶斯超参数优化** 以及 **排列特征重要性 + SHAP + 1D Grad-CAM 可解释性分析**。
>
> **脱敏论文核心摘要与完整对比表**：[docs/thesis_summary.md](docs/thesis_summary.md)（不含任何个人身份、学号、导师、学校或致谢信息）。

---

## 一、论文核心实验结论速览

- **最佳综合模型**：**SVR（SVM）** 在 **Ca、Si、O、C** 四种元素上综合精度最高（**Ca 元素 $R^2$ 达 `0.945`**）；**1D-CNN** 在 **Mg** 元素上表现最佳。
- **关键改善幅度**（源自论文第 4 章表 7，完整 20 组逐项对比见 [docs/thesis_summary.md](docs/thesis_summary.md)）：
  - **Ca / Si / O / C**：SVR 相对随机森林（RF）MSE 降低 **`52.34% ~ 54.86%`**、MAE 降低 **`24.89% ~ 27.43%`**；相对 MLP / 1D-CNN / XGBoost MSE 降低 **`23.12% ~ 34.99%`**。
  - **Mg**：1D-CNN 相对 SVM $R^2$ 提升 **`+3.97%`**、MSE 降低 **`22.25%`**、MAE 降低 **`30.15%`**；相对 RF $R^2$ 提升 **`+6.81%`**、MSE 降低 **`32.32%`**。

---

## 二、实验流水线架构

```mermaid
flowchart LR
    RAW["原始能谱特征表<br/>(原始数据集 / 累加数据集)"] --> PRE["预处理与分布检验<br/>(boxcox_transform<br/>decreasing_subtraction<br/>归一化适用性检验)"]
    PRE --> ML["传统机器学习回归<br/>(SVR / RandomForest<br/>GBDT / XGBoost)"]
    PRE --> DL["深度学习建模<br/>(1D-CNN / MLP / SimpleRNN<br/>SparseAutoencoder 降维)"]
    ML --> OPT1["skopt.gp_minimize<br/>贝叶斯超参优化 (n_calls=50)"]
    DL --> OPT2["bayes_opt.BayesianOptimization<br/>超参搜索"]
    OPT1 --> XAI1["SHAP 全局解释<br/>(特征排序 / 正负贡献 / 分布)"]
    OPT2 --> XAI2["1D Grad-CAM<br/>(最后卷积层梯度加权定位)"]
```

---

## 三、可视化结果示例

| 1D 卷积优化曲线 | XGBoost / GBDT 拟合图 | MLP 优化过程 | 随机森林优化前 |
| :---: | :---: | :---: | :---: |
| ![1D CNN](assets/1D卷积优化图_1714121665917.jpg) | ![GBDT](assets/GBDT有画图_XGBoost有画图.png) | ![MLP](assets/MLP优化可视化图_ac.png) | ![RF](assets/随机森林优化图_优化前.jpg) |

---

## 四、全部 28 个脚本逐模块详表

### 1. 深度学习建模与结构可视化

| 脚本 | 核心类 / 函数 | 技术实现说明 |
| :--- | :--- | :--- |
| `1D卷积.py` | `Conv1DRegressionModel`, `boxcox_transform` | 一维卷积回归基线模型（含 Box-Cox 变换预处理与误差可视化）。 |
| `1D_2.py` | `Conv1DRegressionModel`（含 `hook_last_conv`, `save_last_conv_output`, `get_activations_gradient`）, `grad_cam` | **1D-CNN Grad-CAM 可解释性版本**：通过反向钩子捕获最后卷积层梯度，定位对回归输出最敏感的能谱波段。 |
| `1D参数优化.py` | `Conv1DRegressionModel`, `train_evaluate` | 使用 **`bayes_opt.BayesianOptimization`** 自动搜索滤波器数量、Dropout、学习率（log 空间）与 batch size。 |
| `MLP.py` | `MLPRegressionModel`, `PyTorchSklearnWrapper` | 多层感知机回归，封装 `fit`/`predict` 接口以便与 Scikit-learn 评估流程对齐。 |
| `MLP优化.py` | `MLPRegressionModel`, `objective`, `decreasing_subtraction`, `plot_param_vs_loss`, `plot_categorical_param_vs_loss` | MLP 超参搜索与参数-损失关系可视化分析。 |
| `RNN.py` | `SimpleRNN` | 基础循环神经网络回归实现（源自早期核素识别实验）。 |
| `循环神经网络.py` | `SimpleRNN`, `decreasing_subtraction` | 引入递减差分预处理的 RNN 能谱回归对照实验。 |
| `transform实现回归.py` | `MLPRegressionModel` | 探索性回归实验脚本（*注：文件顶部注释提及 Transformer 设想，当前保留的实际实现为 `MLPRegressionModel`*）。 |
| `自编码器.py` | `SparseAutoencoder` | **两阶段建模**：先训练稀疏自编码器压缩能谱维度，再加载 checkpoint 提取隐层特征输入下游 `SVR` / `XGBoost` 回归器。 |
| `优化.py` | `MLP`, `PyTorchMLP` | PyTorch MLP 的 Scikit-learn 封装与调优对比。 |
| `寻找最优参数i.py` | `MLP`, `train_and_evaluate` | 针对预处理参数/超参的网格对比评估。 |
| `绘制神经网络图.py` / `网络结构转换.py` | `Conv1DRegressionModel` | 网络结构导出与可视化辅助脚本。 |

### 2. 传统机器学习、集成学习与贝叶斯优化

| 脚本 | 核心类 / 函数 | 技术实现说明 |
| :--- | :--- | :--- |
| `GBDT.py` | `boxcox_transform`, `XGBRegressor`, `shap` | **XGBoost / GBDT 主实验 + SHAP 可解释性分析**（对比 `GradientBoostingRegressor` 与调优后 `XGBRegressor` 参数，并调用 `shap` 输出特征贡献分析）。 |
| `GBDT优化.py` | `boxcox_transform`, `objective` | 使用 **`skopt.gp_minimize`**（50 次高斯过程评估）联合优化 `learning_rate`, `max_depth`, `n_estimators`, `subsample`, `colsample_bytree`。 |
| `SVM.py` | `boxcox_transform`, SVR | 支持向量回归基线建模与评估。 |
| `SVM贝叶斯优化.py` | `boxcox_transform`, `objective` | 使用 **`skopt.gp_minimize`**（50 次评估）对 SVR 超参进行贝叶斯搜索。 |
| `支持向量机参数优化.py` | SVR 调参 | 传统 SVR 网格/参数搜索脚本。 |
| `随机森林回归.py` | `boxcox_transform` | 随机森林回归基线训练与结果绘图。 |
| `随机森林参数优化.py` | `boxcox_transform`, `objective` | 随机森林 / 集成模型超参数优化脚本。 |
| `other_algt.py` | Scikit-learn 对比基线 | 补充回归算法横向对比。 |

### 3. 数据预处理、检验与实验对比

| 脚本 | 核心函数 / 说明 |
| :--- | :--- |
| `pytrchhl.py` | `check_normalization_suitability`：数据归一化适用性统计检验与可视化。 |
| `shuj.py` | `pandas` / `scipy` / `sklearn` 数据清洗与特征统计处理。 |
| `数据读取.py` / `数据拼接.py` | 原始数据加载、特征表拼接合并。 |
| `原始数据集测试.py` / `累加数据集.py` | 对比“原始能谱”与“累加能谱”两类输入表征对 MLP 回归性能的影响。 |
| `绘图.py` | `draw_box`：自定义 Matplotlib 箱线图与实验结果绘图工具。 |

---

## 五、可解释性分析解读说明

1. **SHAP 全局特征重要性与依赖分析**（对应 `GBDT.py`）：
   - **纵轴排序**：按平均绝对 SHAP 值从高到低排列，越靠顶部的特征对预测结果整体影响越大；
   - **横轴位置**：正值表示推高预测输出，负值表示拉低预测输出；
   - **点颜色**：由蓝到红映射特征实际值由低到高；分布越宽说明样本间效应差异越大，集中在一侧说明影响方向稳定。
2. **1D Grad-CAM 激活定位**（对应 `1D_2.py`）：
   - 注册 `hook_last_conv` 钩子记录最后一层 `Conv1d` 的特征图与目标梯度，对光谱通道维度加权求和，直观检查网络是否关注物理意义合理的特征峰区域。

---

## 六、依赖与复现说明

- **主要依赖**：`numpy`、`pandas`、`scipy`、`scikit-learn`、`xgboost`、`torch`、`shap`、`scikit-optimize`（`skopt`）、`bayesian-optimization`（`bayes_opt`）、`matplotlib`。
- **数据说明**：原始 `.xlsx` / `.csv` 数据表及数万张批量生成的 SHAP 单样本图未纳入本公开仓库。复现前请准备格式一致的特征表格并在脚本顶部配置读取路径。
- **参考文献**：建模方法参考了智能机器学习算法回归预测与特征解释领域的相关公开研究（未在公开仓库中重新分发受版权保护的第三方期刊 PDF），详见本地毕业设计资料目录中的文献 *Modelling and prediction of binder content using latest intelligent machine learning algorithms in carbon fiber reinforced asphalt concrete*。
