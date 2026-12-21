# EEG Motor Imagery Decoding（FBMSNet / EEGNet / TSK-Fuzzy）

> 基于 **PyTorch** 的脑电运动想象（EEG Motor Imagery, EEG-MI）分类解码对比与改进实验仓库。以 **BCI Competition IV 2a**（22 通道、4 分类：左手 / 右手 / 双脚 / 舌头）和 **OpenBMI**（Korea 数据集）为研究对象，在复现 **FBMSNet** 与 **EEGNet** 基线的基础上，系统探索将 **Type-1 / Type-2 Takagi-Sugeno-Kang（TSK）模糊推理层** 及注意力/域对抗组件融入深度脑电解码网络的可行性。

---

## 一、整体架构与数据流

```mermaid
flowchart LR
    RAW["原始 EEG 数据<br/>(.gdf / .mat)"] --> PARSE["saveData.py<br/>(MNE 解析与多视角构建)"]
    PARSE --> FB["transforms.py<br/>(9 频段滤波器组<br/>filterBank / filterBankFIR)"]
    FB --> DS["eegDataset.py + samplers.py<br/>(ClassBalancedSampler)"]
    DS --> BACK["主干特征提取<br/>(FBMSNet / EEGNet / TSKCNN<br/>TSKTransformer / SEBlock / TemporalMix)"]
    BACK --> HEAD["分类与正则头<br/>(线性头 / CosineHead<br/>Type1TSKLayer / Type2TSKLayer)"]
    HEAD --> TRAIN["baseModel.py<br/>(CenterLoss + GradReverse<br/>早停准则 stopCriteria.py)"]
    TRAIN --> EVAL["CV / Hold-Out 评估与诊断<br/>(run_tsk_experiments.py<br/>diagnose_tsk.py / check_tsk_results.py)"]
```

---

## 二、结构与实验结果预览

| FBMSNet 网络结构示意 | 对比实验结果 | Hold-Out 评估结果 |
| :---: | :---: | :---: |
| ![FBMSNet](assets/FBMSNet.png) | ![Results](assets/results.png) | ![Hold-Out](assets/ho_result.png) |

---

## 三、核心代码逐模块说明

### 1. 基础框架与网络组件（`codes/centralRepo/`）

| 文件 | 行数 | 核心类 / 函数 | 职责说明 |
| :--- | :---: | :--- | :--- |
| `baseModel.py` | 1,033 | `baseModel`（`train`, `_calibrate_batchnorm`, `_trainOE`, `get_lambda`） | 统一训练/验证/测试循环、BatchNorm 校准、多指标日志、混淆矩阵及可视化绘图。 |
| `networks.py` | 425 | `Conv2dWithConstraint`, `LinearWithConstraint`, `VarLayer`, `LogVarLayer`, `swish`, `conv2d_same` | FBMSNet 核心组件：带范数约束的卷积/全连接层、时间方差/对数方差池化及静态 same padding。 |
| `eegnet_networks.py` | 191 | `EEGNet`, `EEGNet_Original` | 紧凑型脑电卷积基线网络（支持动态推断卷积输出维度）。 |
| `tsk_fuzzy_networks.py` | 468 | `Type1TSKLayer`, `Type2TSKLayer`, `TSKCNN`, `TSKFBMSNet`, `TSKTransformer`, `get_tsk_network` | 一型/二型 TSK 模糊推理层及三类模糊融合网络架构与统一工厂入口。 |
| `tsk_fuzzy_networks_optimized.py` | 450 | `SEBlock`, `TemporalMix`, `GradReverse`, `CosineHead`, `get_norm` | 改进组件库：通道 Squeeze-and-Excitation 注意力、时序门控混合、梯度反转层（域对抗）、余弦分类头与可配置归一化（如 GroupNorm）。 |
| `saveData.py` | 562 | `parseBci42aDataset`, `parseKoreaDataset`, `matToPython`, `pythonToMultiviewPython`, `fetchData` | 基于 MNE 的 BCIC-IV-2a / OpenBMI 原始文件解析与多频段多视角数据转换。 |
| `transforms.py` | 398 | `Compose`, `SelectTimeRange`, `filterBank`, `filterBankFIR`, `ChangeSampleClass` | EEG 时域裁剪、标签映射与多频段带通滤波器组变换。 |
| `samplers.py` | 215 | `ClassBalancedSampler`, `InterleaveWithReplacementSampler`, `RandomSampler` | 类别均衡采样与交错重采样器，缓解训练分布偏斜。 |
| `eegDataset.py` | 209 | `eegDataset`（`createPartialDataset`, `combineDataset`） | PyTorch 脑电 Dataset 封装，支持子集切分与跨被试合并。 |
| `CenterLoss.py` | 48 | `CenterLoss`, `CenterlossFunc` | 中心损失，约束同类特征紧凑度。 |
| `stopCriteria.py` | 113 | `composeStopCriteria`, `And`, `Or`, `MaxEpoch`, `NoDecrease` | 可组合早停条件（支持验证集误差连续多轮不下降或达到最大轮次）。 |
| `testFilterDiff.py` | 104 | `bandpassFilter` | 带通滤波差异检验与响应可视化工具。 |

### 2. 实验入口与经典基线（`codes/classify/` 与根目录）

| 文件 | 作用说明 |
| :--- | :--- |
| `BCIC-IV-2a_fbcsp.py` / `OpenBMI_fbcsp.py` | 传统信号处理基线：**FBCSP + MIBIF 特征选择 + 分类器**（`LoadBCIC`、`CSP`、`FeatureSelect`、`Classifier`）。 |
| `cv.py` / `ho.py` | FBMSNet 的交叉验证（CV）与留出法（Hold-Out）实验入口（含 `codes/cvFiles/` 被试划分索引）。 |
| `eegnet_cv.py` / `eegnet_ho.py` | EEGNet 基线的 CV / HO 实验入口。 |
| `tsk_cv.py` / `tsk_ho.py` | 基础版 TSK 模糊网络 CV / HO 训练脚本。 |
| `tsk_cv_optimized.py` / `tsk_ho_optimized.py` | 融合 SE 注意力、GroupNorm、门控时序混合与余弦退火调度的优化版 TSK 实验脚本。 |
| `tsk_cv_real.py` / `tsk_ho_real.py` | 面向真实 BCIC-IV-2a 数据的 TSK 验证脚本。 |
| `tsk_final_test.py` / `test_tsk_networks.py` / `tsk_networks.py` | 网络前向维度冒烟测试、最终对照验证及独立 TSK 网络定义。 |
| `best_config_tskeegnet.json` | 典型优化配置快照（`TSKEEGNet`: `nChan=22, nTime=1000, nClass=4, F1=16, F2=128, D=2, dropoutP=0.4, norm_type="gn", num_rules=4, fuzzy_type=2, membership_dim=96, membership_tau=1.2, use_temporal_mix=true, mix_mode="gate"`；`AdamW lr=1e-3, weight_decay=0.005`, `CosineAnnealingWarmRestarts`）。 |
| `run_tsk_experiments.py` / `diagnose_tsk.py` / `check_tsk_results.py` | 根目录实验编排、诊断排查与结果汇总解析脚本。 |

---

## 四、实验结果与科学复盘（严区分合成验证与真实数据）

> 以下结果严格区分「参考论文基线」与「本仓库真实数据诊断」，详见 [TSK 实现指南](docs/TSK_Implementation_Guide.md) 与 [TSK 真实数据性能分析报告](docs/TSK_RealData_Analysis.md)。

| 模型 / 口径 | 数据来源 | 准确率 | 说明与解读 |
| :--- | :--- | :---: | :--- |
| **FBMSNet（论文参考基准）** | BCI-IV-2a CV | **83.83% ± 8.47%** | 原论文报告参考目标，非本仓库实测 |
| **FBMSNet（论文参考基准）** | BCI-IV-2a HO | **79.17% ± 11.13%** | 原论文报告参考目标，非本仓库实测 |
| **TSKCNN（初版真实数据测试）** | 真实 EEG 数据 | **25.29%**（45,412 参数） | 接近 4 分类随机基线（25%），暴露模糊隶属度退化与特征匹配差距 |
| **TSKFBMSNet（初版真实数据测试）** | 真实 EEG 数据 | **24.14%**（40,724 参数） | 同上，直接促使后续引入 GroupNorm、SEBlock、TemporalMix 与温度系数 `membership_tau` |
| **TSKTransformer（初版真实数据测试）** | 真实 EEG 数据 | **24.14%**（532,884 参数） | 小样本跨被试下参数量过大易过拟合/难收敛 |

**核心经验总结**：初版 TSK 模型在人为构造的多频段合成测试信号上可轻松收敛，但在真实 BCI-IV-2a 低信噪比 EEG 数据上出现显著退化（接近随机猜测）。这一诚实诊断推动了 `tsk_fuzzy_networks_optimized.py` 与 `best_config_tskeegnet.json` 的架构重构（GroupNorm 替代弱 BatchNorm、门控时序混合、隶属度温度缩放与余弦退火重启）。

---

## 五、环境依赖与运行方式

1. **参考环境**：见 [env.txt](env.txt)（注：为历史实验快照，核心依赖包括 `torch`、`numpy`、`scipy`、`scikit-learn`、`mne`、`pandas`、`matplotlib`、`seaborn`）。
2. **数据准备**：自行下载 **BCI Competition IV 2a** 或 **OpenBMI** 数据集，放入本地 `data/` 目录并使用 `codes/centralRepo/saveData.py` 转换为多视角格式。
3. **常用命令**：

```bash
# 网络前向形状与组件冒烟检查
python codes/classify/test_tsk_networks.py

# 运行 TSK 实验编排与诊断
python run_tsk_experiments.py
python diagnose_tsk.py
python check_tsk_results.py

# 运行 FBMSNet / EEGNet / 优化版 TSK 交叉验证与留出法
python codes/classify/cv.py
python codes/classify/ho.py
python codes/classify/tsk_cv_optimized.py
```

---

## 六、延伸文档与参考文献

### 项目内文档
- [TSK 模糊系统实现指南](docs/TSK_Implementation_Guide.md)
- [TSK 真实数据性能分析报告](docs/TSK_RealData_Analysis.md)

### 参考文献（不含受版权保护的第三方论文 PDF）
1. K. Liu, M. Yang, Z. Yu, G. Wang, and W. Wu, *"FBMSNet: A Filter-Bank Multi-Scale Convolutional Neural Network for EEG-Based Motor Imagery Decoding,"* **IEEE Transactions on Biomedical Engineering (TBE)**, 2023.
2. V. J. Lawhern, A. J. Solon, N. R. Waytowich, S. M. Gordon, C. P. Hung, and B. J. Lance, *"EEGNet: A Compact Convolutional Neural Network for EEG-based Brain–Computer Interfaces,"* **Journal of Neural Engineering**, 2018.
3. *"MSVTNet: Multi-Scale Vision Transformer Neural Network for EEG-Based Motor Imagery Decoding,"* **IEEE Journal of Biomedical and Health Informatics (JBHI)**, 2024.
4. *"MFRC-Net: Multi-Scale Feature Residual Convolutional Neural Network for Motor Imagery Decoding,"* **IEEE Journal of Biomedical and Health Informatics (JBHI)**, 2025.
