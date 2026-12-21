# ML & Signal Processing Research Archive

> 个人机器学习、深度学习与生物医学 / 能谱 / 地质多视角信号处理研究代码合集（Monorepo）。仅保留**高完成度源码、自研分析文档与精选可视化结果**，不含大型原始数据集、训练权重及受版权保护的第三方期刊 PDF。

---

## 一、研究版图

```mermaid
mindmap
  root((ML & Signal<br/>Research Archive))
    生物医学信号 (EEG)
      eeg-mi-decoding
        FBMSNet / EEGNet / FBCSP
        Type-1 / Type-2 TSK 模糊层
        SE 注意力 / 域对抗 / Cosine 头
    能谱建模与可解释性
      nuclide-spectrum-ml
        1D-CNN / MLP / RNN / 自编码器
        XGBoost / GBDT / RF / SVR
        贝叶斯优化 (bayes_opt / skopt)
        SHAP + 1D Grad-CAM
      multi-element-spectrum-dl
        GammaSpectrumCNN / MultiLabelMLP
        LSTM 多标签 vs 多分类
    多视角与地质分类
      multiview-lithology-classification
        FBLS 模糊宽学习 + Mean Teacher
        k-NN 相似度图 (construct_W)
        RF / SVM / MLP 基线对照
```

---

## 二、子项目总览

| 子项目 | 研究方向 | 源码规模 | 核心算法 / 类名亮点 | 详细文档 |
| :--- | :--- | :---: | :--- | :---: |
| **[`eeg-mi-decoding/`](eeg-mi-decoding/)** | 脑电运动想象（EEG-MI）解码 | 31 `.py` + 2 份 TSK 分析报告 | `FBMSNet`, `EEGNet`, `Type1/2TSKLayer`, `SEBlock`, `TemporalMix`, `GradReverse`, `CosineHead` | [README](eeg-mi-decoding/README.md) |
| **[`nuclide-spectrum-ml/`](nuclide-spectrum-ml/)** | 石灰石能谱 5 元素含量预测（毕业论文配套） | 28 `.py` + 脱敏论文摘要 + 4 张可视化 | `Conv1DRegressionModel` + `grad_cam`, `SparseAutoencoder`, `SVR`（Ca $R^2$=0.945）, `XGBRegressor` + `SHAP`, `skopt.gp_minimize`, `BayesianOptimization` | [README](nuclide-spectrum-ml/README.md) · [论文摘要](nuclide-spectrum-ml/docs/thesis_summary.md) |
| **[`multi-element-spectrum-dl/`](multi-element-spectrum-dl/)** | 多元素伽马/元素能谱深度学习 | 8 `.py` | `GammaSpectrumCNN`, `MultiLabelMLP`, `LSTMModel`（多标签 BCE vs 多分类 CE） | [README](multi-element-spectrum-dl/README.md) |
| **[`multiview-lithology-classification/`](multiview-lithology-classification/)** | 多视角岩性识别与模糊宽学习 | 4 `.py` | `FBLS_pre`, `update_ema_variables`（Mean Teacher）, `TSLoss`, `construct_W` 相似度图 | [README](multiview-lithology-classification/README.md) |

---

## 三、技术栈与依赖矩阵

| 子项目 | 核心库 |
| :--- | :--- |
| `eeg-mi-decoding/` | `torch`, `mne`, `numpy`, `scipy`, `scikit-learn`, `pandas`, `matplotlib`, `seaborn` |
| `nuclide-spectrum-ml/` | `torch`, `scikit-learn`, `xgboost`, `shap`, `scikit-optimize`, `bayesian-optimization`, `scipy`, `pandas`, `matplotlib` |
| `multi-element-spectrum-dl/` | `torch`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib` |
| `multiview-lithology-classification/` | `torch`, `scikit-learn`, `lightgbm`, `scipy`, `numpy`, `pandas`, `matplotlib`, `seaborn` |

---

## 四、仓库结构

```text
ml-cv-research-archive/
├── README.md                              # 总览与研究地图
├── LICENSE                                # MIT 协议
├── .gitignore                             # 忽略数据集、权重、表格与缓存
├── eeg-mi-decoding/                       # EEG-MI 解码与 TSK 模糊网络研究
│   ├── README.md                          # 详细架构、逐模块表、复盘与文献引用
│   ├── docs/                              # TSK 实现指南与真实数据性能分析报告
│   ├── codes/                             # centralRepo 核心框架 + classify 实验脚本
│   ├── run_tsk_experiments.py / diagnose_tsk.py / check_tsk_results.py
│   └── assets/                            # 网络结构与结果图表（3 张）
├── nuclide-spectrum-ml/                   # 石灰石能谱 5 元素预测（毕业论文配套）
│   ├── README.md                          # 核心结果、流水线、28 脚本详表与可解释性
│   ├── docs/thesis_summary.md             # 脱敏版毕业论文摘要与完整 Table 7 对比
│   ├── *.py                               # 28 个预处理/建模/优化/可解释脚本
│   └── assets/                            # 代表性优化与拟合图（4 张）
├── multi-element-spectrum-dl/             # 多元素能谱 1D-CNN / BP / LSTM 多标签实验
│   ├── README.md                          # 架构对照与 8 脚本说明
│   └── *.py
└── multiview-lithology-classification/    # 多视角模糊宽学习与岩性分类
    ├── README.md                          # FBLS/EMA/构图说明与传统基线调优记录
    └── *.py
```

---

## 五、科学诚实与版权声明

1. **区分参考基准、合成验证与真实结果**：所有模型指标均在子项目 README 中标注来源（论文参考值、合成信号测试或真实数据诊断），不将合成结果等同于真实泛化表现。
2. **不含原始数据与模型权重**：大型 `.mat` / `.xlsx` / `.csv` 数据集、`.pth` 权重及批量生成的 SHAP 散图已排除；复现需自备公开数据集（如 BCIC-IV-2a / OpenBMI）或本地实验表格。
3. **学术文献版权合规**：第三方 IEEE / 期刊论文 PDF 未重新分发，统一在对应子项目 README 中以标准学术引用方式列出。

---

## 六、开源协议

本仓库自研代码采用 [MIT License](LICENSE) 开源；其中 `eeg-mi-decoding/` 中复现与参考的 FBMSNet / EEGNet 基础结构归各自原作者及上游开源项目所有。
