# ML & Signal Processing Research Archive

> 个人机器学习、深度学习与生物医学/光谱信号处理实验代码归档合集（Monorepo）。仅保留**纯净算法源码、实验脚本与少量代表性可视化结果**，不含大型原始数据集、训练权重或第三方论文 PDF。

---

## 一、子项目导航

| 子项目 | 研究方向 | 核心方法与技术栈 | 详情 |
| :--- | :--- | :--- | :--- |
| **[`eeg-mi-decoding/`](eeg-mi-decoding/)** | 脑电运动想象（EEG-MI）分类解码 | **PyTorch** · FBMSNet / EEGNet / TSK 模糊神经网络对比、交叉验证与诊断脚本 | [查看 README](eeg-mi-decoding/README.md) |
| **[`nuclide-spectrum-ml/`](nuclide-spectrum-ml/)** | 核素能谱识别与多模型回归/可解释性分析 | **PyTorch / Scikit-learn / XGBoost / SHAP** · 1D-CNN、MLP、RNN、Transformer 回归、自编码器、GBDT/RF/SVM + 贝叶斯优化与 SHAP 解释 | [查看 README](nuclide-spectrum-ml/README.md) |

---

## 二、仓库结构

```text
ml-cv-research-archive/
├── README.md                   # 总览导航
├── LICENSE                     # MIT 协议
├── .gitignore                  # 忽略数据集、权重、表格与缓存
├── eeg-mi-decoding/            # 脑电运动想象解码对比实验
│   ├── README.md
│   ├── codes/                  # centralRepo（网络/损失/采样）与 classify（CV/HO 实验）
│   ├── run_tsk_experiments.py  # TSK 模糊网络实验入口
│   ├── diagnose_tsk.py         # TSK 诊断脚本
│   ├── check_tsk_results.py    # 结果汇总核查
│   ├── env.txt                 # 参考环境依赖
│   └── assets/                 # 网络结构与实验结果图
└── nuclide-spectrum-ml/        # 多模型核素光谱分析与 SHAP 可解释性实验
    ├── README.md
    ├── *.py                    # 29 个建模、超参优化、预处理与可视化脚本
    └── assets/                 # 代表性优化与模型拟合图（4 张）
```

---

## 三、复现说明与免责声明

1. **数据集未随仓库分发**：请分别按各子项目 README 准备公开 EEG-MI 数据集（如 BCIC-IV-2a / OpenBMI）或本地光谱数据表格后运行。
2. **模型权重未随仓库分发**：大型 `.pth` / `.pt` 权重已按规范排除，源码可直接用于重新训练与对比实验。
3. **代码定位**：本仓库归档的是科研探索与毕业设计阶段源码（非生产级 Python 包），部分历史脚本可能需要按本地数据路径微调输入参数。

---

## 四、开源协议

本仓库自研代码采用 [MIT License](LICENSE) 开源；其中 `eeg-mi-decoding/` 中引用的 FBMSNet / EEGNet 基础结构归各自原论文作者与上游开源仓库版权所有。
