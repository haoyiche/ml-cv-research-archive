# EEG Motor Imagery Decoding（FBMSNet / EEGNet / TSK-Fuzzy）

> 基于 **PyTorch** 的脑电信号运动想象（EEG Motor Imagery）分类解码对比实验工程，涵盖 **FBMSNet**、**EEGNet** 与自研改进的 **TSK 模糊神经网络（TSK-CNN）** 交叉验证（CV）、留出法（Hold-Out）评估与诊断分析。

---

## 一、实验结构与结果预览

| FBMSNet 结构示意 | 对比实验结果 | Hold-Out 评估结果 |
| :---: | :---: | :---: |
| ![FBMSNet](assets/FBMSNet.png) | ![Results](assets/results.png) | ![Hold-Out](assets/ho_result.png) |

---

## 二、核心模块

- **`codes/centralRepo/`**：模型与训练基础设施
  - `networks.py`（FBMSNet）、`eegnet_networks.py`（EEGNet）
  - `tsk_fuzzy_networks.py` / `tsk_fuzzy_networks_optimized.py`（TSK 模糊神经网络与优化版）
  - `baseModel.py`、`CenterLoss.py`、`eegDataset.py`、`samplers.py`、`transforms.py`、`stopCriteria.py`、`saveData.py`
- **`codes/classify/`**：数据集预处理与实验入口
  - `BCIC-IV-2a_fbcsp.py`、`OpenBMI_fbcsp.py`
  - `cv.py`、`ho.py`、`eegnet_cv.py`、`eegnet_ho.py`
  - `tsk_cv.py`、`tsk_cv_optimized.py`、`tsk_cv_real.py`、`test_tsk_networks.py`
  - `best_config_tskeegnet.json`
- **根目录实验与诊断脚本**：
  - `run_tsk_experiments.py`：TSK 模糊网络实验编排入口
  - `diagnose_tsk.py`：模型训练与预测诊断
  - `check_tsk_results.py`：结果统计校验

---

## 三、快速开始

1. 参考 `env.txt` 安装 Python / PyTorch 及科学计算依赖；
2. 自行下载 **BCI Competition IV 2a** 或 **OpenBMI** 数据集至本地 `data/` 目录；
3. 运行 `codes/classify/test_tsk_networks.py` 或 `run_tsk_experiments.py` 验证模型前向与实验流程。

---

## 四、说明与致谢

- 本子目录已剔除原始脑电数据（`data/`）、大型输出与 `.pth` 权重文件、第三方论文 PDF 及上游压缩包。
- FBMSNet / EEGNet 架构灵感与基础定义参考对应学术论文及其公开实现；TSK 模糊网络适配、对比与诊断脚本用于个人科研实验归档。
