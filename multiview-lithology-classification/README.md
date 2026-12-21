# Multiview Lithology Classification & Fuzzy Broad Learning

> 融合 **传统机器学习超参基线（岩性表格数据 `35-6.xlsx`）**、**流形近邻相似度图构建（`construct_W`）** 与 **模糊宽学习 + Mean Teacher 半监督多视角学习（FBLS + EMA）** 的综合分类实验目录。

---

## 一、技术模块与数据流

```mermaid
flowchart LR
    subgraph MV["多视角模糊宽学习与半监督分支 (multiview.py)"]
        V1["多视角特征输入<br/>(示例: handwritten_6views.mat)"] --> FBLS["FBLS_pre()<br/>compute_firing_level<br/>apply_firing_level_o"]
        FBLS --> NN1["myDataset + NN<br/>(PyTorch 多视角分类)"]
        NN1 --> EMA["Mean Teacher 一致性<br/>update_ema_variables<br/>softmax_mse_loss / TSLoss"]
    end

    subgraph LITH["岩性表格分类与基线对照 (main.py / ccc.py)"]
        XLS["岩性特征表<br/>(35-6.xlsx)"] --> SK["RandomForest / MLP / SVM<br/>GaussianNB / LightGBM 对照"]
        XLS --> PT["model1 / model2 / model3<br/>(ccc.py PyTorch 原型对比)"]
    end

    GRAPH["nn.py: construct_W()<br/>k-NN 欧氏/余弦相似度图"] -. 图正则/邻接矩阵支撑 .-> MV
```

---

## 二、全部 4 个模块逐文件详表

| 脚本 | 行数 | 核心类 / 函数 | 技术细节说明 |
| :--- | :---: | :--- | :--- |
| `multiview.py` | 370 | `compute_firing_level`, `apply_firing_level_o`, `normalize`, `FBLS_pre`, `update_ema_variables`, `softmax_mse_loss`, `myDataset`, `NN`, `TSLoss` | **核心前沿实验**：实现模糊规则触发度计算与一阶 TSK 输出映射（FBLS 宽学习预处理），结合教师-学生 EMA 参数滑动更新与一致性均方损失（`TSLoss`）。默认实验脚本引用 6 视角 10 分类测试集 `handwritten_6views.mat`（`lr=0.001`）。 |
| `nn.py` | 343 | `construct_W(X, **kwargs)` | 经典流形学习邻接相似度矩阵构建工具：支持有监督（同类/异类 `k` 近邻）与无监督欧氏距离、余弦距离图构建。 |
| `main.py` | 253 | `print_hi`, `RandomForestClassifier`, `MLPClassifier` | 面向 `35-6.xlsx` 岩性数据的传统分类实验：含 `MLPClassifier`（`adam`）学习率 `[0.00101, 0.0101, 0.101]` 与迭代轮次 `[100~500]` 扫参及可视化，并保留 LightGBM 调试记录。 |
| `ccc.py` | 140 | `model1`, `model2`, `model3` | 面向 `35-6.xlsx` 的 3 组 PyTorch 神经网络结构对照（如 `model1`: `Linear(1→10→100→10→1)`）与绘图验证。 |

---

## 三、传统机器学习基线超参记录（源自本地实验记录 `算法参数.docx`）

| 分类器 | 关键参数策略 | 历史记录最优值 |
| :--- | :--- | :--- |
| **GaussianNB** | 先验概率 `priors` 按训练集类频次自动估计 | 默认参数 |
| **Random Forest** | 交叉验证枚举 `n_estimators` 范围 `1 ~ 200` | `n_estimators = 131` |
| **SVM（RBF 核）** | 网格搜索惩罚系数 `C` 与核参数 `gamma` | `C = 3.0`, `gamma = 0.1` |

---

## 四、依赖与复现说明

- **依赖库**：`torch`、`numpy`、`scipy`、`pandas`、`scikit-learn`、`lightgbm`、`matplotlib`、`seaborn`（部分辅助实验引用 `tensorflow`）。
- **数据说明**：原始 `35-6.xlsx` 与 `handwritten_6views.mat` 未随本公开仓库分发；运行前请在脚本同级目录放置对应数据文件。
- **语法状态**：全部 4 个 `.py` 文件已通过 Python `ast.parse` 语法校验（`0 errors`）。
