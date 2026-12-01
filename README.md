# 小项目 2：Iris 分类器可视化（Classifier Visualization）

基于 Matplotlib 与 scikit-learn 完成 Iris 鸢尾花分类器的二维与三维可视化，对比线性分类器（逻辑回归）与非线性集成模型（随机森林）的决策边界与概率结构，并补充两项扩展可视化：保存状态的学习过程离线回放（静态汇总图 + GIF 动画）以及三维决策面/概率体叠加与二维固定切片分析。

> **实验报告**：见 [output/pdf/project2-report.pdf](output/pdf/project2-report.pdf)（LaTeX 源码位于 [report/main.tex](report/main.tex)）。

## 环境与数据

- **实测环境**：Windows 11 (x64) / Python 3.12.10 / NumPy 2.2.6 / Matplotlib 3.11.1 / scikit-learn 1.9.1 / Pillow 12.3.0。
- **数据集与文件路径**：
  - Iris 数据集由 `scikit-learn` 内置函数 `load_iris()` 直接加载（150×4），无需额外下载。
  - 保存的训练状态与准确率日志随仓库提供于 `data/learning_states.npz`（`weights` `[301, 2, 3]`、`biases` `[301, 3]`）与 `data/learning_history.csv`（301 行）；若从课程压缩包 `project2-visualization-student.zip` 恢复，解压后保持二者位于仓库根目录的 `data/` 下即可。
- **评估与拟合协议**：
  - **Task #1（2D 三分类对比）**：使用花瓣长度 $x_3$ 与花瓣宽度 $x_4$（单位 cm），按物种分层 70/30 划分为 105 条训练样本（每类 35 条）和 45 条验证样本（每类 15 条，`random_state=42`）；`StandardScaler` 仅在训练集拟合，并复用于验证集和 $160\times 120$ 合成探针网格。另补充 5 折分层交叉验证（折内独立标准化，无数据泄漏）检验单次划分稳健性。
  - **Task #2 & #3（3D 二分类几何）**：选取全部 100 条非 setosa 样本（50 `versicolor` + 50 `virginica`），按原始厘米单位特征顺序 $(x_2, x_3, x_4)=$（萼片宽、花瓣长、花瓣宽）拟合二元 `LogisticRegression(max_iter=1000)`，其中 `model.classes_ = [1, 2]`。

## 运行与复现

在项目根目录 `project2-visualization-student` 下运行：

```powershell
python -m pip install -r requirements.txt
python main.py --completed
python run_extensions.py
python -m unittest discover -v
```

- `python main.py --completed` 运行原始课程管线并生成全部 6 张核心图（Task #1–#3），若任一必需绘图函数未实现则返回非零退出码；本仓库运行结果为 `Unfinished plotting calls: 0`。
- `python run_extensions.py` 运行 Task #4 的两项扩展、4 模型对比消融实验并输出静态图、GIF 动画及统计指标（`evidence/metrics.json`、`evidence/summary.txt`）。
- `python -m unittest discover -v` 运行 [test_tasks.py](test_tasks.py) 中的 7 项鲁棒性与数值正确性测试（异常形状校验、3D 平面方程残差 `< 1e-12`、反转 `classes_=[2, 1]` 索引对齐、301 轮状态回放误差 `< 1e-15`）。
- 报告编译：进入 `report/` 目录使用 XeLaTeX 编译两次或运行 Tectonic，即可生成 `project2-report.pdf`。

## 代码结构与产出清单

| 文件 / 目录 | 说明 |
| --- | --- |
| `main.py` | 课程提供的数据划分、模型拟合与绘图调度入口（保持原样，未修改接口） |
| `tasks.py` | 绘图实现模块：TODO A `plot_regions`、TODO B `plot_probabilities`、TODO C `plot_boundary_3d`、TODO D `plot_probability_3d`、可选钩子 `draw_frame`，以及 Task #4 扩展函数 `plot_boundary_probability_overlay_3d` 与 `plot_probability_slices_2d` |
| `run_extensions.py` | Task #4 扩展、4 模型对比消融与指标导出脚本（离线回放、GIF、3D 叠加/切片、5 折 CV 并导出 `evidence/`） |
| `test_tasks.py` | 7 项自动化鲁棒性与数值校验单元测试（标准库 `unittest`，无额外依赖） |
| `requirements.txt` | Python 依赖清单 |
| `data/` | 课程随包的 `learning_states.npz` 与 `learning_history.csv` |
| `task-sources/` | 课程原始任务讲义 PDF（`Task-1.pdf` – `Task-4.pdf`） |
| `outputs/` | 全部生成图：6 张核心图 + `ext_learning_replay.png` + `ext_learning_replay.gif` + `ext_3d_overlay_and_slices.png` |
| `evidence/` | 程序导出的统计指标 `metrics.json` 与结果摘要 `summary.txt` |
| `report/` | 深圳大学实验报告 LaTeX 源码 `main.tex` |
| `output/pdf/project2-report.pdf` | 最终编译交付的实验报告 PDF |

## 核心结果与可视化展示

### Task #1：2D 分类器决策区域与类别概率对比

- `LogisticRegression`：训练 **98.1%**（103/105），验证 **91.1%**（41/45，Macro-F1 `0.9107`，Brier `0.1171`），5 折分层交叉验证 **95.3% ± 4.5%**；边界全局平滑线性。
- `RandomForestClassifier`：训练 **99.0%**（104/105），验证 **95.6%**（43/45，Macro-F1 `0.9556`，Brier `0.0707`），5 折分层交叉验证 **96.7% ± 3.0%**；轴对齐分裂在空白角落存在外推伪影。

| Logistic Regression 决策区域 | Random Forest 决策区域 |
| :---: | :---: |
| ![Logistic Regression regions](outputs/logistic_regions.png) | ![Random Forest regions](outputs/forest_regions.png) |

**Logistic Regression 三类概率图（0–1 固定色阶）**

![Logistic Regression probabilities](outputs/logistic_probabilities.png)

**Random Forest 三类概率图（0–1 固定色阶）**

![Random Forest probabilities](outputs/forest_probabilities.png)

### Task #2 & #3：3D 二分类决策平面与概率探针网格

- 拟合平面：$-0.6069\,x_2 + 2.7950\,x_3 + 2.4374\,x_4 - 15.9804 = 0$，即 $x_4 = 0.2490\,x_2 - 1.1467\,x_3 + 6.5563$；在 $(x_2, x_3) = (3.00, 5.00)$ 处 $x_4 = 1.5698\text{ cm}$。
- 100 条样本的样本内拟合准确率为 **97.0%**（97/100，混淆矩阵 `[[48, 2], [1, 49]]`，误判 `#77`, `#83`, `#106`）；补充 5 折分层交叉验证为 **95.0% ± 4.5%**。

| Task #2：3D 线性决策平面 | Task #3：1,815 点 3D 概率探针网格 |
| :---: | :---: |
| ![3D decision boundary](outputs/boundary_3d.png) | ![3D probability probes](outputs/probability_3d.png) |

### Task #4：扩展可视化（离线学习回放 + 3D 叠加与二维切片）

1. **保存状态离线学习回放**：使用训练集 `StandardScaler` 回放 301 个 `(W, b)` 检查点，与 `learning_history.csv` 最大偏差为 `0.00e+00`；验证准确率在第 125–171 轮达到峰值 **95.6%**（43/45），在第 300 轮微降至 **91.1%**（41/45）。

![Saved-state learning replay summary](outputs/ext_learning_replay.png)

![Saved-state learning replay animation](outputs/ext_learning_replay.gif)

2. **3D 决策面/概率体叠加与固定萼片宽切片**：在同一 3D 视图中融合 $P(\text{virginica})=0.5$ 平面、概率探针与 3 个误判红圈，并在 $x_2 \in \{2.4, 3.0, 3.6\}\text{ cm}$ 切片定量展示 $x_2$ 的弱负向倾斜效应（$x_2$ 每增 $0.6\text{ cm}$，$x_3=5.0\text{ cm}$ 处临界花瓣宽仅上移 $0.15\text{ cm}$）。

![3D overlay and 2D slices](outputs/ext_3d_overlay_and_slices.png)
