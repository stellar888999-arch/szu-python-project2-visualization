# 小项目 2：Iris 分类器可视化（Classifier Visualization）

基于 Matplotlib 与 scikit-learn 完成 Iris 鸢尾花分类器的二维与三维可视化，对比线性分类器（逻辑回归）与非线性集成模型（随机森林）的决策边界与概率结构，并实现两项自主扩展：保存状态的学习过程回放（静态总结图 + GIF 动画）以及三维决策面/概率体叠加与二维固定切片分析。

> **实验报告**：见 [output/pdf/project2-report.pdf](output/pdf/project2-report.pdf)（LaTeX 源码位于 [report/main.tex](report/main.tex)）。

## 环境与数据

- **实测环境**：Windows 11 (x64) / Python 3.12.10 / NumPy 2.2.6 / Matplotlib 3.11.1 / scikit-learn 1.9.1 / Pillow 12.3.0。
- **数据集**：
  - Iris 数据集由 `scikit-learn` 内置函数 `load_iris()` 直接加载，无需额外下载。
  - 保存的训练状态与准确率日志随仓库提供：`data/learning_states.npz`（301 轮的权重 `weights` `[301, 2, 3]` 与偏置 `biases` `[301, 3]`）与 `data/learning_history.csv`（301 轮的训练/验证准确率）。
- **评估与拟合协议**：
  - **Task #1（2D 三分类对比）**：使用花瓣长度 $x_3$ 与花瓣宽度 $x_4$（单位 cm），按物种分层 70/30 划分为 105 条训练样本（每类 35 条）和 45 条验证样本（每类 15 条，`random_state=42`）；`StandardScaler` 仅在训练集拟合，并复用于验证集和 $160\times 120$ 合成探针网格。
  - **Task #2 & #3（3D 二分类几何）**：选取全部 100 条非 setosa 样本（50 `versicolor` + 50 `virginica`），按原始厘米单位特征顺序 $(x_2, x_3, x_4)=$（萼片宽、花瓣长、花瓣宽）拟合二元 `LogisticRegression(max_iter=1000)`，其中 `model.classes_ = [1, 2]`。

## 运行与复现

在项目根目录 `project2-visualization-student` 下运行：

```powershell
python -m pip install -r requirements.txt
python main.py --completed
python run_extensions.py
```

- `python main.py --completed` 运行原始课程管线并生成全部 6 张核心图（Task #1–#3），若任一必需绘图函数未实现则返回非零退出码；本仓库运行结果为 `Unfinished plotting calls: 0`。
- `python run_extensions.py` 运行 Task #4 的两项扩展并输出静态图、GIF 动画及机器核验指标（`evidence/metrics.json`、`evidence/summary.txt`）。
- 报告编译：进入 `report/` 目录使用 XeLaTeX 编译两次或运行 Tectonic，即可生成 `project2-report.pdf`。

## 代码结构与产出清单

| 文件 / 目录 | 说明 |
| --- | --- |
| `main.py` | 课程提供的数据划分、模型拟合与绘图调度入口（保持原样，未修改接口） |
| `tasks.py` | 本人实现的全部绘图函数：TODO A `plot_regions`、TODO B `plot_probabilities`、TODO C `plot_boundary_3d`、TODO D `plot_probability_3d`、可选钩子 `draw_frame`，以及 Task #4 扩展函数 `plot_boundary_probability_overlay_3d` 与 `plot_probability_slices_2d` |
| `run_extensions.py` | Task #4 扩展与指标核验脚本（不重训回放保存状态、生成 GIF 与 3D 叠加/切片图、导出 `evidence/`） |
| `requirements.txt` | Python 依赖清单 |
| `data/` | 课程随包的 `learning_states.npz` 与 `learning_history.csv` |
| `task-sources/` | 课程原始任务讲义 PDF（`Task-1.pdf` – `Task-4.pdf`） |
| `outputs/` | 全部生成图：6 张核心图 + `ext_learning_replay.png` + `ext_learning_replay.gif` + `ext_3d_overlay_and_slices.png` |
| `evidence/` | 程序自动导出的精确统计指标 `metrics.json` 与核验摘要 `summary.txt` |
| `report/` | 深圳大学实验报告 LaTeX 源码 `main.tex` |
| `output/pdf/project2-report.pdf` | 最终编译交付的实验报告 PDF |

## 核心结果摘要

1. **Task #1（2D 分类器对比）**：
   - `LogisticRegression`：训练准确率 **98.1%**（103/105），验证准确率 **91.1%**（41/45），4 处验证错误均位于 `versicolor`/`virginica` 重叠带（`#77`, `#106`, `#133`, `#134`）；边界全局平滑线性。
   - `RandomForestClassifier`：训练准确率 **99.0%**（104/105），验证准确率 **95.6%**（43/45），仅误判 `#77` 与 `#106`；但轴对齐划分在无观测样本的空白角落产生明显外推伪影。
2. **Task #2 & #3（3D 二分类边界与概率体）**：
   - 拟合平面方程为 $-0.6069\,x_2 + 2.7950\,x_3 + 2.4374\,x_4 - 15.9804 = 0$，即 $x_4 = 0.2490\,x_2 - 1.1467\,x_3 + 6.5563$；在 $(x_2, x_3) = (3.00, 5.00)$ 处 $x_4 = 1.5698\text{ cm}$。
   - 100 条样本的样本内拟合准确率为 **97.0%**（97/100，误判 `#77`, `#83`, `#106`）；1815 个 3D 探针清晰展示了垂直于平面的概率梯度过渡。
3. **Task #4（两项自主扩展）**：
   - **保存状态学习回放**：使用训练集 `StandardScaler` 离线回放 301 个 `(W, b)` 检查点，与 `learning_history.csv` 最大偏差为 `0.00e+00`；揭示验证准确率在第 125–171 轮达到峰值 **95.6%**（43/45），而在第 300 轮轻微回落至 **91.1%**（41/45）。同步导出 32 帧动画 `outputs/ext_learning_replay.gif`。
   - **3D 叠加与二维固定切片**：在同一 3D 视图中融合 $P(\text{virginica})=0.5$ 平面、概率探针与 3 个误判样本，并在 $x_2 \in \{2.4, 3.0, 3.6\}\text{ cm}$ 切片定量证明萼片宽对决策面仅有轻微负向倾斜作用（$x_2$ 每增加 $0.6\text{ cm}$，$x_3=5.0\text{ cm}$ 处临界花瓣宽仅上移 $0.15\text{ cm}$）。

![Saved-state learning replay animation](outputs/ext_learning_replay.gif)
