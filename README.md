# 小项目 2：Iris 分类器可视化

用 Matplotlib 和 scikit-learn 绘制 Iris 鸢尾花分类器的二维与三维预测结果，比较逻辑回归与随机森林的决策区域和类别概率，并补充两项扩展：离线回放保存的训练状态（汇总图和 GIF 动画），以及三维决策面/概率探针叠加与固定萼片宽切片。

实验报告位于 [output/pdf/project2-report.pdf](output/pdf/project2-report.pdf)，LaTeX 源码见 [report/main.tex](report/main.tex)。

课程任务讲义见 [Task 1](task-sources/Task-1.pdf)、[Task 2](task-sources/Task-2.pdf)、[Task 3](task-sources/Task-3.pdf) 与 [Task 4](task-sources/Task-4.pdf)。实验数值见 [结果摘要](evidence/summary.txt) 和 [完整指标](evidence/metrics.json)。

## 环境与数据

实测运行环境为 Windows 11 (x64)、Python 3.12.10、NumPy 2.2.6、Matplotlib 3.11.1、scikit-learn 1.9.1 和 Pillow 12.3.0。

- Iris 数据集由 `scikit-learn` 内置的 `load_iris()` 直接加载（150×4），不需要额外下载。
- 训练状态与历史日志随仓库保存在 `data/learning_states.npz`（`weights` 形状 `(301, 2, 3)`、`biases` 形状 `(301, 3)`）和 `data/learning_history.csv`（301 行）。如果从课程压缩包 `project2-visualization-student.zip` 恢复，解压后保持二者位于根目录的 `data/` 下即可。
- Task #1（2D 三分类）使用花瓣长度 $x_3$ 和花瓣宽度 $x_4$（单位 cm），按物种分层 70/30 划分为 105 条训练集和 45 条验证集（`random_state=42`）。`StandardScaler` 只在训练集拟合，再复用于验证集和 $160\times 120$ 网格探针；另补算了一组折内独立标准化的 5 折分层交叉验证。
- Task #2 和 Task #3（3D 二分类）取全部 100 条非 setosa 样本（50 `versicolor`、50 `virginica`），按原始厘米顺序 $(x_2, x_3, x_4)$（萼片宽、花瓣长、花瓣宽）拟合二元 `LogisticRegression(max_iter=1000)`，其中 `model.classes_ = [1, 2]`。

## 运行与复现

### Windows x64 离线运行

在已有 64 位 Python 3.12 的 Windows 电脑上，下载仓库 ZIP 并解压，在项目根目录运行以下命令。

```powershell
python run_offline.py
```

脚本在 `tmp/offline-venv/` 创建独立环境，从 `vendor/wheels/` 安装随仓库提供的依赖，运行 Task 1–4 和 8 项测试。图和指标写入 `tmp/reproduction/`。软件版本记录在 [离线依赖清单](vendor/windows-cp312.txt)，许可证随各安装包提供。

### 手动运行

其他平台可用对应的 Python 和 pip 从 `requirements.txt` 安装依赖。以下是 Windows PowerShell 中的手动运行方式。

```powershell
git clone https://github.com/stellar888999-arch/szu-python-project2-visualization.git
cd szu-python-project2-visualization
python -m venv .venv
$projectPython = '.\.venv\Scripts\python.exe'
& $projectPython -m pip install -r requirements.txt
& $projectPython main.py --completed
& $projectPython run_extensions.py
& $projectPython -m unittest discover -v
```

- `python main.py --completed` 运行课程管线并生成全部 6 张核心图（Task #1 至 #3）；实测退出码为 `0`，输出 `Unfinished plotting calls: 0`。
- `python run_extensions.py` 运行 Task #4 的两项扩展和四模型对比消融实验，输出静态图、GIF 动画及统计指标（`evidence/metrics.json`、`evidence/summary.txt`）。
- `python -m unittest discover -v` 运行 [test_tasks.py](test_tasks.py) 中的 8 项测试，检查异常形状报错、3D 平面方程残差（`< 1e-12`）、近垂直平面（$w_4\approx 0$）按最大系数轴求解、反转 `classes_=[2, 1]` 时的概率列对齐，以及 301 轮状态回放与 CSV 的误差（`< 1e-15`）。

### 核对实验输出

运行离线命令后，可在项目根目录比较生成指标与仓库附带的指标。以下命令输出 `True` 时，两份 JSON 的数值和结构一致。手动运行时，如需把结果也写入 `tmp/reproduction/`，可向 `main.py` 和 `run_extensions.py` 传入 `--out tmp/reproduction/outputs`，并向 `run_extensions.py` 传入 `--evidence tmp/reproduction/evidence`。

```powershell
@'
import json
from pathlib import Path

recorded = json.loads(Path("evidence/metrics.json").read_text(encoding="utf-8"))
reproduced = json.loads(Path("tmp/reproduction/evidence/metrics.json").read_text(encoding="utf-8"))
print(recorded == reproduced)
'@ | python -
```

如需按实测版本安装，可在新虚拟环境中用下面的命令代替默认安装命令。SciPy 是 scikit-learn 的传递依赖，此处一并列出实测版本。

```powershell
& $projectPython -m pip install numpy==2.2.6 matplotlib==3.11.1 scikit-learn==1.9.1 Pillow==12.3.0 scipy==1.18.0
& $projectPython -m pip check
```

### 编译实验报告

用仓库附带的 `outputs/` 图片即可编译报告。若要编入最新生成的图片，先按默认路径运行两条绘图命令。报告使用 `Noto Serif CJK SC`，缺少该字体时使用 `SimSun`（宋体）。安装 Tectonic 后，从项目根目录执行以下命令，生成 `report/build/main.pdf`。

```powershell
Push-Location report
New-Item -ItemType Directory -Force build | Out-Null
tectonic --outdir build main.tex
Pop-Location
```

使用装有 `xeCJK` 等宏包的 XeLaTeX 环境时，将上面的 `tectonic` 命令替换为 `xelatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex`，连续执行两次。

## 文件结构

| 文件 / 目录 | 说明 |
| --- | --- |
| `main.py` | 课程提供的数据划分、模型拟合与绘图调度入口（保持原样，未修改） |
| `tasks.py` | 绘图函数模块：TODO A `plot_regions`、TODO B `plot_probabilities`、TODO C `plot_boundary_3d`、TODO D `plot_probability_3d`、可选钩子 `draw_frame`，以及 `plot_boundary_probability_overlay_3d` 和 `plot_probability_slices_2d` |
| `run_extensions.py` | Task #4 扩展、四模型消融与指标导出脚本（生成回放图、GIF、3D 叠加切片图、5 折 CV 及 `evidence/`） |
| `test_tasks.py` | 8 项鲁棒性与数值校验测试，使用标准库 `unittest` 作为测试框架 |
| `requirements.txt` | Python 依赖清单 |
| `run_offline.py`、`vendor/` | Windows x64、Python 3.12 的离线启动脚本、依赖清单和安装包 |
| `data/` | 课程随包的 `learning_states.npz` 与 `learning_history.csv` |
| `task-sources/` | 课程原始任务讲义 PDF（`Task-1.pdf` 至 `Task-4.pdf`） |
| `outputs/` | 全部生成图：6 张核心图 + `ext_learning_replay.png` + `ext_learning_replay.gif` + `ext_3d_overlay_and_slices.png` |
| `evidence/` | 导出的指标文件 `metrics.json` 与摘要 `summary.txt` |
| `report/` | 深圳大学实验报告 LaTeX 源码 `main.tex` |
| `output/pdf/project2-report.pdf` | 编译好的实验报告 PDF |

### 任务与输出文件

| 任务 | 实现 | 结果文件 |
| --- | --- | --- |
| 1 | `plot_regions` 绘制决策区域，`plot_probabilities` 绘制各类别概率 | [逻辑回归区域](outputs/logistic_regions.png)、[随机森林区域](outputs/forest_regions.png)、[逻辑回归概率](outputs/logistic_probabilities.png)、[随机森林概率](outputs/forest_probabilities.png) |
| 2 | `plot_boundary_3d` 绘制二分类决策平面及样本 | [三维决策平面](outputs/boundary_3d.png) |
| 3 | `plot_probability_3d` 绘制合成网格上预测为 `virginica` 的概率 | [三维概率探针](outputs/probability_3d.png) |
| 4 | `draw_frame` 绘制回放帧，`run_extensions.py` 组织回放、三维叠加、固定萼片宽切片和四模型对比 | [回放汇总](outputs/ext_learning_replay.png)、[32 帧动画](outputs/ext_learning_replay.gif)、[三维叠加与切片](outputs/ext_3d_overlay_and_slices.png)、[完整指标](evidence/metrics.json) |

通过 `git log --oneline --reverse` 可查看从课程起始代码到各项绘图实现、扩展、测试和报告的提交记录。

## 主要结果与图像

### Task #1：2D 决策区域与三类概率

- `LogisticRegression`：训练 98.1%（103/105），验证 91.1%（41/45，Macro-F1 `0.9107`，Brier `0.1171`），5 折交叉验证 95.3% ± 4.5%，边界为全局直线。
- `RandomForestClassifier`：训练 99.0%（104/105），验证 95.6%（43/45，Macro-F1 `0.9556`，Brier `0.0707`），5 折交叉验证 96.7% ± 3.0%；在无观测样本覆盖的右下角区域（$x_3>5.0$ cm 且 $x_4<0.7$ cm，1,815 个探针）将全部探针预测为 `setosa`（100.0%），限制树深 `max_depth=3` 后这一外推行为仍然存在。

这里的二维外推探针没有真实标签，用来比较模型在缺少样本覆盖区域的预测倾向。同一区域内，逻辑回归与 RBF SVM 预测为 `setosa` 的比例均为 0%。

| Logistic Regression 决策区域 | Random Forest 决策区域 |
| :---: | :---: |
| ![Logistic Regression regions](outputs/logistic_regions.png) | ![Random Forest regions](outputs/forest_regions.png) |

Logistic Regression 三类概率图（0 到 1 固定色阶）：

![Logistic Regression probabilities](outputs/logistic_probabilities.png)

Random Forest 三类概率图（0 到 1 固定色阶）：

![Random Forest probabilities](outputs/forest_probabilities.png)

### Task #2 & #3：3D 二分类决策平面与概率探针

- 拟合平面为 $-0.6069\,x_2 + 2.7950\,x_3 + 2.4374\,x_4 - 15.9804 = 0$，即 $x_4 = 0.2490\,x_2 - 1.1467\,x_3 + 6.5563$；在 $(x_2, x_3) = (3.00, 5.00)$ 处 $x_4 = 1.5698\text{ cm}$。
- 100 条样本的样本内拟合正确率为 97.0%（97/100，混淆矩阵 `[[48, 2], [1, 49]]`，误判 `#77`、`#83`、`#106`），5 折分层交叉验证为 95.0% ± 4.5%。

Task 3 使用三维规则网格，以颜色表示 $P(\text{virginica})$。该网格与 Task 1 的二维外推探针分别生成。

| Task #2：3D 线性决策平面 | Task #3：1,815 点 3D 概率探针网格 |
| :---: | :---: |
| ![3D decision boundary](outputs/boundary_3d.png) | ![3D probability probes](outputs/probability_3d.png) |

### Task #4：离线学习回放与 3D 叠加切片

1. 保存状态离线回放：用训练集 `StandardScaler` 回放 301 个 `(W, b)` 检查点，重算准确率与 `learning_history.csv` 的最大偏差为 `0.00e+00`。验证准确率在 Epoch 125 到 171 达到 95.6%（43/45），到 Epoch 300 降回 91.1%（41/45）。

![Saved-state learning replay summary](outputs/ext_learning_replay.png)

![Saved-state learning replay animation](outputs/ext_learning_replay.gif)

2. 3D 叠加与固定萼片宽切片：左栏在同一三维坐标里叠加 $P(\text{virginica})=0.5$ 平面、概率探针与 3 个误判红圈；右栏固定 $x_2 \in \{2.4, 3.0, 3.6\}\text{ cm}$ 绘制三张二维切片，$x_2$ 每增加 $0.6\text{ cm}$，$x_3=5.0\text{ cm}$ 处临界花瓣宽只上移 $0.15\text{ cm}$。

![3D overlay and 2D slices](outputs/ext_3d_overlay_and_slices.png)
