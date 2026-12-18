# 跨扫描轮次的 fMRI 视觉类别解码

在 OpenNeuro ds000105 的 6 名被试、71 轮扫描中比较体素数量和分类器。每次完整留出一轮作为测试，每轮有 8 个类别各一个区块。自适应模型只使用外层训练集，通过内层留一轮选择体素数。全程使用单人独立训练、离线整轮预处理。仓库只含代码、公开数据清单及汇总指标。

For **Stability-Guided Voxel Selection for Visual fMRI Decoding**, see the [fixed-budget experiments and post hoc checks](STABILITY.md) and [reference tables](expected/stability/).

## 复现

已在 macOS、Python 3.9.6、NumPy 2.0.2 和 Matplotlib 3.9.4 下测试。需要 curl 和至少 3 GB 空间。Python 3.10 至 3.12 也可安装这组依赖。运行以下命令会从 OpenNeuro 公共存储下载约 1.83 GB 数据。

```sh
git clone https://github.com/diandiancc/haxby-cross-run-decoding.git
cd haxby-cross-run-decoding
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 run.py
```

已有数据时可把 ds000105 文件夹放到仓库根目录。download.py 根据 files.tsv 的字节数和 MD5 校验文件。若网络中断，重跑即可跳过已通过校验的文件。请勿使用 python -O，以免关闭断言。部分线性代数库的浮点误差可能影响接近并列的预测。

## 实验与核验

| 命令 | 功能 |
|---|---|
| python3 download.py --all | 获取 71 份功能像、71 份事件表和 3 份说明 |
| python3 experiment.py | 初始 8 组条件，含顺序基线、全体素岭回归及置换检查 |
| python3 control.py | 对 100、500 体素的欧氏距离模型进行整轮序列置换 |
| python3 summarize.py | 汇总初始结果并检查预测覆盖范围 |
| python3 adaptive.py | 5 个模型分别在 7 个固定体素数及内层自动选择下评估 |
| python3 audit.py | 按时间顺序用 SVD 复核组合模型，并打乱整轮刺激安排做固定 500 体素对照 |
| python3 check.py | 复算 40 种设置、355 次选数和 3 项被试级配对检验，与 expected 下的参考汇总表比较 |
| python3 adaptive_plot.py 和 python3 figure.py | 输出扩展实验和初始实验的图表 |

decode.py 提供 ds000105 专用 NIfTI 读取与预处理。脚本按区块内首个事件后 5 至 25 秒提取响应，逐轮去除线性趋势并标准化。体素筛选在每个训练折内重新计算。原始体素网格未经额外头动校正或配准。results 和 adaptive 下的逐区块预测及图表均在本地生成。

## 实测结果

以下准确率按被试等权平均。自适应列使用嵌套留一轮验证。配置和逐人汇总见 [accuracy.csv](expected/accuracy.csv)，配对差值与 Holm 校正见 [paired.csv](expected/paired.csv)。

| 模型 | 100 体素 | 500 体素 | 2000 体素 | 自适应 |
|---|---:|---:|---:|---:|
| 欧氏距离 | 74.91% | 72.47% | 60.92% | 73.85% |
| 轮次中心化 | 75.96% | 75.22% | 63.59% | 77.70% |
| 协方差校正 | 92.80% | 95.31% | 91.29% | 94.76% |
| 两种校正结合 | 92.66% | 94.79% | 90.72% | 95.82% |
| 岭回归 | 91.41% | 94.92% | 90.06% | 95.44% |

研究属于同一数据集上的探索性比较。结果只描述被试内跨轮次解码，不能推出跨被试或跨天泛化。三项配对比较经多重校正后均未达到 0.05 阈值。audit.csv 中 repeat=0 为实测复核，其余三次为程序负对照。代码与文档使用 AI 辅助编写，参考 ARIS 研究流程。

## 数据与致谢

数据来自 [OpenfMRI ds000105](https://openfmri.org/dataset/ds000105/)，通过 [OpenNeuro](https://openneuro.org/datasets/ds000105) 分发。感谢 OpenfMRI 和 NSF OCI-1131441。使用数据时请遵循数据集 README 的引用要求。

- [Haxby et al., Science, 2001](https://doi.org/10.1126/science.1063736)
- [Hanson et al., NeuroImage, 2004](https://doi.org/10.1016/j.neuroimage.2004.05.020)
- [O'Toole et al., Journal of Cognitive Neuroscience, 2005](https://doi.org/10.1162/0898929053467550)

## 补充分析：视觉表征的跨轮次稳定性

运行 `python3 download.py --all` 后执行 `python3 similarity.py`，即可单独复现这项分析。在同一被试的不同轮次之间，对八类刺激的区块响应计算全体素空间 Pearson 相关。每对轮次分别计算同类、异类平均相关，先按人汇总，再对六人等权平均。same_moved 与 different_moved 排除了两个区块出现在相同序位的配对。输出 similarity.csv，参考表见 [expected/similarity.csv](expected/similarity.csv)。六名被试共有 385 对轮次，这些配对共享扫描，不能视作独立被试。该分析不测量跨天稳定性或个体身份识别。

## 新增实验

[跨轮次稳定性引导的体素筛选](STABILITY.md)比较七种筛选方式、三种体素数和三种分类器，另提供互斥分半复验与归一化排序推导。
