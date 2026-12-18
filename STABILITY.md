# 稳定性引导的体素筛选

本实验复用相同的 71 轮影像。每人单独留出一整轮，使用 5 秒延迟。固定体素数为 100、500、2000。每一折仅由训练集计算排序。该实验与原有的内层选数实验是不同的评价设置。

## 复现

安装 requirements.txt 后在仓库根目录执行以下命令。首次运行需下载约 1.83 GB 数据。结果保存在 metrics 下，逐区块记录仅在本机生成。

```sh
python3 download.py --all
python3 stability.py
python3 split_check.py
python3 identity.py
python3 report.py
python3 validate_stability.py
python3 decomposition.py
python3 sensitivity.py
python3 plot_stability.py
```

如果已有原版 adaptive/predictions.csv，report.py 也会逐条核查三个体素数和三个分类器下的 5112 个基线预测。初始实验设计见 plan.md，分半检查与归一化恒等式为看到主结果后追加的探索性分析。图表在没有中文字体时使用英文标签。

## 方法

- D 按类别均值的方差除以平均类内方差加 1e-6 排序。R 以每轮八类响应构成向量，对各轮向量去均值并归一化，求不同轮次间的平均相关。常数向量替换成零向量。仅对 D 为正的候选打分。
- mix25、mix50、mix75 取 D 和 R 的负对数名次的加权平均，数字表示 D 的百分比权重，名次从 1 起算。M 指 mix50。
- Dcover 与 mixCover 从相应排序的前 4000 个体素分批挑选。每个体素对 28 个类别对的贡献由两类别均值差的平方占总平方差的比例表示。按 1/(1+已选累计贡献) 给各对加权，与该体素的贡献向量点乘，再乘 exp(原评分/2)。每批选择 25 个候选，批间更新权重。此处原评分为负对数名次或其加权平均。
- euclid、both、ridge 依次是欧氏最近质心、轮次中心化加 50% 收缩协方差的最近质心、核形式的线性岭回归。所有汇总先在每人内部求均值，再对六人等权平均。
- split_check.py 采用种子 20261218 加被试编号，每人生成 20 个不同的互斥分半方案，11 轮时每次随机舍去一轮。每半独立选取 k 个体素，交集数除以 k 得到重叠率。不同重复共享数据，不能视为独立被试。
- identity.py 只在各训练轮类别响应均非恒定的体素上验证。若每轮向量中心化后归一至长度 1，记训练轮数为 m，轮间平均相关为 R，则 8m 倍的类间方差为 1+(m-1)R，8m 倍的平均类内方差为 (m-1)(1-R)。由此可知归一化后的 D 对 R 严格递增。该检查与原始 D 的实际计算不同。

## 核对结果

[汇总表](expected/stability/summary.csv) 中 overlap_D 为相对 D 的同折重叠率，heldout_r 为测试轮与训练平均类别轮廓的平均相关，pair_cv 为 28 个类别对累计份额的变异系数，split_overlap 与 split_jaccard 为分半统计。测试标签只用于事后评估。主比较固定 500 体素与 both 分类器。M 的平均准确率为 94.97%，D 为 94.79%。[三项配对检验](expected/stability/tests.csv) 经 Holm 校正均未达到 0.05。不能据此主张稳定性加权普遍优于原始方法。

参考 [Tarhan & Konkle, 2020](https://doi.org/10.1016/j.neuroimage.2019.116350)。本研究的八类轮间平均相关与该文建议的多条件可靠性选区流程不同。

## Post hoc analyses

Run the commands above from the repository root. Both scripts write aggregate CSVs to the ignored metrics directory. The reference tables below contain no individual block predictions.

- [decomposition.py](decomposition.py) reads the downloaded scans. In each training fold, it retains voxels with centered profile norm above 1e-12 in every training run. It compares the top 500 voxels by profile correlation with the top 500 by variance ratio, using double precision and a fixed candidate set. [Overlap fractions](expected/stability/decomposition.csv) average to 90.73% on raw responses, 91.50% after subtracting each run's category mean per voxel, and 100% after also scaling each centered profile to unit length. Each person has equal weight. The mask and precision differ from the main grid.
- [sensitivity.py](sensitivity.py) reads metrics/predictions.csv produced by stability.py. It compares equal rank fusion (M, mix50) against discrimination alone (D) for 500 voxels with the adjusted classifier (both). [Paired results](expected/stability/sensitivity.csv) show six corrections and five new errors. The participant-mean difference is +0.174 percentage points (pp), with exact two-sided sign-flip p = 1. The descriptive 95% percentile interval spans −1.04 to +1.39 pp using all 46,656 ordered bootstrap samples of six paired participant differences. Omission estimates recompute the mean over five people without refitting. Pooled percentages weight blocks equally.

These exploratory analyses use the same six participants as the main grid. They do not establish a reproducible accuracy advantage.
