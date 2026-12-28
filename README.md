# 稀疏症状下的中药处方推荐

《WEB 搜索与推荐系统导论》课程实验。给定非空症状集合，从 805 味候选药物中选出五味，以逐条 F1@5 的平均值评价推荐结果。项目仅用于课程数据上的算法研究，不用于临床处方。

## 实验结论

同一症状集与药物集的配对若出现 m 次，每条记录权重为 1/m。完整症状集对应的不同处方数 c 决定组合频率的权重 c/(c+12)。没有完全匹配的处方时，频率分支退回单症状估计。回归分支的权重始终为 0.45。

| 方法 | 四次平均 F1@5 |
|---|---:|
| 等权单症状频率 | 0.22361 |
| 课程双塔 | 0.21583 |
| EASE 适配版 | 0.22149 |
| 仅平滑条件频率（相同降权和校正） | 0.22634 |
| 仅加权岭回归（相同降权和校正） | 0.22775 |
| **完整融合模型** | **0.22985** |

恢复完整组合计数后，训练中已见的多症状组合平均提高 0.00647，未见组合得分不变。固定组合权重 0.25 的均值为 0.23042，高于自适应方案。选参与评价共用验证集，尚不能据此确定在新样本上的最优权重。

**直接查看** · [表 1 模型与消融](reference/table1.csv) · [表 2 分层结果](reference/table2.csv) · [表 3 参数敏感性](reference/table3.csv) · [表 4 权重比较](reference/table4.csv) · [图 5 分层数据](reference/table_fig5.csv) · [图 7 症状占比](reference/fig7.csv)

**双塔复核说明**　上表为论文原始记录。整理版重训的中段得分为 0.21804，原记录为 0.21870，另三次一致。重训均值为 0.21567。单独重跑中段仍得 0.21804，差异原因尚未确定。[逐次对照](reference/tower_check.csv) 中 reference 为原记录，results 为重训值。verify.py 单独报告双塔差异，不以旧记录补齐新结果。

## 运行方式

使用 Python 3.12，在仓库根目录执行以下命令。建议使用独立虚拟环境。

### 1. 无课程数据时查看结果

只需 pandas。以下命令从 reference 中的既有实验记录重建汇总表，不进行训练。会覆盖该目录内的汇总表，保留各次原始统计。

```bash
python -m pip install pandas==2.2.3
python main.py --tables-only
```

### 2. 使用课程数据复现实验

从课程平台获取原始项目，将其解压到本地。用实际路径替换下面的 Herb_Recommendation_2026。路径应当指向 data 的上一级。需保留 data 中的 user_features.csv、train_interactions.csv、test.csv、symptoms.csv、items.csv。

```bash
python -m pip install -r requirements.txt
python main.py "Herb_Recommendation_2026"
```

生成 results 下的表格、分层统计、配对自助区间和逐条预测 Q.csv。默认不训练双塔，表 1 会省略这一行。运行结束自动核对四张表、两张图的数值、区间和 6,753 条预测的格式。结果按五位小数汇总，不同计算环境的浮点差异可能导致末位或临界排序变化。

### 3. 连同课程双塔一起重训

需保留官方 baseline.py、model.py、data.py、metrics.py 和 features 目录中的名称特征。请仅使用可信的课程原始代码。CPU 环境使用 PyTorch 2.5.1。

```bash
python -m pip install -r requirements.txt
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python main.py "Herb_Recommendation_2026" --tower
```

如果已完成步骤 2，只需执行以下三条命令补跑双塔并核对完整结果。

```bash
python tower.py "Herb_Recommendation_2026"
python tables.py results --tower
python verify.py --tower
```

## 从论文定位到代码

| 代码 | 作用 |
|---|---|
| dataset.py | 读取原始数据、检查编号及标签、构建四种划分 |
| fusion.py | 第 3 章主模型、EASE 联合重构、消融、分层及配对自助区间 |
| restricted.py | 仅症状重构，比较九个惩罚系数 |
| tower.py | 调用课程双塔接口，固定种子 2026，50 轮，批量 256，Adam 学习率 0.001 |
| sensitivity.py | 岭惩罚、平滑强度、回归权重、流行度常数。校正指数从 fusion.py 的结果提取 |
| alpha.py | 比较固定和自适应权重。输出中的 k 列为固定组合权重或 auto，与表 3 的平滑强度 k 不同 |
| distribution.py | 记录占比、总变差距离与训练未见药物数 |
| tables.py、verify.py | 汇总表格与结果检查 |

记录编号从 0 开始，分别留出 [0,5400)、[10800,16200)、[21600,27012)。第四次按完整药物集合分组，GroupShuffleSplit 留出 20% 的组，种子 2026。每次只在剩余样本上拟合。四次划分有重叠，取四次均值的算术平均。区间采用固定预测下的 10,000 次逐条配对自助重采样。

scores.csv 中融合方法的标识依次为方法、是否重复降权、是否按处方长度缩放标签、流行度校正指数。hybrid_1_0_0.15 对应论文主配置。稳定降序排序使同分药物按编号升序排列。

## 竞赛提交与复现边界

[competition](competition/README.md) 单独保存最终批量提交的复核脚本。该流程依赖同批测试记录的推断顺序和跨记录比较，不能直接用于单个新样本。平台得分 0.19420710 对应这项批量提交。离线表 1—4 未使用这一步。测试标签不公开，本地只能检查预测文件，不能重算平台分数。

仓库只提供实验脚本和汇总统计。课程原始数据、名称特征、官方源码、模型权重、逐条预测和个人信息不随仓库分发。使用课程资源时请遵守课程方的授权与竞赛要求。
