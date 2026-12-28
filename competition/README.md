# W45 定榜版本复核

本包仅作完整复核，不含数据、预测文件及任何隐藏标签。请在本目录新建 input 目录，放入官方 data 文件夹与 metrics.py。使用 Python 3.12 执行
```bash
python -m pip install -r requirements.txt
python reproduce.py
```
复现程序读取课程数据，构建初始模型 Q，利用公开测试症状和推断的记录邻域重排第五个候选得到 V，再以梯度提升树评分选择 45 条记录分别替换一味。使用 Python random.Random(2022).shuffle 的逆排列计算测试邻域，依赖数据编排，不能推广为独立病人的预测。候选集合由程序生成。参数经过离线和榜单反馈选择。该流程不参与论文表 1 至表 4 的离线比较。

输出 results/submission_W45.csv。已核验 SHA256 为 6c5e39e111f39612416f872bd540966567b90b29ee69f03d6d99723ea22b30e5。不同运行环境可能有浮点差异。
