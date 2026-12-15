# 服饰图像降采样与分类鲁棒性

商品缩略图会丢失细节。这个实验比较 MLP 与轻量 CNN 在缩小图像上的性能，并检验单尺度和混合尺度训练能否适应未参与训练的尺寸。

## 实验设计

使用 [Fashion-MNIST 官方仓库](https://github.com/zalandoresearch/fashion-mnist) 的十类灰度图。准备脚本校验解压后 IDX 的 SHA-256。以种子 42 分层划分 54,000 张训练、6,000 张验证，10,000 张官方测试图在六个条件下按相同顺序评估。低分辨率条件采用带抗混叠的双线性降采样，再双线性恢复至 28×28，align_corners=False。输入灰度值除以 255。

MLP 和 CNN 使用原图。其余三组使用相同 CNN，保留 50% 原图。另 50% 在 A14、A7 组分别经 14、7 像素中间边长，Mix（指标文件名为 CNN + augmentation）各占 25%。各组用 42、43、44 三个种子，CNN 对照共享初始权重取值及批次顺序，增强使用单独的随机数生成器。Adam、交叉熵、学习率 0.001、批量 128、10 轮、CPU 四线程。原图验证准确率最高者入选，同分取损失低者，再取较早轮次。

初始实验比较 MLP、CNN、Mix 在 28、14、7 下的表现，主指标为 14 下的宏平均 F1。后续固定方案追加 A14、A7 及 21、10、5 三个未见尺寸。补充分析沿用已看过部分结果的测试集，属于探索性研究。15 套权重分别测试六次，90 万次预测来自同一万张图片。标准差按三个训练种子计算，不代表独立数据集的差异。

## 结果

宏平均 F1（%，三次均值）。星号表示所有方案训练时都未使用的中间尺寸。

|方案|28|21*|14|10*|7|5*|
|---|---:|---:|---:|---:|---:|---:|
|MLP|87.68|85.46|81.37|76.48|62.76|37.55|
|CNN|90.20|86.37|77.05|62.43|48.83|31.58|
|Mix|88.72|88.02|86.94|85.54|83.88|61.12|
|CNN-A14|89.20|88.72|87.78|84.81|74.22|36.58|
|CNN-A7|88.73|86.95|85.55|84.62|84.41|62.02|

Mix 在 10×10 上的均值最高。21×21 与 5×5 上分别是 A14 和 A7 最高。5×5 时 A7 与 Mix 仅相差约 0.90 个百分点，小于各自跨种子标准差，排名需谨慎解读。

![跨尺寸测试结果](results/study/figures/transfer.png)

## 复现

在项目根目录运行。原实验使用 macOS arm64、Python 3.13.18 和 CPU。先安装 [uv](https://docs.astral.sh/uv/)，再创建隔离环境。

```bash
uv python install 3.13
uv venv --python 3.13
uv pip install -r requirements.txt
.venv/bin/python src/verify_results.py results/study
```

最后一条命令可离线核对随附结果。重新绘图只需运行下列命令，图片会写回对应结果目录。

```bash
.venv/bin/python src/visualize.py results/study
```

完整复现时使用新的目录名，首次下载需要访问 GitHub。重训输出的日志合并在 training.log 中。权重保存在该次运行目录的 checkpoints 下，保留权重后可以跳过训练单独复测。

```bash
.venv/bin/python src/train.py --prepare-data
.venv/bin/python src/resolution_study.py runs/reproduction
.venv/bin/python src/evaluate.py runs/reproduction
.venv/bin/python src/visualize.py runs/reproduction
.venv/bin/python src/verify_results.py runs/reproduction
```

## 实验记录

- [指标汇总](results/study/metrics/summary.csv) 中分数以 0–1 表示，drop_vs_clean 为原图减当前条件，gain_vs_cnn 为当前方案减普通 CNN，差值乘 100 后为百分点。
- [完整记录](results/study/metrics/metrics.json) 包含逐轮历史、类别精确率与召回率、混淆矩阵和配置。矩阵行是真实类别，列是预测类别。
- [原实验日志](results/study/logs/original.log)、[补充训练](results/study/logs/training.log)、[全量复测](results/study/logs/evaluation.log) 分开存放。
- [图表](results/study/figures/) 包含训练损失、验证准确率、基线、消融、迁移、混淆矩阵、召回率变化与案例。混淆矩阵按真实类归一化为百分数。
- [样例记录](results/study/cases/examples.json) 仅含三张来自 Fashion-MNIST 的示例像素与预测。种子 42 下按索引取首例。衬衫原图判对且普通 CNN 在 14 判错时，按 Mix 是否恢复分组。新增错误取普通 CNN 在 14 判对而 Mix 误判为衬衫的 T 恤。

## 方法来源

数据及样例来自 [Xiao 等](https://arxiv.org/abs/1708.07747)。借鉴[分级退化评估](https://arxiv.org/abs/1903.12261)，参考 [AugMix](https://openreview.net/pdf?id=S1gmrxHFvB) 的鲁棒性研究和[训练测试分辨率差异研究](https://proceedings.neurips.cc/paper_files/paper/2019/hash/d03a857a23b5285736c4d55e0bb067c8-Abstract.html)。本实验自行组合尺度，未复现上述论文算法。实现使用 [PyTorch](https://docs.pytorch.org/docs/stable/) 和 [Adam](https://arxiv.org/abs/1412.6980)。Codex 辅助编写代码、核验实验结果和撰写报告。
