"""Direct versus recomposed changes, with the direct estimator as the reference."""
from pathlib import Path
import hashlib
import json
import sys

p=Path(sys.argv[1])
z=json.loads((p/'precision76formal.json').read_bytes())
assert z['mode']=='formal' and z['repetitions']==128
assert z['original']==hashlib.sha256((p/'whole76formal.json').read_bytes()).hexdigest()
print("""# 首步互减的数值复核

在[整批检查](WHOLE_RESULT_CN.md)相同的 128 个批次上，按[预先写明的算法](WHOLE_DESIGN_CN.md)重新计算梯度变化。副本和原道使用相同的状态，各自独立采动作。两种计算复用同一批轨迹。首步互减系数为 0.5。

- 直接计算对互减后的损失求梯度，包括熵项。
- 重组计算先在每卡对标准化后的优势差单独求梯度，合并两卡再加回原梯度。原策略与评估策略相同，动作概率比没有触及裁剪边界。两次的熵项相同，在差中抵消。
- 标准化固定时只改分裂位置的首对动作。重新估计时整卡其他位置也可能受影响。分别按两组卡号计算批间方差迹，再等权平均。两种方差变化都相对该规则互减前的整批方差。

## 每批梯度的差异

用直接计算的梯度范数作分母。误差指重组与直接计算之差，改动指直接计算与互减前之差。下表均为范数之比。

| 规则 | 标准化 | 误差中位数 | 最大误差 | 改动中位数 |
|---|---|---:|---:|---:|""")
labels={'head':'学习打分','duration':'时长校正','weighted':'只加权'}
keys={'fixed':'固定','updated':'重新估计'}
for m,g in z['arms'].items():
    for key,r in g['results'].items():
        print(f"| {labels[m]} | {keys[key]} | {r['median_error']:.4%} | {r['maximum_error']:.4%} | {r['median_effect']:.4%} |")
print("""
## 方差变化

末列为重组减直接，单位为原方差的百分点。区间和均值偏移仍以整批报告中的直接计算为准。

| 规则 | 标准化 | 直接 | 重组 | 差值 |
|---|---|---:|---:|---:|""")
for m,g in z['arms'].items():
    for key,r in g['results'].items():
        print(f"| {labels[m]} | {keys[key]} | {r['direct']:+.6%} | {r['recomposed']:+.6%} | {100*r['gap']:+.6f} |")
print("""
若差值与报告的变化同量级，不能据微小差值的正负推断优劣。这项检查只考查反向传播与浮点累加的影响，未重复仿真或训练。

[逐批复核](precision76formal.json) · [计算程序](whole_precision.py) · [测试](test_whole_precision.py)""")
