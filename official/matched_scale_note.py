"""Report mean joint standard deviations without confusing them with action limits."""
from pathlib import Path
import json
import sys


def note(data):
    assert list(data)==[str(a) for a in range(60,71)]
    print('# 同一轮数下，两个开熵策略的动作噪声有多大？\n')
    print('读取 60,000 至 70,000 轮的 22 份开熵检查点。**不分裂的重采样策略，前七维标准差的算术平均每个点都高于官方。** 单看第七维，60–65 千轮和 70 千轮反而较小。第 69,000 轮是重采样的八维全部较大。\n')
    print('每一维是策略高斯分布在动作限幅之前的标准差，使用策略原有单位。前七维为机械臂关节，第八维单列。测试时动作先采样，前七维再受 0.9 系数的限幅约束。这个系数不乘进标准差。\n')
    print('| 千轮 | 官方前七维平均 | 重采样前七维平均 | 平均值之差 | 官方第七维 | 重采样第七维 | 官方第八维 | 重采样第八维 |')
    print('|---:|---:|---:|---:|---:|---:|---:|---:|')
    for k,r in data.items():
        o,p=r['official'],r['plain']
        x,y=o['mean7'],p['mean7']
        a,b=o['std'],p['std']
        assert y>x and (b[6]<a[6])==(int(k)<=65 or k=='70')
        print(f'| {k} | {x:.5f} | {y:.5f} | {y-x:+.5f} | {a[6]:.5f} | {b[6]:.5f} | {a[7]:.5f} | {b[7]:.5f} |')
    print('\n## 第 69,000 轮逐维比较\n')
    print('| 维度 | 官方 | 重采样 | 相对官方 |')
    print('|---:|---:|---:|---:|')
    for i,(x,y) in enumerate(zip(data['69']['official']['std'],data['69']['plain']['std'],strict=True),1):
        assert y>x
        print(f'| {i} | {x:.6f} | {y:.6f} | {100*(y/x-1):+.2f}% |')
    print('\n## 预先确定的测试\n')
    print('先互换两份 69,000 轮模型的八个标准差。原模型与互换模型组成四格，按两种顺序分别计算先换均值网络与观测归一化、或先换噪声的差别。另给两份均值网络都装上[第 59,000 轮关熵后的标准差](OPEN_NOISE_CN.md)。只比较执行时的差别，不做训练更新。\n')
    print('保留固定五库，每种 102,400 局，五任务等权。记录最终成功、安全失败、纯超时和百步内成功。官方和重采样原模型五张表的卡号依次为 01010 和 00101。互换时每个均值网络沿用自己的卡号。跨网络比较同初态，后四张表的卡号不同。两份小噪声额外对照均用 01010，以便在同卡同噪声下比较。\n')
    print('69,000 轮的原始差距不能归因于重采样的噪声更小。各维度改变对成功率的方向和大小仍须直接测试。即使两条线在更小噪声下接近，也可能是成功率接近上限，或网络和噪声之间存在交互。\n')
    print('[逐轮八维和来源](matchedScale77.json) · [读取与核验](matched_scales.py) · [交换与重放](matched_swap.py) · [9,600 个输入的核对](scaleJobs77.json)')


if __name__=='__main__':
    note(json.loads((Path(sys.argv[1])/'matchedScale77.json').read_bytes()))
