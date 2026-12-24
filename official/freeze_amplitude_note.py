"""Report the second, exploratory estimate alongside its primary measurement."""
import json,sys
from pathlib import Path
from hashlib import sha256


def render(folder):
    r=json.loads((folder/'amplitude76.json').read_bytes())
    assert sha256((folder/'freeze76formal.json').read_bytes()).hexdigest()==r['formal']
    assert r['entropy_removed'] and r['n']==64 and r['reps']==10000 and r['distinct_original']
    rows=r['rows']
    assert len(rows)==6 and all(z['scale_adjusted'] for z in rows.values())
    assert all(z[k]['simultaneous'][0]<0<z[k]['simultaneous'][1] for z in rows.values() for k in ('D','change'))
    def fmt(z,mult=1):
        p,a,b=[x*mult for x in (z['value'],*z['simultaneous'])]
        return f'{p:.5f} [{a:.5f}, {b:.5f}]'
    print('# 把梯度调到相同尺度后，分裂有没有节省方差？\n')
    print('**这批数据仍然分不出。** 六组的投影变化和校正后的方差判据都跨过零。原规则的平均梯度沿基准方向约为 1.013 倍，没有明确的整体缩小证据。这是[整批测量](FREEZE_RESULT_CN.md)之后增加的诊断，复用同样的 64 批，没有改变主比较。\n')
    print('## 为什么要单独校正\n')
    print(r'极端地说，如果每批梯度都乘 0.5，方差会变为四分之一，但信号也被缩小。这里先扣掉八个动作标准差上公共的熵梯度。记不分裂和候选的平均梯度为 $\mu_0,\mu$，方差迹为 $V_0,V$。计算 $B=\|\mu_0\|^2$、$C=\langle\mu,\mu_0\rangle$，沿基准方向的倍数为 $a=C/B$。')
    print()
    print(r'当 $B,C$ 都为正时，$D=VB^2-V_0C^2$ 与 $V/a^2-V_0$ 同号，负值表示在相同投影下方差更小。$D/(V_0 C^2)$ 是校正后的方差相对变化。若存在非零正交分量，简单调尺度仍不能对齐两个方向。')
    print()
    print('基准信号 B 和 95% 区间为 '+fmt(rows['current_native']['B'])+'。以下各列的区间分别同时覆盖六个方案。D 乘 1,000 展示。\n')
    names={'current':'原二分及四分','binary':'原排序只二分','weighted':'加权排序只二分'}
    labels={k:names[k.split('_')[0]]+'，'+('校正前缀' if k.endswith('retained') else '原前缀') for k in rows}
    print('| 规则 | 跨组内积 C | 投影变化 C−B | 1,000 D |')
    print('|---|---:|---:|---:|')
    for k,z in rows.items():
        print(f"| {labels[k]} | {fmt(z['C'])} | {fmt(z['change'])} | {fmt(z['D'],1000)} |")
    print('\n## 尺度与方向的点估计\n')
    print('B 和 C 的区间下界都大于零，因此附上换算值。投影倍数的误差会在平方和相除时放大，不能用这张表给方案排出可靠名次。\n')
    print('| 规则 | 投影倍数 | 调整后的方差差（%） | 正交分量平方 | 调整后的正交分量平方 |')
    print('|---|---:|---:|---:|---:|')
    for k,z in rows.items():
        w=z['scale_adjusted']
        print(f"| {labels[k]} | {w['scale']:.4f} | {w['variance_pct']:+.2f} | {w['orthogonal']:.5f} | {w['orthogonal_scaled']:.5f} |")
    print()
    print(r'正交分量平方按 $\|\mu\|^2-C^2/B$ 估算，调整后再除以 $a^2$。每个内积只配不同批号，但平方和除法仍有有限样本偏差。负估计不代表真实平方能为负，也没有证明两种方向相同。')
    print()
    print('按原批号配对重抽 10,000 次，每次只在两个不同原始批号之间算内积和距离平方的一半。同一批在重抽中多次出现，仍不能和自己配对。每次重算 B、C 和 D。区间用各列六个方案最大绝对变化的 95% 分位数构造。这一分析假设重置批次独立，只针对一次采样段的策略梯度。')
    print('\n[数值](amplitude76.json) · [复算](freeze_amplitude.py) · [穷举检查](test_freeze_amplitude.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
