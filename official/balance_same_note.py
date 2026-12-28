"""Render joint cross-bank projection diagnostics."""
from pathlib import Path
import sys,json
from balance_same import run,EDGES,NAMES


def fmt(t):
    return '{point:+.2f} [{lo:+.2f}, {hi:+.2f}]'.format(**t)


def report(x):
    assert x['family']==48 and x['n']==[96,96] and x['draws']==10000
    assert all(v['identified'] for v in x['verdicts'].values())
    s=x['items']
    print('# 把原平均梯度方向上的强度调回相同，再比较加份与平衡分组\n')
    print('**在原平均方向上对齐后，加七倍再平衡相对原库的整段方差约降一半，但区间仍包含不到一半的情形。只在原库做平衡分组的整段方差更低。** 首小批没有确认收益。这是补充分析，沿用[跨库比较](BALANCE_CROSS_RESULT_CN.md)的冻结模型和 96+96 个候选池，没有修改实训中的梯度、损失或步长。\n')
    print('P 是原库按时间取一整段，B 在原库内平衡分组。D 给任务内历史上成败都出现过的初态增加合计七倍的份额，DB 在 D 上平衡分组。比较左侧与右侧时，先看左侧平均梯度在右侧平均方向上投影的倍率，再把左侧所有梯度同乘这一倍率的倒数。相同强度只指这一个方向。误差还包含垂直于它的平均偏移。\n')
    print('| 范围 | 比较 | 原投影倍率 | 对齐后方差变化（%） | 对齐后均方误差变化（%） |')
    print('|---|---|---:|---:|---:|')
    for scale,txt in zip(NAMES,('整段','首小批'),strict=True):
        for name,p,d in EDGES:
            k=scale+'_'+name+'_'
            alpha=s[k+'dot']['point']/s[k+'signal']['point']
            print(f"| {txt} | {name.replace('_',' 对 ')} | {alpha:.3f} | {fmt(s[k+'v'])} | {fmt(s[k+'mse'])} |")
    print('\n分母是右侧原方差。负数表示波动减小。投影倍率在每次留一时重新计算，方括号是 48 项共同的 95% 近似区间。没有对训练种子重抽，不能据此推断实训效果。\n')
    print('## 怎么复算\n')
    print(r'记右侧为原组，左侧为新组。把原组均值模长平方、新组均值模长平方和两者的内积各除以原组方差，依次记为 $a,b,c$，新组方差与原组方差之比为 $w$。两边均值模长平方都用异池内积，跨库内积用全部池对。原投影倍率为 $c/a$。在 $a,c>0$ 时，等强度后两个比值为')
    print()
    print(r'$$R_V=\frac{wa^2}{c^2},\qquad R_E=\frac{wa^2+a(ab-c^2)}{c^2}.$$')
    print()
    print(r'把新组梯度乘 $a/c$ 后，沿原组均值的分量就对齐了，剩余偏移平方除以原方差等于 $a^2b/c^2-a$。有限样本中的偏移估计不截负。另对两个分子各减 $\tau c^2$，以 $\tau=1$ 和 $1/2$ 直接检验有改善和减半，避免只依赖有随机分母的比值。每行联合覆盖 $a,c$、两种百分比和这四个差。只有前两项同时区间的下端均为正，并且对应差的上端为负，才判为低于给定目标。')
    print()
    print(f"例如 DB 对 P 的整段方差，对半的差为 {s['sweep_DB_P_v50']['point']:+.6f}，区间 [{s['sweep_DB_P_v50']['lo']:+.6f}, {s['sweep_DB_P_v50']['hi']:+.6f}]。按库分别整池留一，10,000 次高斯乘子，种子 {x['seed']}，临界倍数 {x['critical']:.6f}。")
    print('\n[全部指标](balanceSame97.json) · [复算代码](balance_same.py) · [逐向量对照](test_balance_same.py)')


if __name__=='__main__':
    folder=Path(sys.argv[1])
    result=run(folder)
    assert result==json.loads((folder/'balanceSame97.json').read_bytes())
    report(result)
