"""Read fixed-condition results for constrained mean, priority, random and contiguous data."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from center_stats import ARMS,PAIRS
from center_signal import analyze


def check(root):
    rd=lambda name:json.loads((root/name).read_bytes())
    g=rd('centerGram118formal.json')
    a=rd('centerAxis118.json')
    b=rd('centerResults118.json')
    c=rd('centerSignal118.json')
    assert a['gram']==b['source']==c['gram']==hashlib.sha256((root/'centerGram118formal.json').read_bytes()).hexdigest()
    assert a['program']==hashlib.sha256((root/'center_axis.py').read_bytes()).hexdigest()
    assert a['methods']==g['methods']==list(ARMS)
    assert [(v['index'],v['vector']) for v in a['rows']]==[(v['index'],v['vector']) for v in g['rows']]
    assert b['family']==120 and c['family']==108 and b['seed']==c['seed']==1188096
    t=analyze(root,'center')
    assert abs(t['critical']-c['critical'])<1.e-8
    for k,x in t['items'].items():
        for s,y in x.items():
            assert abs(y-c['items'][k][s])<1.e-8
    return g,a,b,c


def cell(t):
    if t is None:
        return '不可估'
    return f"{100*t['point']:+.2f}% [{100*t['lo']:+.2f}, {100*t['hi']:+.2f}]"


def report(g,a,b,c):
    print('# 只保住优势均值后，实际更新的误差')
    print()
    levels=('sweep','mini','update')
    desc=('整段','首个随机小批','二十步参数更新')
    def explain(t):
        if t['halves']:
            return '两项均至少减半'
        return '两项均下降' if t['improves'] else '未确认两项均下降'
    print('均值约束组 M 相对随机选片组 R，'+'，'.join(n+explain(b['gate']['M_R_'+s]) for n,s in zip(desc,levels))+'。这里测的是固定在 84 千轮时换一批数据的效果，未测长期成功率。')
    print()
    print('P 随机取一整块时间段，R 等概率取片段，W 按带权优势离差优先选取，M 还要求抽签前预计入选的优势均值等于全池均值。各组同样从四倍池取四分之一，保留原有的 32 步片段和训练计算。')
    print()
    print('## 每卡选出的数据')
    print()
    print('| 方法 | 选样相对代价 | 标准差比 | 标准化平移 | 预计失败帧 | 最高权重 |')
    print('|---|---:|---:|---:|---:|---:|')
    for k in ARMS:
        x=b['coverage'][k]
        shift=np.mean([(p['mean']-v[k]['gradient']['mean'])/(v[k]['gradient']['std']+1.e-8)
                       for y in g['rows'] for v,p in zip(y['cards'],y['pools'],strict=True)])
        print(f"| {k} | {x['predicted']:.4f} | {x['std_vs_pool']:.4f} | {shift:+.5f} | {x['expected_fail']/192:.1f} | {x['max_weight']:.4f} |")
    print()
    print('均值约束只在抽签期望下成立。即使平移接近零，优势的标准差、抽样权重和截断项仍可能改变。选样代价是抽签前指标，下面两张表才使用实际更新。')
    print()
    print('## 按真实更新强度比较')
    print()
    print('均方误差包括方差及平均方向和强度改变的代价。相对右组的方差做归一化。负值有利于左组。括号为同时 95% 区间。')
    print()
    print('| 比较 | 阶段 | 方差变化 | 均方误差变化 | 同时判据 |')
    print('|---|---|---:|---:|---|')
    pairs=(('M','R'),('M','W'),('M','P'),('W','R'),('W','P'),('R','P'))
    assert set(pairs)==set(PAIRS)
    for x,y in pairs:
        for s,n in zip(levels,desc):
            key=f'{x}_{y}_{s}'
            print(f"| {x} 对 {y} | {n} | "+' | '.join(cell(b['items'].get(key+'_'+tag)) for tag in ('variance','error'))+' | '+explain(b['gate'][key])+' |')
    print()
    print('## 把平均更新沿参照方向投影到同一强度')
    print()
    print('把左组向量乘一个统一倍率，使其平均向量在右组平均方向上的投影与右组等长。仅供分析，训练中没有施加此倍率。对方向的两个正性条件和两个误差项一起检验。')
    print()
    print('| 比较 | 阶段 | 倍率 | 方差变化 | 均方误差变化 | 同时判据 |')
    print('|---|---|---:|---:|---:|---|')
    for x,y in pairs:
        for s,n in zip(levels,desc):
            row=c['detail'][x+y+'_'+s]
            v=row['matched']
            text='方向未分清' if not row['direction'] else ('两项至少减半' if row['half'] else ('两项均下降' if row['gain'] else '未确认同时下降'))
            cells=(f"{v['factor']:.3f} | {(v['var']-1)*100:+.2f}% | {(v['error']-1)*100:+.2f}%" if row['direction'] else '— | — | —')
            print(f'| {x} 对 {y} | {n} | {cells} | {text} |')
    print()
    print('## 第四关节的噪声变化')
    print()
    print('整段和首小批用负梯度，正值表示倾向增大。二十步列直接用实际参数位移，是两次打乱的均值。首小批用另一排列。其余动作维度保留在逐池分项文件。')
    print()
    print('| 方法 | 整段负梯度 ×10⁴ | 首小批负梯度 ×10⁴ | 二十步位移 ×10⁶ | 收缩池数 |')
    print('|---|---:|---:|---:|---:|')
    d=np.array([r['raw'] for r in a['rows']])[:,:,:,3]
    assert d.shape==(96,3,4)
    for j,k in enumerate(ARMS):
        o,p,q=d[:,:,j].mean(0)
        print(f'| {k} | {-1e4*o:+.2f} | {-1e4*p:+.2f} | {1e6*q:+.2f} | {(d[:,2,j]<0).sum()}/96 |')
    print()
    print(f"双卡池 96 个，按池配对留一，10,000 组高斯乘子。原尺度 120 项临界值 {b['critical']:.5f}，投影后 108 项临界值 {c['critical']:.5f}，种子 1188096。两种尺度各自控制。第四关节等过程量仅作描述。")


if __name__=='__main__':
    report(*check(Path(sys.argv[1])))
