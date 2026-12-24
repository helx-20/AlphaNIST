"""Interpret extra copies through measured pairs and the original ranking."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
from multi_report import totals


NAMES={'head':'学习打分','duration':'时长校正','weighted':'加权失败方差',
       'ratio':'原比值','raw':'原差值','cal_ratio':'校准比值','calibrated':'校准差值'}


def checked(root,arm):
    assert arm in ('head','net')
    f=root/(arm+'76formal.json')
    prev=json.loads(f.read_bytes())
    doc=json.loads((root/('multi'+arm+'76.json')).read_bytes())
    assert hashlib.sha256(f.read_bytes()).hexdigest()==doc['proof']
    assert doc['start']==(4000 if arm=='head' else 7000) and doc['pop']==3840 and doc['cap']==24
    z=doc['stats']
    assert z['family']==3*len(z['names']) and z['reps']==10000
    assert z['seed']==764812 and doc['times']==[32,64,96,128]
    np.testing.assert_allclose(np.mean(z['ages'],0),z['average'])
    parts=totals(np.array(z['average']))
    for j,label in enumerate(z['names']):
        a=doc['counts'][label]
        d=z['differences'][label]
        data=np.array(a['by_age'])
        np.testing.assert_array_equal(data.sum(0),a['retained']+a['threshold']+a['ties']+a['panels'])
        count=np.sum(a['retained'])
        if arm=='head':
            assert count==3072
        else:
            assert count==prev['desc']['all']['groups'][label]['n']
        assert count<=np.arange(4)@a['retained']<=3072
        base=prev['statistics']['comparisons']['all'][label]['net']
        np.testing.assert_allclose(base,d['binary']['net'],atol=1.e-12)
        np.testing.assert_allclose([d[k]['net'] for k in ('binary','multi','delta')],parts[j],atol=1.e-13)
    return doc


def fmt(d):
    q=f"{d['net']*100:+.4f}%"
    if d['constant']:
        return q+'（重抽退化）'
    a,b=d['joint']
    return q+f' [{100*a:+.4f}%, {100*b:+.4f}%]'


def render(root,arm):
    d=checked(root,arm)
    z=d['stats']
    start=d['start']
    print(f'# 同样的副本名额，集中给少数来源是否更好？第 {start:,} 至 {start+63:,} 批\n')
    if arm=='head':
        print('学习打分只有 22 个来源分到第三路，没有分到第四路。按加权失败方差集中名额时，预计成本更高、节省的方差更少。三种规则都未显示加到四路的方案优于各自的二分方案。\n')
    print('这是根据同一对实测后缀做的模型推算。没有实际采集第三、四路。每卡每批最多 24 个副本名额，保留原来的动作前打分和并列顺序。各规则只和自身的二分方案比。')
    print(r"""
## 每加一路能省多少

固定来源的历史，设各路梯度贡献可交换，单路条件方差迹为 $v$，任意两路的条件协方差迹为 $c$，两者不随总路数变化。把原权重 $w$ 均分给 $k$ 路，平均后的方差是

$$w^2\left(c+\frac{v-c}{k}\right).$$

记第一次加副本节省 $g=w^2(v-c)/2$。从 $k$ 路加到 $k+1$ 路，节省 $2g/[k(k+1)]$。所以每个来源的三个边际收益分别为 $g,g/3,g/6$。分配时沿用该规则的预测，估计效果时只用实测后缀。

按比值排序时，同一来源的三项均除以该来源的预计时长，分母下限为 8 步。按步扣费的规则将三项各减同一笔预计成本。仅用加权失败方差的规则沿用未扣费的边际分数。把所有来源的边际分数一起从大到小排序，最多取 24 份正值。并列时按旧的来源次序，再按副本次序。任一来源的首份必排在它的后续份额之前，因此入选来源必在原二分名单里。这个论证针对同一规则，不允许用旧打分的后缀补另一套规则缺测的来源。
""")
    print('## 名额如何变化\n')
    print('初筛按原名单最后一名的正分，名额未满时按零。统计第三路、第四路严格超过初筛线的来源数，最终名额由全部边际分数合排确定。“让出”指原先二分、现在只留原道的来源。\n')
    print('| 规则 | 原二分来源 | 三路过线 | 四路过线 | 让出 | 最终两路 | 最终三路 | 最终四路 | 使用副本数 | 用到三路及以上的名单数 / 128 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for k in z['names']:
        a=d['counts'][k]
        v=a['retained']
        print('| '+NAMES[k]+' | '+' | '.join(f'{x:,}' for x in [sum(v),*a['threshold'],*v,v[1]+2*v[2]+3*v[3],a['panels'][0]])+' |')
    print(r"""
## 固定仿真步数下的推算

若最终分到 $m$ 路，对同一份成对观测，只把实测节省量乘 $2(1-1/m)$，把实测两条后缀的平均长度乘 $m-1$。令 $G,D$ 为按全部开局平均的节省量和额外步数，$V,C$ 为不分裂参照的方差与时长。比较 $(C+D)(V-G)/(CV)-1$。前两列数值均相对不分裂，最后一列按多路方案减原二分，负值有利。
""")
    print('| 规则 | 原二分 | 最多四路 | 多路减二分 |')
    print('|---|---:|---:|---:|')
    for k in z['names']:
        print('| '+NAMES[k]+' | '+' | '.join(fmt(z['differences'][k][v]) for v in ['binary','multi','delta'])+' |')
    print(f"\n按决策时点分层，每层 16 个双卡批次。配对重抽 10,000 次，每对后缀只按所在批次参与。括号内为本表 {z['family']} 项同时 95% 区间，最大标准化偏差的 95% 分位数为 {z['multiplier']:.3f}。范围与先前的二分报告不同，二分的点估计已逐项对齐。")
    print('\n| 规则 | 二分额外步数 | 多路额外步数 | 二分节省量 | 多路节省量 |')
    print('|---|---:|---:|---:|---:|')
    for k,row in zip(z['names'],z['average'],strict=True):
        c,v,t,g,u,h=row
        print(f'| {NAMES[k]} | {t:.5f} | {u:.5f} | {g:.3f} | {h:.3f} |')
    print('\n上表单位为每个初始开局。真实多路分裂还可能影响并行状态复制、后续可用道和重置节奏。只有同一来源的联合分布不因路数变化、各路边际成本保持不变时，成对测量才支持上述推算。这里不推断训练成功率。')
    print(f'\n[原始二分汇总]({arm}76formal.json) · [推算](multi{arm}76.json) · [分配](multi_cost.py) · [统计](multi_report.py) · [枚举测试](test_multi_cost.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]),sys.argv[2])
