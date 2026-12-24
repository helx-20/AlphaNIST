"""Report the prespecified direct comparison separately from the broader family."""
import json,sys
from pathlib import Path
import numpy as np
from expand_report import CODE,FITTED,PIN,POLICY
from cycle_recheck import COST
from cycle_rule import POP
from price_pair import ARMS,NAMES,infer,TIMES,METHODS,BINS

LABEL=('比值 24','比值 48','差值 24')
PAIRS=('差值 24 − 不分裂','差值 24 − 比值 24','差值 24 − 比值 48')


def read(root):
    x=json.loads((root/'expand76formal.json').read_bytes())
    assert x['version']==CODE and x['price']==COST and x['mode']=='formal'
    assert (x['policy'],x['center'],x['head'])==(POLICY,PIN,FITTED)
    assert len(x['source'])==512 and x['n']==256
    assert [q['index']*2+q['rank'] for q in x['source']]==list(range(16000,16512))
    b=x['comparison']
    a=np.array(b['measure'])
    v=[0,1,2,3,4,6,7,9,10]
    np.testing.assert_array_equal(a[:,v],np.array(x['measure'])[:,v])
    study=infer(a.reshape(2,32,4,12).transpose(0,2,1,3))
    assert study['defined']==b['stats']['defined']
    if study['defined']:
        assert study['passed']==b['stats']['passed']
        for age in TIMES:
            for kind in METHODS:
                for key in NAMES:
                    p=study['rows'][age][kind][key]
                    q=b['stats']['rows'][age][kind][key]
                    assert set(p)==set(q)
                    for k in p:
                        np.testing.assert_allclose(p[k],q[k],rtol=1.e-9,atol=1.e-10)
    return b


def fmt(r,k='joint'):
    q=f"{r['value']:+.4%}"
    if r['constant']:
        return q+'（无变化）'
    a,b=r[k]
    return q+f' [{a:+.4%}, {b:+.4%}]'


def summary(table,study):
    print('## 相同名额和更高名额的实际占用\n')
    print('每种方法和另一种方法重合时用同一份实测后缀。每卡各有 3,840 个候选开局，四个时点各 64 个双卡批次，共 1,966,080 个开局。额外步数取原道和副本到各自第一次终止的步数平均。\n')
    print('| 名单 | 实际对数 | 额外步数 | 平均步数 | 每步节省 | 占参照步数 | 相对不分裂 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    c,v=study['averages'][-1][:2]
    den=POP*512
    for key,label in zip(ARMS,LABEL,strict=True):
        h=table['groups'][key]
        n,d,g=h['n'],h['d'],h['raw']
        net=f'{(1+d/(c*den))*(1-g/(v*den))-1:+.4%}' if study['defined'] else '—'
        cost=f'{d/n:.2f}' if n else '—'
        benefit=f'{g/d:.2f}' if d else '—'
        print(f'| {label} | {n:,} | {d:,.1f} | {cost} | {benefit} | {d/(den*c):.4%} | {net} |')
    print('\n比值 48 是提前约定的补充比较。实际成本按上表计算，其名额是差值 24 的两倍。\n')
    print('| 相对差值 24 的比值名单 | 重合 | 比值独有 | 差值独有 | 独有步数差 | 独有节省量差 |')
    print('|---|---:|---:|---:|---:|---:|')
    for arm,name in zip(ARMS[:2],LABEL[:2],strict=True):
        a,b,cost=[table['overlap'][arm][k] for k in BINS]
        print(f"| {name} | {a['n']:,} | {b['n']:,} | {cost['n']:,} | {cost['d']-b['d']:+,.1f} | {cost['raw']-b['raw']:+,.1f} |")
    print('\n末两列为差值法减比值法，按共同来源逐项抵消，另已逐任务和逐结局复核。在计算净变化时，成本与节省量相乘，仍使用各自的完整名单。\n')
    if not study['defined']:
        return
    print('## 成本和收益来自哪些终局\n')
    print('| 名单 | 两路结果 | 对数 | 实测步数 | 估计节省量 | 对总变化的贡献 |')
    print('|---|---|---:|---:|---:|---:|')
    for key,label in zip(ARMS,LABEL,strict=True):
        group=table['groups'][key]
        z=group['d']/den
        total=0.
        for name,r in zip(('两路成功','一成一败','两路失败'),group['end'],strict=True):
            term=(v*r['d']-(c+z)*r['raw'])/(den*c*v)
            total+=term
            print(f"| {label} | {name} | {r['n']:,} | {r['d']:,.1f} | {r['raw']:,.0f} | {term:+.4%} |")
        np.testing.assert_allclose(total,(1+z/c)*(1-group['raw']/(den*v))-1,atol=1.e-10)
    print('\n终局分类仅用于事后描述。按该方法的总成本给各类分摊交叉项，三类相加为表中的完整净变化，定义见[影响分析](FORK_INFLUENCE_CN.md)。\n')


def render(root):
    u=read(root)
    s=u['stats']
    print('# 给定相同的分裂名额，先扣除续跑成本有帮助吗？\n')
    if s['defined']:
        r=s['rows']['all']['raw']
        desc='通过' if s['passed'] else '未通过'
        print(f"**{desc}预定的单项检验。** 差值 24 减比值 24 为 {fmt(r['price24_ratio24'],'single')}。方括号内为按卡组和时点分层、双卡批次配对重抽的单项 95% 区间。负数有利于差值法。\n")
    else:
        print('参照方差存在非正值，不报告比率结论。\n')
    print('沿用同一份预测，差值法从预期节省量中扣除预计步数乘 89.64052，最多只取 24 个正分。比值法除以预计步数，下限为 8 步。两者均按开局权重平方计算预期节省。方法和主比较见[采集前计划](FORK_RECHECK_CN.md)。\n')
    summary(u['by_age']['all'],s)
    if s['defined']:
        print('## 计入模拟成本的方差变化\n')
        print('以下 30 项共用同时 95% 区间。按 10,000 次重抽的最大标准化偏差计算，原梯度与固定 Adam 分母缩放使用相同名单。缩放只改变参数方向权重，未模拟真实更新。\n')
        print('| 选择时刻 | 比较 | 原梯度 | 固定分母缩放 |')
        print('|---|---|---:|---:|')
        for t in ('all',*TIMES[:-1]):
            for k,label in zip(NAMES,PAIRS,strict=True):
                print('| '+('四时点等权' if t=='all' else t+' 步')+' | '+label+' | '+' | '.join(fmt(s['rows'][t][m][k]) for m in METHODS)+' |')
    print('\n本次只测冻结策略，每个开局最多一次选择机会。重复决策、后续采样段的占道和实际成功率斜率需单独验证。\n')
    print('[原名额扩容比较](EXTEND_RESULT_CN.md) · [并集分配](cycle_recheck.py) · [实测汇总](expand76formal.json) · [统计](price_pair.py) · [测试](test_price_pair.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
