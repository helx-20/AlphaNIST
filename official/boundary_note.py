"""Verify the three separate records and render held-out, paired, fixed-step contrasts."""
import json,sys
from pathlib import Path
from hashlib import sha256
import numpy as np
from boundary_stats import infer,AXES,KEYS,ARMS
from boundary_report import CODE,NEW,MODEL,CENTER

INDEX={'pilot':(24910,4),'fit':(24100,96),'formal':(24100,288)}


def validate(folder):
    data={}
    prior={}
    for phase,(begin,n) in INDEX.items():
        b=(folder/f'boundary76{phase}.json').read_bytes()
        z=json.loads(b)
        assert z['prior']==prior and z['mode']==phase and z['count']==n
        assert (z['version'],z['actual'],z['refit'],z['center']['sha'])==(CODE,NEW,MODEL,CENTER)
        assert z['window']==[352,384] and z['cap']==128 and z['ref']==640 and z['end']==768
        assert [(r['index'],r['rank']) for r in z['records']]==[(i,j) for i in range(begin,begin+n) for j in range(2)]
        assert len({r['file'] for r in z['records']})==2*n
        data[phase]=z
        prior[phase]=sha256(b).hexdigest()
    x=data['formal']
    a=data['pilot']
    f=data['fit']
    assert 0<=a['max_gap']<.001 and a['proofs'] and not f['proofs'] and not x['proofs']
    assert not {r['rng'] for r in a['records']}.intersection(r['rng'] for r in x['records'])
    assert len({r['rng'] for r in x['records']})==576
    assert f['records']==x['records'][:192] and f['fit']==x['fit']
    assert f['fit']['reference']==sum(r['reference'] for r in f['records'])
    d=x['held']
    rec=x['records'][192:]
    assert d['reference']==sum(r['reference'] for r in rec)
    assert d['openings']==sum(r['starts'] for r in rec)
    cards=np.asarray(d['cards'])
    cap=np.asarray(d['capacity'])
    assert cards.shape==(384,5) and cap.shape==(384,2,3) and (cap>=0.).all()
    expected=[[r['fresh'],r['positive'],r['low'],r['kept'],min(r['fresh'],r['kept'])] for r in rec]
    np.testing.assert_array_equal(cards,expected)
    np.testing.assert_array_equal(np.minimum(cards[:,1],128),cards[:,3])
    np.testing.assert_array_equal(cards.sum(0),d['available'])
    np.testing.assert_allclose(cap.sum(0),d['extra'])
    assert (cap[:,:,0]<=cards[:,2:3]*.5+1.e-9).all() and (cap[:,:,1]<=cards[:,3:4]-cards[:,4:]+1.e-9).all()
    np.testing.assert_allclose(cap[:,:,0],cap[:,:,1]+cap[:,:,2],atol=1.e-9)
    u=np.asarray(d['measure'])
    assert u.shape==(192,23)
    np.testing.assert_array_equal(u[:,[0,7]],np.array([[v['reference'],v['starts']] for v in rec]).reshape(192,2,2).sum(1))
    s=d['stats']
    assert s['valid'] and s['reps']==10000 and s['seed']==7625381 and s['family']==20
    b=infer(u)
    assert b['passed']==s['passed'] and b['degenerate']==s['degenerate']
    np.testing.assert_allclose(b['critical'],s['critical'],atol=1.e-9)
    for key in KEYS:
        for axis in AXES:
            v=s['differences'][key][axis]
            truth=b['differences'][key][axis]
            for field in ('value','se','joint'):
                if truth[field] is None:
                    assert v[field] is None
                else:
                    np.testing.assert_allclose(v[field],truth[field],atol=1.e-11,rtol=1.e-8)
    for k in ARMS:
        for key,val in b['detail'][k].items():
            np.testing.assert_allclose(s['detail'][k][key],val,rtol=1.e-11)
    np.testing.assert_allclose(b['uniform'],s['uniform'],rtol=1.e-11)
    p=d['profile']
    for i,name in enumerate(('continuous','binary')):
        note=p['impact'][name]
        assert note['ceiling']<=2. and note['weight_max']<=2.09608*2
        assert sum(q['n'] for q in p['bins'])==note['raw']['count']==note['adam']['count']
        np.testing.assert_allclose([note['saved'],note['raw']['signed'],note['adam']['signed']],
                                   u[:,11+3*i:14+3*i].sum(0),rtol=1.e-10,atol=1.e-8)
    return x,a,prior


def pct(x):
    return '无正项' if x is None else f'{100*x:.2f}%'


def interval(v):
    a=v['value']*100
    if v['joint'] is None:
        return f'{a:+.3f}%（退化）'
    l,h=v['joint']
    return f'{a:+.3f}% [{100*l:+.3f}, {100*h:+.3f}]'


def render(x,a,sig):
    d=x['held']
    s=d['stats']
    table=s['differences']
    item=s['detail']
    fit=x['fit']
    prof=d['profile']
    result='满足预先登记的联合收益条件' if s['passed'] else '没有满足预先登记的联合收益条件'
    print('# 在 PPO 段末让出低分道，能否进一步降低方差？')
    print()
    print(f"**{result}。** 固定仿真步数，对照只借新道的分裂，允许提前让位并把空道交给正分源，原始梯度的变化为 {interval(table['E-B']['raw'])}，固定 Adam 分母为 {interval(table['E-B']['adam'])}。负数表示下降，方括号是全部 20 项的同时 95% 区间。")
    print()
    print('使用同一份第 72,000 轮开熵策略和十档开局表，每局最多一次机会。每个 PPO 段有 32 步，在段末只看已经走了 8 至 32 步的新开局。高分源最多测 128 个，每个多走一路。对合格的非正分开局，用另一个模型预测继续跑的代价。用新权重只影响下一段开始的后缀。')
    print()
    print('## 哪一项产生了差距')
    print()
    print('| 比较 | 原始梯度 | 固定 Adam 分母 |')
    print('|---|---:|---:|')
    titles=['B 只借新道','C 只提前让位','D 提前让位，分裂仍只借新道','E 让出的道也可分裂','F 与 E 同规则，继续概率只取一半或全部',
            '**E 减 B，允许提前让位**','E 减 C，加上分裂','E 减 D，给更多正分源让位','E 减 F，连续选择概率','E 相对均匀开局且不分裂']
    for k,t in zip(KEYS,titles,strict=True):
        print('|',t,'|',interval(table[k]['raw']),'|',interval(table[k]['adam']),'|')
    print()
    print('A 是十档表不分裂。前五行均与 A 比较，接下来四行的差也以 A 为分母。最后一行只对均匀开局且不分裂的基准做概率换算，无法照此还原换表后的分裂名单。按[原方案](BOUNDARY_CN.md)，E 减 B、E 减 A、E 减 C 均须在原始列的上端小于零，固定 Adam 列的下端不大于零。')
    print()
    print('## 腾出的道去了哪里')
    print()
    n,h,l,k,b=d['available']
    print(f"留出 {d['openings']:,} 个候选开局和 {d['reference']:,} 个参照开局，含未活到决策时刻的开局。384 次单卡检查共遇到 {n:,} 个新道、{h:,} 个合格正分源、{l:,} 个合格非正分道。实测 {k:,} 对后缀。只借新道可分裂 {b:,} 次。")
    print()
    print('| 方案 | 预计让出 | 用来增加副本 | 可开新局 | 预计副本合计 |')
    print('|---|---:|---:|---:|---:|')
    for name,vals in zip(('E','F'),d['extra'],strict=True):
        total,added,left=vals
        print(f'| {name} | {total:,.1f} | {added:,.1f} | {left:,.1f} | {b+added:,.1f} |')
    print()
    print('逐道独立掷币。只在同卡同刻计算可用道数的分布，用各名次拿到副本的概率乘实测梯度收益和步数。未被用来分裂的退道也计入让位代价。下表中的参照成本和新增二阶矩按参照开局归一，副本成本与节省按候选开局归一。')
    print()
    print('| 方案 | 省下的步数 | 副本步数 | 新增二阶矩占比，原始 / Adam | 副本节省占比，原始 / Adam |')
    print('|---|---:|---:|---:|---:|')
    base=np.array(item['A']['unit'])
    for key in ARMS[1:]:
        z=item[key]
        lo=np.array(z['low'])
        hi=np.array(z['high'])
        fmt=lambda a:' / '.join(pct(t) for t in a[1:]/base[1:])
        print(f'| {key} | {lo[0]:.4f} | {hi[0]:.4f} | {fmt(lo)} | {fmt(hi)} |')
    print()
    print(f"原参照平均 {base[0]:.3f} 步。按调整后的平均步数乘调整后的方差迹计算总指标。")
    print()
    print('## 提前让位的代价')
    print()
    print(f"前 96 个双卡批用 {fit['eligible']:,} 个合格非正分参照开局拟合。表中比值是加权后缀二阶矩除以余步和对应的拟合段每步价格。按原始梯度预测值分档，越小越适合让位，两列使用同一批选择。")
    print()
    print('| 预测范围 | 参照开局 | 余步 | 预测均值 | 实测原始 | 实测 Adam |')
    print('|---|---:|---:|---:|---:|---:|')
    for name,row in zip(('小于 0.25','0.25 至 0.5','0.5 至 1','1 及以上'),prof['bins'],strict=True):
        cells='— | — | —' if not row['steps'] else ' | '.join(f'{y:.4f}' for y in [row['predicted'],*row['actual']])
        print(f"| {name} | {row['n']:,} | {row['steps']:,} | {cells} |")
    print()
    for label,k in [('E','continuous'),('F','binary')]:
        v=prof['impact'][k]
        print(f"- {label} 在 {v['affected']:,} 个参照开局降低继续概率。对所有合格非正分开局，继续时权重倍率均值 {v['multiplier']:.3f}，最大 {v['ceiling']:.3f}，计入开局权重后的最大值 {v['weight_max']:.3f}。额外二阶矩正贡献最高的 1% 开局占原始列 {pct(v['raw']['share'])}、Adam 列 {pct(v['adam']['share'])}。")
    print()
    print('最高 1% 以所有合格非正分参照开局为分母，向上取整，按各列自身的正贡献排序。二阶矩由两份独立中心的交叉内积估计，分组中可能出现小的负估计值，总账保留符号。')
    print()
    print('## 适用范围')
    print()
    print('冻结对照只计算一次边界决策。没有改变真实训练，不包含下一段策略变化、重置竞争、吞吐、PPO 小批次优化或成功率效应。区间以拟合模型固定为条件，在两个留出段内分别按双卡批配对重抽一万次。')
    print()
    print(f"短测最大反向相对误差 {a['max_gap']:.6g}。正式 96 批拟合，192 批留出，拟合输入和树结构在读取留出前核对。")
    print()
    print(' · '.join(f'[{label} {sig[k][:8]}](boundary76{k}.json)' for k,label in
                     (('pilot','短测'),('fit','拟合'),('formal','留出'))))
    print()
    print('[协议](BOUNDARY_CN.md) · [选源](boundary_order.py) · [贡献](boundary_scores.py) · [复算](boundary_report.py) · [入选概率](boundary_rule.py) · [联合区间](boundary_stats.py)')


if __name__=='__main__':
    render(*validate(Path(sys.argv[1])))
