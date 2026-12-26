"""Publish a step-for-step report only after both halves and original receipts reconcile."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from triple_stats import fit,audit,verify,CAP,AXES,TESTS,WIDTH
from triple_report import SOURCES


def compare(a,b):
    if isinstance(b,dict):
        assert isinstance(a,dict) and set(a)==set(b)
        for k,v in b.items():
            compare(a[k],v)
    elif isinstance(b,list):
        assert isinstance(a,list) and len(a)==len(b)
        for t,v in zip(a,b):
            compare(t,v)
    elif isinstance(b,float):
        np.testing.assert_allclose(a,b,atol=4.e-13,rtol=2.e-11,equal_nan=False)
    else:
        assert type(a)==type(b) and a==b


def read(folder):
    originals={}
    for name,sha in SOURCES.items():
        b=(folder/f'mirror76{name}.json').read_bytes()
        assert sha256(b).hexdigest()==sha
        originals[name]=json.loads(b)
    policy=None
    lock=None
    for mode,start,n,offset in [('pilot',21910,4,0),('fit',21100,96,0),('formal',21196,192,96)]:
        b=(folder/f'triple76{mode}.json').read_bytes()
        r=json.loads(b)
        key='pilot' if mode=='pilot' else 'formal'
        assert (r['mode'],r['count'],r['first'],r['last'],r['source'])==(mode,n,start,start+n-1,SOURCES[key])
        assert r['lock']==lock
        x=np.asarray(r['measure'])
        assert x.shape==(n,WIDTH)
        a=verify(x)
        raw=originals[key]
        np.testing.assert_allclose(x[:,:14],np.asarray(raw['measure'])[offset:offset+n],rtol=2.e-14,atol=1.e-11)
        rec=raw['records'][2*offset:2*(offset+n)]
        assert [(j['index'],j['rank']) for j in rec]==[(i,z) for i in range(start,start+n) for z in [0,1]]
        np.testing.assert_array_equal(a[:,-1,0],np.array([j['union'] for j in rec]).reshape(n,2).sum(1))
        np.testing.assert_array_equal(a[:,-1,1],np.array([j['lengths'][2] for j in rec]).reshape(n,2).sum(1))
        assert (a[:,:,6:8]<=16).all()
        if mode=='fit':
            policy=fit(x)
            lock=sha256(b).hexdigest()
        compare(r['policy'],policy)
        compare(r['stats'],audit(x,policy) if mode=='formal' else None)
    return r


def pct(x):
    q=x['joint']
    v=f"{100*x['value']:+.4f}%"
    if q is None:
        return v+'（退化）'
    precision=6 if min(abs(z) for z in q)<1.e-6 else 4
    return v+f" [{100*q[0]:+.{precision}f}, {100*q[1]:+.{precision}f}]"


def render(r):
    p,s=r['policy'],r['stats']
    k=p['choice']['k']
    d=s['details']
    v=s['values']
    print('# 已经反向配对的开局，值得再走一条独立路吗')
    print()
    if not k:
        print('**拟合段选中了不加第三路。** 继续保留反向二分，未从后两段重新选择。')
    else:
        test=v['k'+str(k)]
        verdict='达到额外收益判据' if s['passed'] else '未达到额外收益判据'
        print(f"**每次最多给 {k} 个来源加第三路，{verdict}。** 与反向二分相比，原始梯度变化 {pct(test['raw'])}，固定 Adam 分母变化 {pct(test['adam'])}。")
    print()
    print(f"若所有来源都增加独立第三路并三路等权，两列相对反向二分的变化为 {pct(v['equal']['raw'])}、{pct(v['equal']['adam'])}。所有差值均除以同一尺度不分裂时的方差，负值表示节省。")
    print()
    print('沿用 72,000 轮冻结策略与原风险开局表。已看过[三条路的二分对照](FORK_MIRROR_RESULT_CN.md)，另做这项探索。在每卡每次真实的反向配对名单上，按动作前预计的节省除以剩余步数排序。前 96 个双卡批确定各档权重及选哪档，后 192 批只评价。')
    print()
    print('## 多走一路的边际变化')
    print()
    print(f"评价段包括 {d['ref']:,} 个参照开局，{d['candidate']:,} 个候选开局和 {d['forks']:,} 个反向配对来源。原两路各带剩下权重的一半。只要第三路权重为正，就计入其实际走到自然终止的所有步数。")
    print()
    print('| 每次最多加几路 | 第三路权重 | 拟合段原始 | 评价段原始 | 评价段固定分母 |')
    print('|---:|---:|---:|---:|---:|')
    for t in p['grid']:
        a=t['k']
        print('| '+' | '.join([str(a),f"{t['s']:.5f}",f"{100*t['delta'][0]:+.4f}%"]+[pct(v['k'+str(a)][z]) for z in AXES])+' |')
    print()
    print('| 其他比较 | 原始梯度 | 固定 Adam 分母 |')
    print('|---|---:|---:|')
    for label,name in zip(TESTS[-4:],['反向二分减不分裂','锁定方案减不分裂','全加三路等权减反向二分','锁定方案减同名单等权']):
        print('| '+' | '.join([name]+[pct(v[label][z]) for z in AXES])+' |')
    print()
    print('## 多付的步数值不值')
    print()
    print('为抵消新增步数，方差节省须超过“反向二分剩余方差 × 第三路占新增后总步数的比例”。下表把实际额外节省和所需节省都除以该尺度的反向二分剩余方差。')
    print()
    print('| 上限 | 新增副本 | 额外步数 | 所需节省 | 原始实际 | 固定分母实际 | 超过一半的时点 | 超过 32 份的时点 | 原限制可容纳 |')
    print('|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for q in d['detail']:
        need=q['d']/(d['L']+q['d'])
        np.testing.assert_allclose(np.array(q['break_even'])/d['R'],need,rtol=1.e-12,atol=1.e-12)
        g=np.asarray(q['gain'])/d['R']
        print(f"| {q['k']} | {q['added']:,} | {q['steps']:,} | {100*need:.4f}% | {100*g[0]:.4f}% | {100*g[1]:.4f}% | {q['half']:,} | {q['cap']:,} | {q['available']:,} |")
    print()
    if k:
        chosen=d['detail'][CAP.index(k)]
        print(f"按拟合段选择的上限 {k}，需要 {chosen['added']:,} 个新增副本。若保留原有两项限制，只能新增 {chosen['available']:,} 个。")
        print()
    print(f"两卡共 {d['ticks']:,} 个检查时点。超出半数和超出 32 份可能同时发生，不能相加。最后一列是两个上限都保留、原反向二分全部不变时，可放下的新增副本数。")
    print()
    cv='无' if s['critical'] is None else f"{s['critical']:.5f}"
    print(f"两列 20 项，其中 {s['defined']} 项未退化。两段内各按双卡批配对重抽 10,000 次，种子 {s['seed']}，同时 95% 区间临界倍数 {cv}。假设三路边际同分布，忽略不同开局的协方差。未模拟借道后开局流的变化，也没有同批把这些空道分给其他来源做二分的对照。不能由此判断训练斜率。")
    print()
    print('[分析约定](FORK_TRIPLE_CN.md) · [拟合与选择](triple76fit.json) · [评价与区间](triple76formal.json)')


if __name__=='__main__':
    render(read(Path(sys.argv[1])))
