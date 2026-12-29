"""Read bound summaries and recheck all shared endpoints against the original ledgers."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np
from force_note import TASKS

REFERENCE=('P','M','MR')
LINKS=(('M','C'),('MR','CR'),('C','CR'),('M','MR'))
NAMES=('首步','2–5 步','第 6 步起','全部')


def read(root,k,arm):
    z=json.loads((root/f'forceSeen{k}{arm}.json').read_bytes())
    assert z['arm']==arm and z['at']==k and z['clock']==['first','two_five','later']
    assert z['units']==['draw','tick'] and z['methods']==['actual','fresh','excess','from_restart']
    assert z['columns']==['fail','safety','contact_lower','contact_upper']
    assert z['full']==['safety','contact'] and z['steps']==1048576000
    keys=[name for name in z['inputs'] if name.endswith('U4000.json')]
    assert len(keys)==(k-84)//4
    for name in keys:
        content=(root/name).read_bytes()
        assert sha256(content).hexdigest()==z['inputs'][name]
        report=json.loads(content)
    assert report['age']==k*1000 and report['model']['sha']==z['actor']
    counts=np.array(z['counts'])
    assert counts.shape==(2,5,3) and (counts[0]>=counts[1]).all() and counts.min()>=0
    assert counts[0].sum()==sum(r['safety'] for r in report['ranks'])
    v=np.array(z['per_ten_thousand'])
    assert v.shape==(2,4,5,3,4) and np.isfinite(v).all() and np.all(v[...,2]<=v[...,3]+1.e-9)
    np.testing.assert_allclose(v[:,0,...,:2]-v[:,1,...,:2],v[:,2,...,:2],atol=1.e-8)
    assert np.all(v[:,2,...,2]>=v[:,0,...,2]-v[:,1,...,3]-1.e-8)
    assert np.all(v[:,2,...,3]<=v[:,0,...,3]-v[:,1,...,2]+1.e-8)
    for j in [0,1,3]:
        assert np.min(v[:,j])>=0 and np.all(v[:,j,...,0]>=v[:,j,...,1]-1.e-9)
        assert np.all(v[:,j,...,1]>=v[:,j,...,3]-1.e-9)
    if arm in REFERENCE:
        h=json.loads((root/f'freshMass103{k}{arm}.json').read_bytes())
        assert h['actor']==z['actor'] and h['inputs']==z['inputs']
        den=np.sum(h['denominators'],1)
        np.testing.assert_array_equal(z['denominator'],den)
        raw=np.array(h['values']).sum((1,3))
        np.testing.assert_allclose(raw[...,3].sum(-1),np.sum([r['mass'] for r in z['ranks']],0))
        check=raw*(10000/den[:,None,None])
        np.testing.assert_allclose(check[...,7:11].sum(-1),v[:,1,...,0].sum(-1))
        np.testing.assert_allclose(check[...,7:10].sum(-1),v[:,1,...,1].sum(-1))
        np.testing.assert_allclose(check[0,:,2],(v[0,0,...,0]-v[0,3,...,0]).sum(-1))
    if arm in ('M','P','C'):
        assert not v[:,3].any()
    return counts[1]*1.e6/z['steps'],v


def bounds(v):
    x,y=v
    assert x<=y+1.e-9
    return f'[{x:+.2f}, {y:+.2f}]'


def diff(earlier,later):
    # Two arms have distinct logs, so these individual extrema can be combined.
    return later-earlier[...,::-1]


def by_window(rows,links):
    print('| 训练数据 | 每百万步超力次数 | 每万次抽签超力 | 其中来自读档 | 折回原库从头开局 | 实际减折回 |')
    print('|---|---:|---:|---:|---:|---:|')
    for a,(exact,t) in rows.items():
        values=t[1,...,2:].sum((1,2))
        print(f'| {a} | {exact.sum():.1f} | '+' | '.join(bounds(values[k]) for k in (0,3,1,2))+' |')
    print('\n折回原库从头开局后，各组每万次的超力变化如下。负数表示减少。\n')
    print('| 差值 | '+' | '.join(NAMES)+' |')
    print('|---|---:|---:|---:|---:|')
    for u,v in links:
        a,b=(rows[m][1][1,1,...,2:] for m in (u,v))
        y=diff(a,b).sum(0)
        print(f'| {v} − {u} | '+' | '.join(bounds(s) for s in [*y,y.sum(0)])+' |')
    print('\n按任务拆开两个直接比较。下表的实际和折回均为各任务对全体每万次抽签的贡献，五项可以相加。\n')
    print('| 差值 | 任务 | 每百万步超力次数变化 | 实际超力变化 | 折回后变化 | 折回后第 2–5 步变化 |')
    print('|---|---|---:|---:|---:|---:|')
    for u,v in links[:2]:
        take=diff(rows[u][1][1,...,2:],rows[v][1][1,...,2:])
        d=rows[v][0]-rows[u][0]
        for i,task in enumerate(TASKS):
            items=[take[0,i].sum(0),take[1,i].sum(0),take[1,i,1]]
            print(f'| {v} − {u} | {task} | {d[i].sum():+.1f} | '+' | '.join(bounds(x) for x in items)+' |')
    print()


def render(root,mode):
    plans={'controls':(REFERENCE,(('P','M'),('M','MR')),(88,92)),
           'main':(('P','M','MR','C','CR'),LINKS,(88,92)),
           'touch':(('MR','CR','B'),(('MR','B'),('CR','B')),(88,))}
    arms,links,ends=plans[mode]
    print('# 训练里见到的超力与折回原库的超力\n')
    print('P 用原库，M 按同一初态曾经成功也曾经失败的频率分配额外训练数据。'
          'C 将超力失败的分数乘三，B 只提高第 2–5 步超力的分数。R 和 B 都允许从上次安全失败前八步重开。\n')
    print('每百万步看全段实际记录。每万次按起步时刻等权，留足 350 步观察机会。'
          '折回一列按抽样概率和是否有档可读校正，估计从原库全程开始时的表现。'
          '方括号给出用现存标志能确定的最小值和最大值，详见[推导和口径](FORCE_SEEN_CN.md)。\n')
    for k in ends:
        rows={m:read(root,k,m) for m in arms}
        print(f'## 从第 {k-4} 千轮训练到第 {k} 千轮\n')
        by_window(rows,links)
        print('训练统计见 '+'、'.join(f'[{m}](forceSeen{k}{m}.json)' for m in arms)+'。\n')
    print('逐局记录给出安全失败，超力只记到卡、初态和重开以来的步数档。'
          '同一次抽签的差先减权重再求界，因此可能比两列端点直接相减更窄。'
          '各项单独取界。范围不含重抽或重复训练的误差。实际多见了超力不能证明训练后超力会减少。')


if __name__=='__main__':
    render(Path(sys.argv[1]),sys.argv[2])
