"""Audit the published proposal totals independently of the simulator, then report all 24 intervals."""
from pathlib import Path
import json,sys
import numpy as np
from proposal_draw import PILOT,FORMAL,OLD,NEW,FIRST,evidence,eligible
from proposal_report import CODE,PREV
from proposal_interaction import LIMITS,AXES,NAMES,inference
from stream_note import match,digest
from capacity_report import signed_record

TITLES=('不分裂时换表','上限 16 时换表',*[f'新表加分裂 {k}' for k in LIMITS],
        *[f'分裂节省量之差 {k}' for k in LIMITS],'同批反向换算的换表差','反算旧表减旧表实测')
WORDS={'better':'有利','worse':'不利','conflicting':'两个尺度冲突','uncertain':'未分出'}
ORDER=('both16','within16','interaction16')


def records(data,old,seen,pilot=False,*,alternative=None):
    start,blocks,code,actual=(PILOT,FORMAL,CODE,NEW) if alternative is None else alternative
    ids=list(range(start,start+4)) if pilot else [j for _,i in blocks for j in range(i,i+96)]
    assert data['mode']==('pilot' if pilot else 'formal') and data['count']==len(ids)
    assert data['version']==code and old['version']==PREV
    assert data['actual']==actual and data['original']==OLD and data['backward']=='highest'
    for k in ('policy','table','head','fit','pin','material','source','early','arms','nets','decision','center','risk',
              'refit','holdout','window','times','checks','horizon'):
        assert data[k]==old[k],k
    assert data['source']=='new8' and data['early']==8 and data['arms']==[f'cap{k}' for k in LIMITS]
    r=data['records']
    assert [(u['index'],u['rank']) for u in r]==[(i,j) for i in ids for j in range(2)]
    for k in ('file','initial','rng'):
        values={u[k] for u in r}
        assert len(values)==len(r) and seen[k].isdisjoint(values)
        seen[k].update(values)
    m=np.asarray(data['measure'])
    assert m.shape==(len(ids),17) and np.isfinite(m).all() and (m[:,[0,4]]>=0).all()
    if alternative is None:
        rev=np.asarray(data['reverse'])
        assert rev.shape==(len(ids),5) and np.isfinite(rev).all() and (rev>=0).all()
        assert (rev[:,3]**2<=m[:,0]*rev[:,4]+1.e-6).all()
    else:
        assert 'reverse' not in data
    for col,k in ((0,'reference'),(4,'new')):
        np.testing.assert_array_equal(m[:,col],[r[j][k]+r[j+1][k] for j in range(0,len(r),2)])
    d=data['detail']
    for k,h in [('reference','reference'),('openings','new'),('union','union'),('quota','quota')]:
        assert d[k]==sum(u[h] for u in r)
    assert data['window']==[352,416] and data['times']==list(range(352,416,8))
    total=m.sum(0)
    for i,key in enumerate(data['arms']):
        item=d['schedules'][key]
        assert item['n']==sum(u['counts'][i] for u in r)
        assert item['limit']==len(r)*8*LIMITS[i]
        assert item['n']+item['short']+item['blocked']==item['capacity']==item['limit']-item['lack']
        assert item['real'][0]==sum(item['steps'])/2 and item['capacity']<=d['quota']
        np.testing.assert_allclose(total[5+i*3:8+i*3],item['real'],rtol=1.e-9,atol=1.e-7)
        for name in ('by_phase','by_task','by_age'):
            g=item[name]
            assert sum(x['n'] for x in g)==item['n']
            np.testing.assert_allclose(np.sum([x['real'] for x in g],0),item['real'],rtol=1.e-9,atol=1.e-7)
    if pilot:
        assert data['stats'] is None and data['trial'] is None and data['max_gap']<.001
        lookup={(t['index'],t['rank']):t for t in r}
        proofs=data['proofs']
        for u in proofs:
            z=lookup[u['index'],u['rank']]
            assert signed_record({k:v for k,v in u.items() if k not in ('index','rank','gpu')},z)==u
        assert len({(t['index'],t['rank'],t['t']) for t in proofs})==len(proofs)
        assert {(t['index'],t['rank']) for t in proofs if not t['both_zero']}==set(lookup)
        assert max(t['full_relative'] for t in proofs if not t['both_zero'])==data['max_gap']
    return m if alternative is not None else np.column_stack((m,rev))


def reconcile(a,b,s):
    assert a.shape==(288,17) and b.shape==(288,22)
    calc=inference(a,b)
    match(calc,s)
    if not s['defined']:
        return
    assert tuple(s['rows'])==NAMES and tuple(s['main'])==ORDER
    assert s['invalid']==0
    # Independently reconstruct all numerator products from the summed ledgers.
    vec=[]
    for t in (a.sum(0),b.sum(0)):
        base=t[1:4]/t[0]
        extra=t[5:17].reshape(4,3)/t[4]
        vec.append((base[0]*base[1:],np.array([(base[0]+x[0])*(base[1:]-x[1:]) for x in extra])))
    (old,total),(new,measured)=vec
    x=b.sum(0)
    reverse=x[17]*x[18:20]/x[0]**2
    direct=np.stack([new-old,measured[2]-total[2],*(measured-new),
                     *((old-total)-(new-measured)),new-reverse,reverse-old])/old
    np.testing.assert_allclose(direct,[[v[k]['value'] for k in AXES] for v in s['rows'].values()],atol=1.e-11)
    np.testing.assert_allclose(direct[1],direct[0]+direct[8],atol=1.e-11)
    np.testing.assert_allclose(direct[0],direct[-1]+direct[-2],atol=1.e-11)
    for k in ORDER:
        g=s['rows'][k]
        lo,hi=(g[axis]['joint'] for axis in AXES)
        flag=s['main'][k]
        if lo[1]<0:
            assert flag==('conflicting' if hi[0]>0 else 'better')
        elif lo[0]>0:
            assert flag==('conflicting' if hi[1]<0 else 'worse')
        else:
            assert flag=='uncertain'


def inspect(folder):
    gate=digest(folder/'moment76both.json')
    both=evidence(folder/'moment76both.json',gate)
    eligible(evidence(folder/'moment76review.json',FIRST),both)
    source=both['data']['holdout']['sha']
    old=evidence(folder/'capacity76formal.json',source)
    assert old['mode']=='formal' and old['count']==288
    assert old['decision']==both['data']['review']['sha']==digest(folder/'trial76formal.json')
    fresh=json.loads((folder/'proposal76formal.json').read_bytes())
    seen={k:set() for k in ('file','initial','rng')}
    for fn in ('capacity76formal.json','stream76formal.json','trial76formal.json'):
        t=json.loads((folder/fn).read_bytes())
        for k in seen:
            assert len(t['records'])==576
            values={u[k] for u in t['records']}
            assert len(values)==576 and values.isdisjoint(seen[k])
            seen[k].update(values)
    for d in (evidence(folder/'proposal76pilot.json',fresh['trial']),fresh):
        assert d['gate']==gate and d['old_report']==source
        b=records(d,old,seen,d is not fresh)
    reconcile(np.asarray(old['measure']),b,fresh['stats'])
    return old,fresh


def ci(r):
    a,b=r['joint']
    return f"{r['value']:+.3%} [{a:+.3%}, {b:+.3%}]"


def summary(s):
    if not s['defined']:
        return ['区间计算无效，本次不作判断。']
    outcomes=('加分裂后换表','新表上加分裂','换表对分裂节省量的影响')
    lines=['## 三个问题，分开判读','',
           '每次最多二分 16 个来源。下表及完整差值表都用旧表不分裂的指标作分母。负值表示指标降低，第三行负值表示换表后分裂多省。','',
           '| 问题 | 原始梯度 | 固定 Adam 分母 | 按预先条件判断 |','|---|---|---|---|']
    for key,title in zip(ORDER,outcomes,strict=True):
        g=s['rows'][key]
        lines.append(f"| {title} | {ci(g['raw'])} | {ci(g['adam'])} | {WORDS[s['main'][key]]} |")
    lines.extend(['','原始梯度同时区间完全低于零、且固定分母没有明确变差才判有利。反向条件判不利。固定分母仅近似参数更新的尺度。','',
                  '## 24 项同时 95% 区间','',
                  '| 序号 | 对照 | 原始梯度 | 固定 Adam 分母 |','|---:|---|---|---|'])
    for i,(name,r) in enumerate(zip(TITLES,s['rows'].values(),strict=True),1):
        lines.append(f"| {i} | {name} | {ci(r['raw'])} | {ci(r['adam'])} |")
    lines.extend(['','第 2 行等于第 1 行加第 9 行。第 1 行等于第 11 行加第 12 行。第 11 行只用新表参照道，把同一批开局反向换算成旧表。第 12 行还包含独立抽样的波动和实际开局条件的差异，不能单独解释为换算偏差。','',
                  '## 两张表各自的成本','',
                  '本节用各表自己的不分裂指标作分母。副本步数项取双路长度均值，再按候选新开局摊薄。收益项包含前缀与后缀的交叉项。','',
                  '| 表 | 上限 | 多用步数 D/C | 节省原始矩 G/V | 本表原始指标变化 | 本表固定分母指标变化 |',
                  '|---|---:|---:|---:|---:|---:|'])
    for k,name in [('old','旧'),('new','新')]:
        t=s[k]
        for i,n in enumerate(LIMITS):
            lines.append(f"| {name} | {n} | {t['D_over_C'][i]:.3%} | {t['G_over_V'][i][0]:.3%} | {t['relative'][i][0]:+.3%} | {t['relative'][i][1]:+.3%} |")
    r=s['reverse']
    lines.extend(['',f"反向换算权重的均值为 {r['mean']:.6f}，按权重和的平方除以平方和折算为 {r['effective']:,.0f} 局。独立分段重抽 10,000 次，24 项临界倍数为 {s['critical']:.5f}。"])
    return lines


def render(old,fresh):
    lines=['# 改变初态抽样后，分裂能再省多少方差','',
           '本页比较第 72,000 轮冻结策略在相同仿真步数下的策略梯度方差指标。用[两批留出换算](PROPOSAL_MOMENT_RESULT_CN.md)通过后锁定的初态概率实际抽样，五任务合在一起，目标保持五任务等权。沿用同一个重训分裂头、计价系数和中心。','',
           '两批都用相同前向设置。旧表沿用原反传精度，新表只在求导时改用完整单精度。短测中发现的误差及被排除的版本见[精度复核](PROPOSAL_PRECISION_CN.md)。两批直接相减仍含这项实现差异。','']
    lines.extend(summary(fresh['stats']))
    lines.extend(['','## 实际采集','',
                  '| 表 | 双卡批 | 候选新开局 | 参照开局 | 去重副本 | 上限 16 实分 | 上限 32 实分 |',
                  '|---|---:|---:|---:|---:|---:|---:|'])
    for d,name in [(old,'旧'),(fresh,'新')]:
        a=d['detail']
        rows=a['schedules']
        lines.append(f"| {name} | {d['count']} | {a['openings']:,} | {a['reference']:,} | {a['union']:,} | {rows['cap16']['n']:,} | {rows['cap32']['n']:,} |")
    lines.extend(['','新旧两批使用独立的随机流，各自保留三段，每段 96 个双卡批。每批内所有名额共用原道和重复入选的副本。旧表原件参与过是否增加新表测试的判断，同时区间未包含这层筛选、共享中心的估计或重新训练的波动。两批直接比较若未分出，不能据此认定两表相同。这里只检验方差指标，实际成功率仍以续训评测为准。','',
                  '[方案](PROPOSAL_SPLIT_CN.md) · [短测](proposal76pilot.json) · [正式数据](proposal76formal.json) · [复算](proposal_report.py) · [区间](proposal_interaction.py)'])
    return '\n'.join(lines)


if __name__=='__main__':
    print(render(*inspect(Path(sys.argv[1]))))
