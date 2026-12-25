"""Reconstruct the four-way result from paired card aggregates, including the interaction."""
from pathlib import Path
import json,sys
import numpy as np
from stream_note import digest,match,interval,pct,fraction,cell,CATEGORIES,TASKS
from stream_stats import normalize,tag,AGES,METRICS,GROUPS
from stream_order import CLOCK,END,FIRST,STOP
from refit_report import CENTER,CODE,MODEL,LOG,HOLD,FORMAL,signed_record
from refit_stats import PAIRS,PHASE,NAMES,attribute,inference


LABEL=('旧32','旧8','新32','新8','不分裂')


def verify(z):
    pilot=z['mode']=='pilot'
    assert z['mode'] in ('pilot','formal') and z['count']==(4 if pilot else 288)
    assert z['version']==CODE and z['decision']==MODEL and z['early']==8
    assert z['refit']==LOG and z['holdout']==HOLD and z['center']['sha']==CENTER
    assert z['times']==list(CLOCK) and z['window']==[FIRST,STOP] and z['horizon']==END
    assert tuple(z['arms'])==NAMES
    d=z['detail']
    assert tuple(d['groups'])==GROUPS and tuple(d['ages'])==AGES and tuple(d['phase'])==PHASE
    assert d['parts']==['suffix','prefix','cross']
    records=z['records']
    ids=list(range(13910,13914)) if pilot else [t for _,n in FORMAL for t in range(n,n+96)]
    assert [(v['index'],v['rank']) for v in records]==[(t,j) for t in ids for j in (0,1)]
    for key in ('initial','rng','file'):
        assert len({r[key] for r in records})==len(records)
    for k,h in [('reference','reference'),('openings','new'),('union','union'),('quota','quota')]:
        assert d[k]==sum(r[h] for r in records)
    assert 0<d['quota']<=len(records)*16*8
    data=np.array(z['measure'])
    assert data.shape==(len(ids),17)
    y=normalize(data.sum(0))
    np.testing.assert_allclose(y,d['mean'],rtol=1.e-9,atol=1.e-10)
    assert np.isfinite(y).all() and y[0]>0
    for j in range(len(ids)):
        for col,k in [(0,'reference'),(4,'new')]:
            assert data[j,col]==sum(u[k] for u in records[j*2:j*2+2])
    entries=d['schedules']
    diag=np.diag(d['overlap'])
    parts={'by_phase':len(PHASE),'by_task':len(TASKS),'by_age':len(AGES)-1}
    for i,m in enumerate(NAMES):
        s=entries[m]
        assert s['n']+s['short']+s['blocked']==d['quota']
        assert s['n']==diag[i]==sum(t['counts'][i] for t in records)
        np.testing.assert_allclose(np.array(s['real'])/d['openings'],y[3+3*i:6+3*i])
        for key,n in parts.items():
            assert len(s[key])==n and sum(u['n'] for u in s[key])==s['n']
            for v in ('steps','real','pred','parts','both'):
                np.testing.assert_allclose(np.sum([q[v] for q in s[key]],0),s[v],rtol=1.e-9,atol=1.e-5)
            for k,r in enumerate(s[key]):
                assert r['real'][0]==sum(r['steps'])/2
                np.testing.assert_allclose(np.sum(r['parts'],1),r['real'][1:],rtol=1.e-9,atol=1.e-6)
                np.testing.assert_allclose(r['pred'],r['both'][i//2],rtol=1.e-9,atol=1.e-6)
                if key=='by_phase' and k==0:
                    np.testing.assert_allclose(np.array(r['parts'])[:,1:],0,atol=1.e-6)
    for i,j in PAIRS:
        delta=d['changes'][tag(NAMES,i,j)]
        for key in parts:
            b=np.array([[v['real'] for v in entries[m][key]] for m in NAMES])
            match(delta[key],attribute(y,i,j,(b[i]-(b[j] if j>=0 else 0.))/d['openings']))
        if j>=0:
            a=np.array(delta['movement'])
            assert a.shape==(5,8) and a[0,0]==d['overlap'][i][j]==d['overlap'][j][i]
            np.testing.assert_array_equal(a[0,2:5],a[0,5:])
            np.testing.assert_array_equal(a[:3,0],a[:3,1])
            assert a[3,1]==a[4,0]==0 and a[:,0].sum()==diag[i] and a[:,1].sum()==diag[j]
            match(delta['by_group'],attribute(y,i,j,(a[:,2:5]-a[:,5:])/d['openings']))
    if pilot:
        assert z['max_gap']<.001 and z['stats'] is None
        look={(r['index'],r['rank']):r for r in records}
        for u in z['proofs']:
            r=look[u['index'],u['rank']]
            assert u['gpu']==r['gpu'] and signed_record({k:v for k,v in u.items() if k not in ('index','rank','gpu')},r)==u
        assert len({(g['index'],g['rank'],g['t']) for g in z['proofs']})==len(z['proofs'])
        assert {(g['index'],g['rank']) for g in z['proofs'] if not g['both_zero']}==set(look)
        assert max(g['full_relative'] for g in z['proofs'] if not g['both_zero'])==z['max_gap']
    else:
        stats=inference(data.reshape(3,96,17))
        match(stats,z['stats'])
        assert stats['family']==11
    return d


def comparison(i,j):
    return LABEL[i]+'减'+LABEL[j]


def result_rows(d):
    labels=[(tag(NAMES,i,j),comparison(i,j)) for i,j in PAIRS]+[('interaction','交互项')]
    for key,title in labels:
        yield title,[d.get(k,{}).get('differences',{}).get(key,{}) for k in METRICS]

def render(z):
    d=verify(z)
    s=z['stats']
    c,v,_=d['mean'][:3]
    entries=d['schedules']
    stats=s['scales']
    main='new8_minus_old32'
    print('# 更换分裂打分器与提前检查的联合验证')
    print()
    row=stats.get('raw',{}).get('differences',{}).get(main,{})
    print(f"**主比较为新8减旧32，等步数的原始梯度方差变化为 {interval(row)}。** 负值表示方差更小。")
    print()
    if s['viable'] is None:
        print('未满足构造全部区间的条件，本次不选训练候选。')
    elif not s['viable']:
        print('没有方案通过[预定的替换条件](REFIT_CN.md)。')
    else:
        print('通过[预定的替换条件](REFIT_CN.md)的有'+'、'.join(LABEL[NAMES.index(m)] for m in s['viable'])+
              '，按相对旧32的区间上端选出 **'+LABEL[NAMES.index(s['best'])]+'** 作为训练候选。')
    print()
    print('旧版与新版都在动作采样前按预测方差节省量减去步数代价排序。数字 8 和 32 表示从第几步起可以分裂，上限均为 128 步。冻结的是同一份 72,000 轮不分裂策略。新版更换了拟合数据和年龄特征的下界。这里测量固定策略下的方差近似，是否能加快学习还要看真实训练。')
    print()
    print('## 相同步数下的方差比较')
    print()
    print('| 对比 | 原始梯度 | 固定 Adam 分母 |')
    print('|---|---:|---:|')
    for title,rows in result_rows(stats):
        print('| '+title+' | '+' | '.join(interval(r) for r in rows)+' |')
    print()
    print('交互项为（新8减新32）减（旧8减旧32）。负值表示提前检查对新版更有利。差值都以不分裂的指标为分母。每列 11 项给出一组同时 95% 区间。三段各 96 个双卡批次，在段内整批配对重抽 10,000 次，重算分子和分母。')
    print()
    print('替换旧32要求原始梯度下相对旧32、不分裂两项同时区间上端都小于零，且在固定 Adam 分母下两项区间下端都不高于零。')
    print()
    print('## 分裂次数和实际成本')
    print()
    print(f"正式窗口覆盖 {d['openings']:,} 个候选新开局和 {d['reference']:,} 个参照新开局。每组最多 {d['quota']:,} 份副本，按同一批次、卡、开局和时点合并后实采 {d['union']:,} 份。")
    print()
    print('| 方案 | 实采 | 不足 | 净值非正 | 排名边界同分次数 | 原道步数 | 副本步数 | 每次平均步数 | 节省方差占比 | 持平所需占比 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for i,m in enumerate(NAMES):
        r=entries[m]
        steps,g,_=r['real']
        q=steps/d['openings']
        print(f"| {LABEL[i]} | {r['n']:,} | {r['short']:,} | {r['blocked']:,} | {r['ties']:,} | {r['steps'][0]:,.0f} | {r['steps'][1]:,.0f} | {cell(fraction(steps,r['n']))} | {pct(fraction(g/d['openings'],v))} | {pct(q/(c+q))} |")
    print()
    print(f'参照局平均走 $C={c:.3f}$ 步。按所有候选新开局分摊，把每次分裂两路剩余步数的均值记入额外成本 $D$，对应的原始梯度方差节省量记为 $G$，不分裂方差为 $V$。指标为 $(1+D/C)(1-G/V)-1$，当 $G/V>D/(C+D)$ 时净收益为正。')
    print()
    print('## 预测后缀与整段变化')
    print()
    print('按分裂时刻在 32 步段内的位置分组。除计数外每列都按该行入选数取平均。方差节省量已乘开局权重平方，按原始梯度尺度计算。')
    print()
    print('| 方案 | 段内位置 | 份数 | 预计步数 | 实际步数 | 预测后缀 | 实测后缀 | 共同前缀 | 交叉项 | 合计 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for i,m in enumerate(NAMES):
        item=entries[m]
        for phase,r in zip([*PHASE,'合计'],item['by_phase']+[item],strict=True):
            vals=[r['pred'][0],r['real'][0],r['pred'][1],*r['parts'][0],r['real'][1]]
            print(f"| {LABEL[i]} | {phase} | {r['n']:,} | "+' | '.join(cell(fraction(x,r['n'])) for x in vals)+' |')
    print()
    print('后缀从分裂动作起计至该局结束。共同前缀只计入本段中因两路后续不同而改变的优势。交叉项可正可负，合计等于实测后缀、共同前缀和交叉项之和。打分器只预测后缀。')
    print()
    print('## 同一开局改变了什么')
    print()
    print('| 比较 | 同时入选 | 左侧更早 | 左侧更晚 | 仅左侧 | 仅右侧 |')
    print('|---|---:|---:|---:|---:|---:|')
    for i,j in PAIRS:
        if j<0:
            continue
        b=np.array(d['changes'][tag(NAMES,i,j)]['movement'])
        print('| '+comparison(i,j)+' | '+' | '.join(f'{n:,.0f}' for n in b[:,:2].max(1))+' |')
    print()
    u=d['changes'][main]
    print('新8与旧32同时入选的同一开局共用一份副本，差值为零。下表按是否入选及选择时点拆分主比较。')
    print()
    print('| 新8相对旧32 | 总成本步数差 | 原始梯度指标贡献 | 固定 Adam 分母后贡献 |')
    print('|---|---:|---:|---:|')
    for k,m in enumerate(CATEGORIES):
        r=u['movement'][k]
        print(f"| {m} | {r[2]-r[5]:+,.1f} | "+' | '.join(pct(u['by_group'][v][k] if u['by_group'][v] else None) for v in METRICS)+' |')
    print()
    print('各项贡献使用两边剩余方差均值乘成本差，再减两边总成本均值乘节省量差，最后除以不分裂指标。各列直接相加得到主比较。')
    for group,title,names in [('by_task','任务',TASKS),('by_age','年龄',[f'{x}–{y-1}' for x,y in zip(AGES,AGES[1:])]),('by_phase','段内位置',PHASE)]:
        print()
        print('| '+title+' | 旧32 份数 | 旧8 份数 | 新32 份数 | 新8 份数 | 新8减旧32的原始梯度指标贡献 |')
        print('|---|---:|---:|---:|---:|---:|')
        a=u[group]['raw']
        for k,m in enumerate(names):
            print(f'| {m} | '+' | '.join(f"{entries[n][group][k]['n']:,}" for n in NAMES)+' | '+pct(a[k] if a else None)+' |')
    print()
    print('按年龄或段内位置分组时，同一开局若在不同时点入选，可能分别计入两行。每张表的最后一列均可单独加总。')
    print()
    print('各组在相同的原道开局流上计费，副本道单独预留。未模拟真实训练中副本占道后对后续开局的反馈。区间只反映给定模型和梯度中心后的批间变动，未包含模型拟合、梯度中心或多次训练的波动。')
    print()
    print('[预定方案](REFIT_CN.md) · [留出诊断](REFIT_RESULT_CN.md) · [短测](trial76pilot.json) · [双卡汇总](trial76formal.json) · [逐批核对](refit_report.py) · [区间复算](refit_stats.py)')


def run(root):
    src=root/'trial76pilot.json'
    pilot=json.loads(src.read_bytes())
    z=json.loads((root/'trial76formal.json').read_bytes())
    assert z['trial']==digest(src) and z['refit']==digest(root/'refitLog76.json')
    assert z['holdout']==digest(root/'refitHold76.json')
    for k in ('version','policy','head','pin','risk','table','nets','fit','material','center','decision'):
        assert z[k]==pilot[k]
    assert not {r['rng'] for r in z['records']}&{r['rng'] for r in pilot['records']}
    verify(pilot)
    render(z)
    print()
    print('## 短测的梯度逐项检查')
    print()
    proofs=pilot['proofs']
    null=[g for g in proofs if g['both_zero']]
    pos=[g for g in null if g['nonzero_mass']]
    print(f"原短测因相对误差为 NaN 而未通过，未采用原批。重跑时逐元素核对，拒绝任何非有限值和单侧为零。新短测共 {len(proofs)} 次核对，逐项双零 {len(null)} 次，其中系数全零 {len(null)-len(pos)} 次、存在非零系数 {len(pos)} 次。其余各段最大相对误差 {pilot['max_gap']:.3g}。")
    if null:
        print()
        print('|双卡批|进程|卡号|段起点|路径数|非零系数个数|')
        print('|---:|---:|---:|---:|---:|---:|')
        for g in null:
            print(f"|{g['index']}|{g['rank']}|{g['gpu']}|{g['t']}|{g['paths']}|{g['nonzero_mass']}|")
    if pos:
        print()
        print('存在系数非零而双零的记录。继续查明原因前不据此判定可用于训练。')


if __name__=='__main__':
    run(Path(sys.argv[1]))
