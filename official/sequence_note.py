"""Check the frozen two- or three-plan report and render the registered comparisons."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
from sequence_schedule import quota,PLANS,phases,POP
from sequence_evidence import GROUPS,METRICS
from sequence_stats import name,pairs,product,summarize,attribute
from sequence_report import CODE,PIN,FITTED,POLICY,RISK,LAW,FIT_LOG,NETS,FIRST,gate
from early_note import same,close,TASK

ARM={'none':'不分裂','even':'均分 A','tilt':'倾斜 B','early':'提前 E'}
LABELS={'raw':'原始梯度','adam':'固定 Adam 分母'}
MOVE=('同时选中','前者更早','前者更晚','仅前者','仅后者')


def total(d):
    n=d['n']
    assert sum(d['y'])==n and min(d['y'])>=0 and 0<=d['w']<=2.097*n
    assert n<=d['real'][0]<=350*n
    assert n<=d['pred'][0]<=350*n
    assert d['pred'][1]>=0.
    return np.r_[n,d['y'],d['w'],d['real'],d['pred']]


def check(d,trial):
    early=d['early']
    m=3 if early else 2
    assert d['times']==list(phases(early)) and d['arms']==list(PLANS[:m])
    assert (d['mode'],d['count'])==(('pilot',4) if trial else ('formal',384))
    for key,v in [('version',CODE),('policy',POLICY),('center',PIN),('head',FITTED),('fit',FIT_LOG),
                  ('prior',FIRST),('table',LAW),('risk',RISK),('nets',NETS)]:
        assert d[key]==json.loads(json.dumps(v)),key
    r=d['records']
    assert len(r)==2*d['count']==len({x['sha'] for x in r})==len({x['file'] for x in r})==len({x['rng'] for x in r})
    at=10900 if trial else 10000
    assert [(x['index'],x['rank']) for x in r]==[(k,j) for k in range(at,at+d['count']) for j in (0,1)]
    if trial:
        assert early==8 and d['decision']=='0'*64 and 0<=d['max_gap']<.001 and d['stats'] is None
    else:
        assert len(d['decision'])==64 and d['decision']!='0'*64 and d['max_gap'] is None
    for row in r:
        c=row['counts']
        assert len(c)==m and min(c)>=0 and max(c)<=192
        assert row['candidates']==POP and max(c)<=row['union']<=min(sum(c),456 if early else 336)
        assert row['gpu'] in range(8) and row['gpu']%2==row['rank']
    x=np.asarray(d['measure'])
    assert x.shape==(d['count'],3*(1+m)) and np.isfinite(x).all()
    z=d['detail']
    avg=x.mean(0)
    close(avg,z['mean'])
    assert tuple(z['groups'])==GROUPS
    assert z['openings']==POP*len(r) and z['union']==sum(q['union'] for q in r)
    plans=z['schedules']
    n=z['openings']
    overlap=np.asarray(z['overlap'])
    assert set(plans)==set(d['arms'])
    assert overlap.shape==(m,m) and np.array_equal(overlap,overlap.T)
    for i,key in enumerate(d['arms']):
        u=plans[key]
        assert u['n']==sum(row['counts'][i] for row in r)==overlap[i,i]
        close(avg[3+3*i:6+3*i],np.asarray(u['real'])/n)
        for age,t in zip(d['times'],u['by_age'],strict=True):
            assert t['n']<=quota(early,age)[i]*len(r)
        assert len(u['by_task'])==len(TASK)
        for partition in ('by_age','by_task'):
            close(total(u),np.sum([total(s) for s in u[partition]],axis=0))
    assert set(z['changes'])=={name(i,j) for i,j in pairs(m)}
    for i,j in pairs(m):
        b=z['changes'][name(i,j)]
        for key in ('by_age','by_task'):
            a=np.asarray([[s['real'] for s in plans[p][key]] for p in d['arms']])
            same(attribute(avg,i,j,(a[i]-(a[j] if j>=0 else 0.))/n),b[key])
        if j>=0:
            w=np.asarray(b['movement'])
            assert w.shape==(5,8)
            assert np.all(w[:3,0]==w[:3,1]) and w[0,0]==overlap[i,j]
            assert (w[0,2:5]==w[0,5:8]).all() and (w[3,[1,5,6,7]]==0).all() and (w[4,[0,2,3,4]]==0).all()
            for side,k in enumerate((i,j)):
                assert w[:,side].sum()==plans[d['arms'][k]]['n']
                close(w[:,2+3*side:5+3*side].sum(0),plans[d['arms'][k]]['real'])
            same(attribute(avg,i,j,(w[:,2:5]-w[:,5:8])/n),b['by_group'])
    if not trial:
        same(summarize(x.reshape(3,128,-1)),d['stats'])
    return {q['rng'] for q in r}


def fmt(v):
    return '—' if v is None else f'{v*100:+.4f}%'


def span(q):
    return '—' if q is None else '['+', '.join(fmt(v) for v in q)+']'


def label(k):
    return ' − '.join(ARM[p] for p in k.split('_minus_'))


def groups(lst):
    if lst is None:
        return '区间未定义'
    return '、'.join(ARM[p] for p in lst) or '无'


def part(values,k):
    return '—' if values is None else fmt(values[k])


def article(d):
    z=d['detail']
    stats=d['stats']
    a=z['schedules']
    changes=z['changes']
    A=d['arms']
    C,V,H=z['mean'][:3]
    v=stats['viable']
    l=['# 每个开局多次竞争分裂名额的实测结果','']
    line=l.append
    q=stats['scales']['raw']['differences']['tilt_minus_even']
    if v is None:
        line('有区间无法可靠计算，按登记规则不作通过判断。')
    elif v:
        line('**通过冻结试验判据的方案有'+groups(v)+'。**')
    else:
        line('**没有方案通过事先登记的冻结试验判据。**')
    if 'value' in q:
        line(f'将部分名额移到第 32 步，倾斜 B 相对均分 A 的原始梯度方差指标差为 **{fmt(q["value"])}**，同时 95% 区间为 {span(q.get("joint"))}。')
    line('数值都相对不分裂的方差指标归一化，负值有利。这里没有更新策略，无法从方差变化直接推出成功率增幅。')
    line('')
    e=d['early']
    line('## 试验范围')
    line('')
    line(f'按[预先登记的方案](SEQUENCE_CN.md)，冻结第 72,000 轮开熵策略。384 个双卡批次共 {z["openings"]:,} 个候选开局，另有 {len(d["records"])*128:,} 个独立参照开局。每卡每批各方案至多分 192 次。每个开局在一个方案内最多入选一次。同一开局在不同方案同时入选时共用一对后缀，改时点则另作副本。实际副本并集为 {z["union"]:,} 份。')
    if e:
        line(f'按[独立的早期试验](EARLY_FORK_RESULT_CN.md)，将倾斜 B 在第 32 步的 24 个名额提前至第 {e} 步，得到提前 E。')
    else:
        line('按[独立的早期试验](EARLY_FORK_RESULT_CN.md)，三个早期时点均未通过，正式批次只比较 A、B 和不分裂。')
    line('')
    line('## 固定仿真步数下的比较')
    line('')
    line('成本 D 和节省量 G 都除以全部候选开局数。C 和 V 分别是独立参照的平均步数和中心化梯度方差迹。每个方案相对不分裂的变化为 $(C+D)(V-G)/(CV)-1$。方案之间直接相减。每个采集组内按双卡批次配对重抽 10,000 次，两种尺度分别对所有比较做同时校正。')
    line('')
    for metric,plane in stats['scales'].items():
        line('### '+LABELS[metric])
        line('')
        line('| 比较 | 差值 | 单项 95% 区间 | 同时 95% 区间 | 删去任一批次的范围 |')
        line('|---|---:|---:|---:|---:|')
        for key,item in plane['differences'].items():
            line(f'| {label(key)} | {fmt(item.get("value"))} | {span(item.get("single"))} | {span(item.get("joint"))} | {span(item.get("deletion"))} |')
        line('')
        if plane['defined']:
            line(f'同时区间覆盖 {stats["family"]} 项，临界倍数 {plane["critical"]:.4f}。所有要求的比较上端均小于零的方案为{groups(plane["passed"])}。至少一项下端大于零的方案为{groups(plane["worse"])}。')
        else:
            line(f'参照非正的重抽共 {plane["invalid"]} 次。参照异常或标准误退化时，不报告该组同时区间。')
        line('')
    line('B 要求原始梯度同时优于 A 和不分裂。若有 E，还须优于 B。对应的固定分母比较只要有一项显著变差，即不纳入后续训练。固定分母区间含零表示在此尺度未确认。区间只覆盖冻结批次的波动，未覆盖训练、梯度中心估计和评分器重新拟合的波动。')
    line('')
    line('## 副本用了多少步，省下多少方差')
    line('')
    line(f'独立参照 C = {C:.4f} 步，原始 V = {V:.6g}，固定 Adam 分母下 V = {H:.6g}。下表每份额外步数取两路从决策时刻到各自结束的步数平均，G/V 为扣除额外开销前的相对节省。')
    line('')
    line('| 方案 | 副本数 | 额外步数合计 | 步数 / 份 | D/C | 原始 G/V | 固定分母 G/V |')
    line('|---|---:|---:|---:|---:|---:|---:|')
    for p in A:
        u=a[p]
        n=u['n']
        D,g,h=u['real']
        den=z['openings']
        cost=f'{D/n:.2f}' if n else '—'
        line(f'| {ARM[p]} | {n:,} | {D:,.1f} | {cost} | {fmt(D/(den*C))} | {fmt(g/(den*V) if V>0 else None)} | {fmt(h/(den*H) if H>0 else None)} |')
    line('')
    line('同一时点同一来源的步数和节省量在相减时完全抵消。以下按原开局分类，提早、推后都以前者相对后者为准。各行用两种方案总量的中点分摊乘积变化，未舍入的各项正好加回总差。后续分解只作描述。')
    line('')
    line('| 比较 | 来源关系 | 前者份数 | 后者份数 | 步数差合计 | 原始贡献 | 固定分母贡献 |')
    line('|---|---|---:|---:|---:|---:|---:|')
    for k,q in changes.items():
        if 'movement' not in q:
            continue
        for i,b in enumerate(q['movement']):
            raw,adam=[part(q['by_group'][s],i) for s in METRICS]
            line(f'| {label(k)} | {MOVE[i]} | {int(b[0]):,} | {int(b[1]):,} | {b[2]-b[5]:+,.1f} | {raw} | {adam} |')
    line('')
    line('## 按时点和任务看差异')
    line('')
    line('两路成败只用于描述。即便两路都成功，动作与梯度仍可能不同。下表各时点使用实际入选的份数，候选不足时不补。')
    line('')
    line('| 方案 | 分裂步 | 份数 | 后缀步数 / 份 | 预测步数 / 份 | 均成功 | 一成一败 | 均失败 |')
    line('|---|---:|---:|---:|---:|---:|---:|---:|')
    for p in A:
        for t,r in zip(d['times'],a[p]['by_age'],strict=True):
            n=r['n']
            if not n:
                continue
            y=r['y']
            line(f'| {ARM[p]} | {t} | {n:,} | {r["real"][0]/n:.2f} | {r["pred"][0]/n:.2f} | {y[0]:,} | {y[1]:,} | {y[2]:,} |')
    line('')
    for key,cols in [('by_age',[f'第 {t} 步' for t in d['times']]),('by_task',TASK)]:
        line('| 比较 | 尺度 | '+' | '.join(cols)+' |')
        line('|---|---|'+'---:|'*len(cols))
        for k,q in changes.items():
            for s in METRICS:
                row=' | '.join(part(q[key][s],i) for i in range(len(cols)))
                line(f'| {label(k)} | {LABELS[s]} | {row} |')
        line('')
    line('各列是对总差的贡献，单位仍为不分裂方差的百分比。改时点的开局在时点表中分属两列，但在来源表里只归一类。时点和任务是对同一总量的两种分解，不能跨表相加。')
    line('')
    line('## 适用范围和复算')
    line('')
    line('同一批开局按年龄依次检查，与连续训练中不同年龄同时争用刚重置的道仍有区别。正式训练还会受 PPO 裁剪、归一化、优化器更新和策略漂移影响。此次结论只适用于给定的策略、初态分布与冻结评分器。')
    line('')
    line('[短测](sequence76pilot.json) · [正式摘要](sequence76formal.json) · [独立重建名单](sequence_evidence.py) · [配对重抽与分解](sequence_stats.py) · [汇总校验](sequence_note.py)')
    return '\n'.join(l)


def main(root,pilot=False):
    trial=json.loads((root/'sequence76pilot.json').read_bytes())
    seen=check(trial,True)
    if pilot:
        print('pilot',trial['count'],trial['max_gap'],trial['detail']['union'])
        return
    raw=(root/'early76formal.json').read_bytes()
    d=json.loads((root/'sequence76formal.json').read_bytes())
    assert hashlib.sha256(raw).hexdigest()==d['decision'] and gate(json.loads(raw))==d['early']
    assert not seen.intersection(check(d,False))
    print(article(d))


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2:]==['pilot'])
