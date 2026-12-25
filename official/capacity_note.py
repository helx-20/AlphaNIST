"""Verify and render the paired capacity comparison, including changes of nomination time."""
from pathlib import Path
import json,sys
import numpy as np
from stream_note import digest,match,interval,pct,fraction,cell,CATEGORIES,TASKS
from stream_stats import normalize,tag,AGES,METRICS,GROUPS
from stream_order import CLOCK,END,FIRST,STOP
from capacity_report import CENTER,CODE,MODEL,LOG,HOLD,FORMAL,signed_record
from capacity_order import parameters,bind,LIMITS,PILOT
from capacity_stats import PAIRS,PHASE,NAMES,attribute,inference


LABEL=('4','8','16','32','不分裂')


def verify(z,source,pin):
    score_column,low=parameters(source)
    pilot=z['mode']=='pilot'
    assert z['mode'] in ('pilot','formal') and z['count']==(4 if pilot else 288)
    assert z['version']==CODE and z['decision']==pin and z['early']==low and z['source']==source
    assert z['refit']==LOG and z['holdout']==HOLD and z['center']['sha']==CENTER
    assert z['times']==list(CLOCK) and z['window']==[FIRST,STOP] and z['horizon']==END
    assert tuple(z['arms'])==NAMES
    d=z['detail']
    assert tuple(d['groups'])==GROUPS and tuple(d['ages'])==AGES and tuple(d['phase'])==PHASE
    assert d['parts']==['suffix','prefix','cross']
    records=z['records']
    ids=list(range(PILOT,PILOT+4)) if pilot else [t for _,n in FORMAL for t in range(n,n+96)]
    assert [(v['index'],v['rank']) for v in records]==[(t,j) for t in ids for j in (0,1)]
    for key in ('initial','rng','file'):
        assert len({r[key] for r in records})==len(records)
    for k,h in [('reference','reference'),('openings','new'),('union','union'),('quota','quota')]:
        assert d[k]==sum(r[h] for r in records)
    assert 0<d['quota']<=len(records)*32*8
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
        assert s['n']+s['short']+s['blocked']==s['capacity']
        assert s['capacity']+s['lack']==s['limit']==len(records)*LIMITS[i]*len(CLOCK)
        assert s['capacity']<=d['quota'] and (i!=3 or s['capacity']==d['quota'])
        assert min(s[k] for k in ('n','short','blocked','lack'))>=0
        assert s['n']==diag[i]==sum(t['counts'][i] for t in records)
        np.testing.assert_allclose(np.array(s['real'])/d['openings'],y[3+3*i:6+3*i])
        for key,n in parts.items():
            assert len(s[key])==n and sum(u['n'] for u in s[key])==s['n']
            for v in ('steps','real','pred','parts','both'):
                np.testing.assert_allclose(np.sum([q[v] for q in s[key]],0),s[v],rtol=1.e-9,atol=1.e-5)
            for k,r in enumerate(s[key]):
                assert r['real'][0]==sum(r['steps'])/2
                np.testing.assert_allclose(np.sum(r['parts'],1),r['real'][1:],rtol=1.e-9,atol=1.e-6)
                np.testing.assert_allclose(r['pred'],r['both'][score_column],rtol=1.e-9,atol=1.e-6)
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
            table=a if i>j else a[[0,2,1,4,3]][:,[1,0,5,6,7,2,3,4]]
            assert not table[2].any()
            checks=delta['large_first']
            for key,record in zip(('same','moved','new','prewarm'),table[[0,1,3,4]],strict=True):
                block=checks[key]
                assert (block['large'],block['small'])==tuple(record[:2])
                np.testing.assert_allclose(block['left']+block['right'],record[2:])
                for k,b in enumerate(('large','small')):
                    n=block[b]
                    if n:
                        np.testing.assert_allclose(np.array(block['avg_'+b])*n,record[2+3*k:5+3*k])
                    else:
                        assert block['avg_'+b] is None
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
        assert stats['family']==10
    return d


def comparison(i,j):
    return LABEL[i]+'减'+LABEL[j]


def render(z,d,ranks,source):
    s=z['stats']
    v=s['scales']
    main=tag(NAMES,3,2)
    val=v.get('raw',{}).get('differences',{}).get(main,{})
    print('# 分裂名额与每步梯度方差')
    print()
    print(f"**每次上限从 16 提到 32，等步数下的原始梯度方差变化为 {interval(val)}。** 负数代表下降。")
    print()
    if s['viable'] is None:
        print('部分估计无效，不作选档。')
    elif not s['viable']:
        print('没有新上限通过[预先登记的替换条件](CAPACITY_CN.md)。')
    else:
        winners=[LABEL[NAMES.index(q)] for q in s['viable']]
        print('按[预先登记的条件](CAPACITY_CN.md)，通过的上限为 '+'、'.join(winners)+
              '，相对 16 的区间上端最低者为 **'+LABEL[NAMES.index(s['best'])]+'**。')
    col,age=parameters(source)
    head=('旧版','重拟合版')[col]
    print()
    print(f"按[独立试验](TRIAL_RESULT_CN.md)锁定{head}打分器，局龄从 {age} 到 128 步。四档共用第 72,000 轮开熵策略，每八步按预测节省的方差减去占道成本排序。只选正分，按当次新空道数的一半向下取整限制名额。各档从预跑起独立记住选过的开局。")
    print()
    print('## 固定步数的比较')
    print()
    print('| 上限对比 | 原始梯度 | 固定 Adam 分母 |')
    print('|---|---:|---:|')
    for i,j in PAIRS:
        label=tag(NAMES,i,j)
        print('| '+comparison(i,j)+' | '+' | '.join(interval(v.get(k,{}).get('differences',{}).get(label,{})) for k in METRICS)+' |')
    print()
    print('两列分别给出十项同时 95% 区间。三段各 96 个双卡批次，每段内配对重抽 10,000 次，每次重新合计步数、节省量和分母。差值都除以不分裂的指标。替换 16 要求相对 16 和不分裂两项的原始梯度区间上端都小于零，且固定 Adam 分母的两项下端都不高于零。')
    print()
    print('## 实际分裂数量')
    print()
    print(f"每卡 3,328 条候选道、256 条参照道、512 条预留道。正式窗口内有 {d['openings']:,} 个候选新开局、{d['reference']:,} 个参照新开局。对同卡、同开局、同一时刻入选的副本合并测量，共采 {d['union']:,} 份。")
    print()
    print('| 上限 | 满额总数 | 空道不足 | 候选不足 | 分数非正 | 实际 | 排名边界同分次数 | 每份占用步数 | 每份原始方差节省量 |')
    print('|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for i,m in enumerate(NAMES):
        u=d['schedules'][m]
        print('| '+str(LIMITS[i])+' | '+' | '.join(f"{u[k]:,}" for k in ('limit','lack','short','blocked','n','ties'))+
              ' | '+' | '.join(cell(fraction(x,u['n'])) for x in u['real'][:2])+' |')
    print()
    print('## 从 16 增至 32 的来源变化')
    print()
    print('同一开局大档只可能在同刻或更早入选。大档在预跑已选过、只有小档在窗口内测到的开局单列。新增指截至窗口结束只有大档入选。')
    print()
    print('| 变化 | 32 份数 | 16 份数 | 32 每份步数 | 16 每份步数 | 32 每份节省 | 16 每份节省 | 对原始梯度指标的贡献 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    delta=d['changes'][main]
    for key,label,k in [('same','同刻',0),('moved','提前',1),('new','新增',3),('prewarm','跨预跑边界',4)]:
        t=delta['large_first'][key]
        avg=[cell(t['avg_'+b][j] if t['avg_'+b] else None) for j in (0,1) for b in ('large','small')]
        diff=pct(delta['by_group']['raw'][k]) if delta['by_group']['raw'] is not None else '未定义'
        print(f"| {label} | {t['large']:,} | {t['small']:,} | "+' | '.join(avg)+' | '+diff+' |')
    print()
    print('步数为原道与副本各自到首次终止的剩余步数均值。每份节省以原始梯度计。最后一列用两档成本与节省量的中点分解，两边同刻记录逐项抵消。')
    print()
    print('## 旧样本的名次分解')
    print()
    print('以下仅拆解前一项独立试验中入选的分支。按实际分数重建每次名次，同分按道号。固定原名单的全部历史，把各段逐一加入，用加入前的剩余方差除以加入后的步数给出该段每步节省量的持平值。这没有重演新档位下的竞争，不用于选择名额。')
    print()
    print('| 打分与起查步数 | 实际名次 | 份数 | 每份步数 | 每步节省 | 持平值 | 对原始梯度指标的增量 |')
    print('|---|---|---:|---:|---:|---:|---:|')
    for name in dict.fromkeys(('old32',source)):
        label=('旧' if name.startswith('old') else '新')+str(parameters(name)[1])
        for b in ranks['ranked'][name]:
            avg=cell(b['mean'][0] if b['mean'] else None)
            rate=cell(b['per_step'][0] if b['per_step'] else None)
            print(f"| {label} | {b['start']}–{b['end']} | {b['n']:,} | {avg} | {rate} | {cell(b['threshold'][0])} | {pct(b['change'][0])} |")
    print()
    print('这里的副本占用预留道。真实训练增加分裂会挤占新开局，还会影响训练样本的组成、优势标准化和风险更新。能否提高成功率及其增速需另用训练曲线检验。')
    print()
    print('[批次和区间](capacity76formal.json) · [短测](capacity76pilot.json) · [名次](rankSlices76.json) · [核验](capacity_report.py) · [统计](capacity_stats.py)')


def run(root):
    src=root/'capacity76pilot.json'
    pilot=json.loads(src.read_bytes())
    z=json.loads((root/'capacity76formal.json').read_bytes())
    rank=json.loads((root/'rankSlices76.json').read_bytes())
    pin=digest(root/'trial76formal.json')
    source=bind(root/'trial76formal.json',pin)
    assert rank['source']==source and rank['parent']==pin
    assert z['trial']==digest(src) and z['refit']==digest(root/'refitLog76.json')
    assert z['holdout']==digest(root/'refitHold76.json')
    for k in ('version','policy','head','pin','risk','table','nets','fit','material','center','decision','source'):
        assert z[k]==pilot[k]
    assert not {r['rng'] for r in z['records']}&{r['rng'] for r in pilot['records']}
    verify(pilot,source,pin)
    d=verify(z,source,pin)
    render(z,d,rank,source)


if __name__=='__main__':
    run(Path(sys.argv[1]))
