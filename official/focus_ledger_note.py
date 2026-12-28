"""Check the per-rank endpoint ledgers against their training reports with recorded checksums and render a common summary."""
import sys,json
from pathlib import Path
from math import sqrt
import numpy as np
from action_train_end import FIELDS,TALLY,check_sum
from focus_train_end import job_stem,ARMS,LINEAR,FIELDS_U,PREVIOUS,BUNDLE,TASKS,RESULT,LEFT,W,MARGIN,digest,verify

IDS=dict(zip(ARMS,'EFGH',strict=True))
NAMES=('大齿轮','16 毫米方销','12 毫米方销','8 毫米圆杆','RJ45')
START='ca3791cc5c99c418b90de1cbdbc31dbf0edd687ebb518340951896cc274bbef0'
LOCK='c5f1b87745e648e34c39a341a061afb67b0d85e5753f6c2b2c926f21893b727f'


def read(p):
    return json.loads(p.read_bytes())


def add(values):
    v=list(values)
    assert v and all(set(r)==set(v[0]) for r in v)
    return {k:sum(r[k] for r in v) for k in v[0]}


def inspect(v,f,rank,tag):
    bonus=tag=='focuspair'
    assert set(v)=={'seed','groups','by_task','table','noise_steps','windows'}
    assert v['seed']==rank['seed']==f['seed']
    c=f['contrast']
    assert c['tag']==tag and c['bonus']==bonus and c['shared']==False
    assert c['beta']==4 and set(v['groups'])==set(map(str,LEFT))
    for left,z in v['groups'].items():
        assert set(z)==set(FIELDS+TALLY)
        assert {k:z[k] for k in FIELDS}==c['groups'][left]
        check_sum(z,bonus)
    g=add(v['groups'].values())
    check_sum(g,bonus)
    assert g['pairs']==f['count']==rank['branches']['copies']
    assert g['paired_steps']==f['paired'] and g['cross_block']==f['crossed']
    assert v['noise_steps']==g['tail_steps']*c['shared']
    assert g['tail_steps']<=g['paired_steps']<=rank['steps']//2
    assert g['pairs']-g['finished']>=f['active']
    by_task=v['by_task']
    assert len(by_task)==5 and [t['pairs'] for t in by_task]==rank['branches']['by_task']
    assert add(by_task)=={k:g[k] for k in FIELDS[:7]+TALLY}
    x=np.asarray(v['table'])
    assert x.shape==(5,3,3) and x.dtype.kind in 'iu' and (x>=0).all()
    for a,b in zip(by_task,x,strict=True):
        assert b.sum()==a['full']
        assert b[0,1:].sum()+b[1:,0].sum()==a['full_flips']
        assert a['full_flips']==a['visible']+a['one_open']+a['two_open']
        assert a['different_closed']==a['visible']+a['partial_decided']
        assert a['fully_closed']+a['one_closed']+a['none_closed']==a['full']
        assert a['full']+a['partial_pairs']==a['pairs']
    return g


def ledger(root,first,n=4000):
    f=root/f'redoEndpointsS{first}U{n}.json'
    data=read(f)
    assert digest(root/'FOCUS_TRAIN_CN.md')==LOCK
    code='4ea6a74cde2f47ec3faf387fbe173ed5c183a23dd8f753ac80a326c1cd326554' if first==74 else digest(root/'focus_train_end.py')
    assert data['code']==code and data['previous']==PREVIOUS
    assert digest(root/'action_train_end.py')==PREVIOUS
    assert data['first']==first and data['updates']==n and data['margin']==MARGIN
    assert tuple(data['groups'])==ARMS and tuple(data['tasks'])==TASKS and tuple(data['labels'])==RESULT
    records={}
    for tag,z in data['groups'].items():
        name=job_stem(tag,first,n)
        path=root/(name+'.json')
        assert z['stem']==name and digest(path)==z['proof']
        r=read(path)
        verify(r,tag,first,n)
        assert r['model']['sha']==z['model'] and z['parent']==r['parent']
        if first==74:
            assert z['parent']==START
        else:
            p=read(root/(tag+'Parent76.json'))
            assert p['method']==tag and z['parent']==p['actor']
            assert p['audit']==digest(root/f'Renew{tag.capitalize()}S74U4000.json')
            assert r['initial_lr']==p['lr'] and p['previous']==START
        for a,b,c in zip(z['ranks'],r['pairing'],r['ranks'],strict=True):
            inspect(a,b,c,tag)
            u=b['advice']
            assert u['active']==(tag in LINEAR) and u['bundle']==BUNDLE
            if tag not in LINEAR:
                assert not a['windows'] and not any(u['sums'].values())
                continue
            expect=[0,16,36] if n==36 else list(range(0,n+1,100))
            windows=a['windows']
            assert [e['first']-1 for e in windows]==expect[:-1] and [e['last'] for e in windows]==expect[1:]
            for e in windows:
                g=e['sums']
                assert tuple(g)==FIELDS_U and g['n']==(e['last']-e['first']+1)*32*W
                assert 0<=g['limited']<=g['n'] and 0<=g['sign_change']<=g['n']
                assert 0<=g['u2']<=g['n']/16+1.e-8 and g['ah']**2<=g['a2']*g['h2']+1.e-8
            joined=add(e['sums'] for e in windows)
            np.testing.assert_allclose([joined[k] for k in FIELDS_U],[u['sums'][k] for k in FIELDS_U],atol=1.e-6,rtol=1.e-10)
        records[tag]=r
    if first==74:
        for key in ('initial','first','parent','initial_lr','bank','sim'):
            assert all(r[key]==records[ARMS[0]][key] for r in records.values())
    assert len({x['model'] for x in data['groups'].values()})==4
    return data['groups'],records


def summarize(batch):
    out={}
    actors=set()
    for tag in ARMS:
        raw=[d[tag] for d,r in batch]
        jobs=[r[tag] for d,r in batch]
        if len(raw)>1:
            assert raw[0]['model']==raw[1]['parent']
        all_ranks=[p for v in raw for p in v['ranks']]
        steps=sum(t['total']['steps'] for t in jobs)
        assert steps==sum(2*W*t['ticks'] for t in jobs)
        actors.update(r['model'] for r in raw)
        by_left={l:add(p['groups'][str(l)] for p in all_ranks) for l in LEFT}
        t=add(by_left.values())
        check_sum(t,tag=='focuspair')
        by_task=[add(p['by_task'][i] for p in all_ranks) for i in range(5)]
        table=np.stack([np.asarray(p['table']) for p in all_ranks]).sum(0)
        assert table.sum()==t['full'] and sum(v['full_flips'] for v in by_task)==t['full_flips']
        credits=t['source_steps']+t['copy_steps']
        assert 0<credits<=steps and t['sign_reversals']<=credits
        out[IDS[tag]]=dict(groups=by_left,total=t,tasks=by_task,table=table,steps=steps,
                          shared=sum(v['noise_steps'] for v in all_ranks),
                          credits=credits)
    assert len(actors)==len(batch)*4 and len({a['steps'] for a in out.values()})==1
    return out


def ratio(a,b,k=2):
    return f'{100*a/b:.{k}f}%' if b else '—'


def fraction(v,row=False):
    if row:
        return ratio(v['bonus_squared']-16*v['decided_rows'],v['bonus_squared'])
    return ratio(v['squared_difference']-v['different_closed'],v['squared_difference'])


def describe(v):
    n=v['n']
    assert n>0 and v['a2']>0 and v['h2']>0
    return (sqrt(v['h2']/v['a2']),v['ah']/sqrt(v['h2']*v['a2']),v['sign_change']/n,
            v['limited']/n,sqrt(v['u2']/n))


def render(batch):
    s=summarize(batch)
    end=76 if len(batch)==1 else 80
    print('# 哪些分裂能在更新时看到完整成败？')
    print()
    print(f"E 和 G 使用[完整复跑](FOCUS_REDO_CN.md)记录。四组从相同的 72,000 轮模型到 {end:,},000 轮，每组训练 {s['E']['steps']:,} 步。E、F、G 按动作敏感度选源，H 按风险选源。E 没有附加项，F 给前八步加成败差。G 和 H 给每步都加线性动作项。全部按[预先登记的方式](FOCUS_TRAIN_CN.md)训练。")
    print()
    if end==80:
        print('H 后四点全部来自[同一父模型的整段复跑](FOCUS_RETRY_CN.md)，首段保持不变。')
        print()
    print('## 训练中实际发生的分裂')
    print()
    print('训练每 4,000 轮为一段。要比较最终结局，分裂发生时这一段训练须还剩至少 350 个仿真步。两路一成一败才算分歧，两路失败类型不同仍算同为失败。以下分歧还包括后续噪声和仿真分歧的影响。它们不能单独说明前八步重要。')
    print()
    print('| 组别 | 全部分裂 | 可完整追踪 | 最终一成一败 | 占可追踪 | 当段已看见 | 当段结束一路 | 当段均未结束 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for k,v in s.items():
        x=v['total']
        assert x['full_flips']==x['visible']+x['one_open']+x['two_open']
        print(f"| {k} | {int(x['pairs']):,} | {x['full']:,} | {x['full_flips']:,} | {ratio(x['full_flips'],x['full'])} | {x['visible']:,} | {x['one_open']:,} | {x['two_open']:,} |")
    print()
    print('最后三列只分解最终一成一败的配对。“当段”指分裂所在的 32 步采集段。仅 F 把成败差加到优势，其他组记录同口径的对照。')
    print()
    p=s['F']['total']
    print(f"F 加项前可用的两路前八步共 {int(s['F']['credits']):,} 行。成败差平方和中，{fraction(p,True)} 来自至少一路尚未结束的配对。它们可能已经看见一路的失败，不能把这个百分比当作预测误差占比。这里统计加权和 PPO 裁剪前的量。")
    print()
    print('## 两个线性组实际收到多强的信号')
    print()
    print('附加项与原优势都取 32 步整段标准化之后、样本加权和 PPO 裁剪之前的值。强度比是附加项与原优势的均方根之比，夹角余弦使用未去均值的向量。变号率只数相乘严格为负的行。限幅率按预测方向长度是否大于 0.25 计算。最后一列是方向向量长度的均方根。')
    print()
    print('| 组别 | 训练轮次 | 强度比 | 余弦 | 变号率 | 限幅率 | 方向长度 |')
    print('|---|---|---:|---:|---:|---:|---:|')
    for tag in LINEAR:
        for i,(raw,rec) in enumerate(batch):
            z=raw[tag]['ranks']
            assert all(len(v['windows'])==40 for v in z)
            for q in range(4):
                windows=[w['sums'] for v in z for w in v['windows'][10*q:10*q+10]]
                joined=add(windows)
                assert joined['n']==262144000
                u,b,c,d,e=describe(joined)
                start=72000+(4*i+q)*1000
                print(f'| {IDS[tag]} | {start+1:,}–{start+1000:,} | {u:.3%} | {b:+.4f} | {c:.2%} | {d:.2%} | {e:.4f} |')
    print()
    print('## 分任务')
    print()
    print('分母仍为可追踪到自然终点的配对。两路都失败和一成一败分别统计，表内互斥。')
    print()
    print('| 组别 | 任务 | 可追踪 | 两路成功 | 一成一败 | 两路失败 | 一成一败比例 |')
    print('|---|---|---:|---:|---:|---:|---:|')
    for k,x in s.items():
        for t,row in zip(NAMES,x['table'],strict=True):
            n=int(row.sum())
            a=int(row[0,0])
            b=int(row[1:,1:].sum())
            print(f'| {k} | {t} | {n:,} | {a:,} | {n-a-b:,} | {b:,} | {ratio(n-a-b,n)} |')
    print()
    print('## 资源')
    print()
    print('每组两张卡，四组共用相同的仿真步数预算。分裂借用新重置的道。按两路各一半权重计算梯度，下面的完成数和失败数按路径逐条计数，会包含副本，不能代替五库成功率。')
    print()
    print('| 组别 | 完成路径 | 安全失败 | 纯超时 | 仿真步数 |')
    print('|---|---:|---:|---:|---:|')
    for tag in ARMS:
        d=[records[tag]['total'] for _,records in batch]
        total=lambda field:sum(x[field] for x in d)
        assert total('failed')==total('safety')+total('timeout')
        print(f"| {IDS[tag]} | {total('completed'):,} | {total('safety'):,} | {total('timeout'):,} | {total('steps'):,} |")
    print()
    print(' · '.join(f'[{s}、{s+1} 训练汇总](redoEndpointsS{s}U4000.json)' for s in (74,76)[:len(batch)])+' · [结局还原](focus_train_end.py) · [表格复算](focus_ledger_note.py)')


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ('76','80')
    root=Path(sys.argv[1])
    render([ledger(root,s) for s in (74,76)[:1 if sys.argv[2]=='76' else 2]])
