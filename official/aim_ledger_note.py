"""Check the per-rank endpoint ledgers against their training reports with recorded checksums and render a common summary."""
import sys,json
from pathlib import Path
from math import sqrt
import numpy as np
from action_train_end import FIELDS,TALLY,check_sum
from aim_train_end import inspect_rows,ARMS,LINEAR,FIELDS_U,PREVIOUS,BUNDLE,TASKS,RESULT,LEFT,W,MARGIN,digest,verify

IDS=dict(zip(ARMS,'IJKL',strict=True))
NAMES=('大齿轮','16 毫米方销','12 毫米方销','8 毫米圆杆','RJ45')
START='ca3791cc5c99c418b90de1cbdbc31dbf0edd687ebb518340951896cc274bbef0'
LOCK='9b9b3394bce67cc656ae21685b76eb7adf971f6346d5bbe85fbebff58be12674'


def read(p):
    return json.loads(p.read_bytes())


def add(values):
    v=list(values)
    assert v and all(set(r)==set(v[0]) for r in v)
    return {k:sum(r[k] for r in v) for k in v[0]}


def inspect(v,f,rank,tag):
    bonus=False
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
    f=root/f'aimEndpointsS{first}U{n}.json'
    data=read(f)
    assert digest(root/'AIM_TRAIN_CN.md')==LOCK
    assert data['code']==digest(root/'aim_train_end.py') and data['previous']==PREVIOUS
    assert digest(root/'action_train_end.py')==PREVIOUS
    assert data['first']==first and data['updates']==n and data['margin']==MARGIN
    assert tuple(data['groups'])==ARMS and tuple(data['tasks'])==TASKS and tuple(data['labels'])==RESULT
    records={}
    for tag,z in data['groups'].items():
        name=f'Renew{tag.capitalize()}S{first}U{n}'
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
            assert u['origin']==START and u['sd']==r['pairing'][0]['advice']['sd']
            expect=[0,16,36] if n==36 else list(range(0,n+1,100))
            windows=a['windows']
            assert [e['first']-1 for e in windows]==expect[:-1] and [e['last'] for e in windows]==expect[1:]
            for e in windows:
                g=e['sums']
                assert tuple(g)==FIELDS_U and g['n']==(e['last']-e['first']+1)*32*W
                assert 0<=g['limited']<=g['n'] and 0<=g['sign_change']<=g['n']
                assert 0<=g['u2']<=g['n']/16+1.e-8 and g['ah']**2<=g['a2']*g['h2']+1.e-8
            inspect_rows(tag,np.asarray([[e['sums'][k] for k in FIELDS_U] for e in windows]))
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
        check_sum(t,False)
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


def blocks(batch):
    for tag in ARMS:
        for i,(raw,rec) in enumerate(batch):
            z=raw[tag]['ranks']
            assert all(len(v['windows'])==40 for v in z)
            for q in range(4):
                windows=[w['sums'] for v in z for w in v['windows'][10*q:10*q+10]]
                joined=add(windows)
                assert joined['n']==262144000
                start=72000+(4*i+q)*1000
                yield IDS[tag],f'{start+1:,}–{start+1000:,}',joined


def feedback(batch):
    print('## 均值朝哪个方向变化')
    print()
    print('在每步真实训练观测上，将当前与起点策略的八维均值之差逐维除以起点标准差。各组自己走过的状态不同。沿建议轴的有符号位移和单次建议长度列均值，其他距离列均方根。轴误差相对该组目标，I、K 的目标为零。“不动时轴误差”指在同一观测上执行起点均值时相对该组目标的均方根误差。沿轴均值接近建议长度仍可能逐个观测都偏得很远。越过单次建议的比例只在建议非零的行内计算。轴平方占比把同向和反向都包括在内。')
    print()
    print('| 组别 | 训练轮次 | 总位移 | 沿轴均值 | 建议长度 | 不动时轴误差 | 轴误差 | 正交位移 | 轴平方占比 | 越过单次建议 |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for k,span,g in blocks(batch):
        def avg(field):
            return g[field]/g['n']
        def rms(field):
            return sqrt(avg(field))
        print(f"| {k} | {span} | {rms('d2'):.4f} | {avg('d_parallel'):+.4f} | {avg('length'):.4f} | {rms('desired2') if k in ('J','L') else 0.:.4f} | {rms('axis_residual2'):.4f} | {rms('orthogonal2'):.4f} | {ratio(g['parallel2'],g['d2'])} | {ratio(g['above_step'],g['defined'])} |")
    print()
    print('## 附加反馈的实际强度')
    print()
    print('先对每个 32 步采集段统一标准化原优势，再加入反馈。下面按所有训练行统计，未乘样本权重，未经过 PPO 裁剪。强度比为反馈与原优势的均方根之比，余弦未去均值，变号按两者相加前后相乘严格为负计。前一次限长作用在起点建议，后一次作用在按噪声换算后的反馈向量，均限制在 0.25。')
    print()
    print('| 组别 | 训练轮次 | 强度比 | 余弦 | 变号率 | 建议限长率 | 反馈限长率 | 反馈向量长度均方根 |')
    print('|---|---|---:|---:|---:|---:|---:|---:|')
    for k,span,g in blocks(batch):
        u=sqrt(g['h2']/g['a2'])
        b=g['ah']/sqrt(g['h2']*g['a2'])
        print(f"| {k} | {span} | {u:.3%} | {b:+.4f} | {ratio(g['sign_change'],g['n'])} | {ratio(g['step_limited'],g['n'])} | {ratio(g['limited'],g['n'])} | {sqrt(g['u2']/g['n']):.4f} |")
    print()


def render(batch):
    s=summarize(batch)
    end=76 if len(batch)==1 else 80
    print('# 目标反馈在实训中的位移和强度')
    print()
    print(f"从 72,000 轮到 {end},000 轮，每组训练 {s['I']['steps']:,} 步，均按动作敏感度选源。I、J 用全维反馈，K、L 用建议方向投影。I、K 的目标是起点动作均值，J、L 的目标在起点均值基础上沿建议移动一步。参见[方案](AIM_TRAIN_CN.md)。")
    print()
    feedback(batch)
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
    print('最后三列只分解最终一成一败的配对。“当段”指分裂所在的 32 步采集段。四组都保留成败差记录，仅供诊断。')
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
    print(' · '.join(f'[{s}、{s+1} 训练汇总](aimEndpointsS{s}U4000.json)' for s in (74,76)[:len(batch)])+' · [结局还原](aim_train_end.py) · [表格复算](aim_ledger_note.py)')


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ('76','80')
    root=Path(sys.argv[1])
    render([ledger(root,s) for s in (74,76)[:1 if sys.argv[2]=='76' else 2]])
