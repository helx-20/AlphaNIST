"""Check the per-rank endpoint ledgers against their training reports with recorded checksums and render a common summary."""
import sys,json
from pathlib import Path
from math import sqrt
import numpy as np
from action_train_end import (ARMS,FIELDS,TALLY,INTEGER,TASKS,RESULT,LEFT,W,MARGIN,digest,
                              check_sum,verify)

IDS=dict(zip(ARMS,'ABCD',strict=True))
NAMES=('大齿轮','16 毫米方销','12 毫米方销','8 毫米圆杆','RJ45')
START='ca3791cc5c99c418b90de1cbdbc31dbf0edd687ebb518340951896cc274bbef0'
LOCK='cd66ae4a3495887504486c3efe2a635157505102ffab8550d2c621285e21b26f'


def read(p):
    return json.loads(p.read_bytes())


def add(values):
    v=list(values)
    assert v and all(set(r)==set(v[0]) for r in v)
    return {k:sum(r[k] for r in v) for k in v[0]}


def inspect(v,f,rank,tag):
    bonus=tag in ARMS[2:]
    assert set(v)=={'seed','groups','by_task','table','noise_steps'}
    assert v['seed']==rank['seed']==f['seed']
    c=f['contrast']
    assert c['tag']==tag and c['bonus']==bonus and c['shared']==(tag in ARMS[1::2])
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
    f=root/f'actionEndpointsS{first}U{n}.json'
    data=read(f)
    assert digest(root/'ACTION_TRAIN_CN.md')==LOCK
    assert data['code']==digest(root/'action_train_end.py')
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
        check_sum(t,tag in ARMS[2:])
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


def by_end(items):
    print('| 组别 | 分裂数 | 两路结束 | 一路结束 | 两路未结束 | 当段已知一成一败 | 按对依赖估计 | 按步依赖估计 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for name,p in items:
        print('| '+name+' | '+' | '.join(f'{int(p[k]):,}' for k in FIELDS[:5])+f' | {fraction(p)} | {fraction(p,True)} |')


def render(batch,anchor):
    x=summarize(batch)
    complete=len(batch)==2
    end=80 if complete else 76
    print('# 分裂后有多少成败差可以直接看到？')
    print(f"""
从共同的 72,000 轮到 {end},000 轮。每组 {x['A']['steps']:,} 个仿真步。A 全程独立，B 从第九步起共用噪声，C 在 A 上给前八步加入成败差，D 在 B 上加入同一项。[训练方案](ACTION_TRAIN_CN.md)规定了四组条件。以下为训练记录的描述，全部 36 轮短测均剔除。成功只按规定时间内无安全异常的插入计算。

**C 和 D 的逐步附加项平方和中，分别有 {fraction(x['C']['total'],True)} 和 {fraction(x['D']['total'],True)} 来自至少一路还要靠段末预测的配对。** 这指用过预测的比例，不等于预测出错或无用的比例，也不等于它们在最终梯度中的占比。

## 什么时候结账

每段 32 步，分裂后只跟到本段结束或各自首次终止。已经终止用实际 0 或 1，还在进行用冻结模型给出的成功概率估计。以下把分裂时刻归到剩余 8、16、24 或 32 步。按对的分母是所有 (U−V)² 的和。若两路都结束，该对只可能贡献 0 或 1，减去当段已知一成一败的数量，就得到依赖预测的部分。A 和 B 也记这份数，但不加到训练里。

C 和 D 的逐步附加项分别是 4(U−V)、4(V−U)。对当段已知一成一败的每对，附加项平方和恰为 16 × [min(8, 原路余长) + min(8, 副本余长)]，终止步计入。按步列从记录的附加项总平方和扣掉这一部分，除回总平方和。统计在乘重要性权重、乘分裂半权及 PPO 裁剪之前。

""".rstrip())
    print()
    by_end([(k,v['total']) for k,v in x.items()])
    print()
    by_end([(f'{k} 余 {l} 步',v['groups'][l]) for k,v in x.items() for l in LEFT])
    print("""
## 实际修改了多少样本

前八步内各路在原局的样本都计入。原优势已完成整段标准化。变号仅统计原优势与修正后优势乘积小于零的样本。A、B 的前八步样本作为参照，不做修正。两路尚在原局时，后段每共同使用一次标准高斯噪声记一步。

| 组别 | 前八步样本 | 占全部步数 | 原优势均方根 | 附加项均方根 | 变号数 | 变号比例 | 后段共享步数 |
|---|---:|---:|---:|---:|---:|---:|---:|""")
    for k,v in x.items():
        a=v['total']
        count=v['credits']
        changed=int(a['sign_reversals'])
        print(f"| {k} | {count:,} | {ratio(count,v['steps'])} | {sqrt(a['base_squared']/count):.4f} | "
              f"{sqrt(a['bonus_squared']/count):.4f} | {changed:,} | {ratio(changed,count)} | {v['shared']:,} |")
    print("""
同一对从第 9 步起才可共享，任一路结束后解除。A、C 也能计算两路共同存活时间，实际共享步数均为零。

## 当段没看完的配对最后怎样

每段训练从最后一个仿真步往前留足 350 步，按分裂发生时刻统一截取。还剩恰好 350 步的保留。这样做不依赖谁先结束，也不会把未结束当成成功。以下每对的首次终止及成败均由实际重置、原始开局和失败道号核回，不把道上的新局算进来。

| 组别 | 完整配对 | 最终一成一败 | 其中当段已知 | 当段还差一路 | 当段还差两路 | 当段已知占比 | 前八步内至少一路结束且最终分歧 |
|---|---:|---:|---:|---:|---:|---:|---:|""")
    for k,v in x.items():
        a=v['total']
        print(f"| {k} | {a['full']:,} | {a['full_flips']:,} | {a['visible']:,} | {a['one_open']:,} | {a['two_open']:,} | "
              f"{ratio(a['visible'],a['full_flips'])} | {a['prefix_flip']:,} |")
    print("""
| 组别 | 任务 | 完整配对 | 两路均成功 | 一成一败 | 两路均失败 | 当段已知分歧 | 最终分歧比例 |
|---|---|---:|---:|---:|---:|---:|---:|""")
    for k,v in x.items():
        for name,a,row in zip(NAMES,v['tasks'],v['table'],strict=True):
            assert row.sum()==row[0,0]+row[1:,1:].sum()+a['full_flips']
            print(f"| {k} | {name} | {a['full']:,} | {row[0,0]:,} | {a['full_flips']:,} | {row[1:,1:].sum():,} | "
                  f"{a['visible']:,} | {ratio(a['full_flips'],a['full'])} |")
    print("""
以上按配对数描述，没有重要性加权。两路最终不同可能包含后续动作、策略更新、物理状态数值分歧等影响。它不能单独证明换前八步动作有用。以整套五库的成功率为准。

## 复算""")
    print()
    print('每次先在持有训练原件的机器运行 [action_train_end.py](action_train_end.py)，参数依次为数据根目录、起始进程种子与更新次数 4000。汇总校验分裂时刻、配对存续、首次终止、任务及成败、每道前八步的有效长度。')
    print()
    print(' · '.join(f'[{s} 千轮统计]({name})' for s,name in anchor)+' · [段末预测检验](ACTION_BOOT_RESULT_CN.md) · [物理对照](ACTION_DRIFT_CN.md)')


if __name__=='__main__':
    root=Path(sys.argv[1])
    assert len(sys.argv)==3 and sys.argv[2] in ('76','80')
    seeds=(74,76) if sys.argv[2]=='80' else (74,)
    from action_time import render as clock_report
    render([ledger(root,u) for u in seeds],[(76+2*(u-74),f'actionEndpointsS{u}U4000.json') for u in seeds])
    print()
    clock_report(root,seeds)
