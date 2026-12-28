"""Read the independently reconstructed pre-coin opportunities for the three restart arms."""
from pathlib import Path
import json,sys,hashlib
import numpy as np

ARMS={'backplain':'原数据','backmild':'增加一倍','backdeep':'增加七倍'}


def read(p,sha=None):
    s=p.read_bytes()
    if sha is not None:
        assert hashlib.sha256(s).hexdigest()==sha
    return json.loads(s)


def total(a,b):
    assert a.keys()==b.keys()
    return {k:np.array(a[k])+b[k] for k in a}


def pct(x,n):
    return f'{x/n:.2%}' if n else '—'


def row(x):
    a,b=x['coin_outcomes']
    assert (a>=0).all() and (b>=0).all()
    assert int(x['written'])==x['unused']+x['once']+x['repeated']
    assert x['written']==x['offered_states']+x['never_offered']
    assert x['mixed']<=x['repeated']==x['first_two'].sum()
    assert 0<=x['first_two_changed']<=x['mixed']
    return (f"{a.sum():,} | {pct(a[0],a.sum())} | {b.sum():,} | {pct(b[0],b.sum())} | "
            f"{x['repeated']:,} | {x['first_two_changed']:,} | {pct(x['first_two_changed'],x['repeated'])}")


def table():
    print('| 数据 | 从头开始 | 成功率 | 从存档开始 | 成功率 | 复用至少两次的存档 | 前两次成败不同 | 所占比例 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')


def describe(root,n):
    points=read(root/f'reuse97back{n}.json')
    mass=read(root/f'exposure97back{n}.json')
    assert n in (36,4000) and points['steps']==32*n and points['last_eligible']==32*n-350
    assert points['order']==['success','unsafe','timeout']
    assert points['arms'].keys()==ARMS.keys()==mass['arms'].keys()
    groups={}
    for tag,name in ARMS.items():
        p=points['arms'][tag]
        receipt=read(root/(tag.capitalize()+'GrowplainS80U'+str(n)+'.json'),p['sha'])
        task=mass['arms'][tag]
        assert task['source']==dict(sha=p['sha'],actor=p['actor'])
        assert receipt['model']['sha']==p['actor'] and receipt['entropy_on']==n
        assert not receipt['solver_faults'] and receipt['total']['steps']==n*262144==task['steps']
        assert [r['seed'] for r in p['ranks']]==[80,81]
        assert sum(r['played'] for r in p['ranks'])==sum(r['recovery']['played'] for r in receipt['ranks'])
        groups[tag]=dict(info=task,proof=receipt,whole=total(*(r['all'] for r in p['ranks'])),records=p['ranks'])
    kind='36 轮短测' if n==36 else '84,000–88,000 轮训练'
    print('# 在训练中重用安全失败前的状态，'+kind+'\n')
    print(f'[方案](RETURN_STATE_CN.md) · [存档记录](reuse97back{n}.json) · [失败记录](exposure97back{n}.json)\n')
    print('只统计训练数据。存档来自同一张卡、同一训练初态最近一次完整开局的安全失败。'
          '已走超过 8 步才有存档，较短的安全失败会清除旧存档。同刻同槽只更新一次。'
          '存档局本身不覆盖历史。原失败只用来决定存什么，不作为新局样本。')
    print('\n## 训练记录\n')
    print('| 数据 | 仿真步数 | 已完成开局 | 其中存档开局 | 存档步数占比 | 已用存档开局数 | 状态读回最大绝对差 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for k,name in ARMS.items():
        p=groups[k]
        v=p['info']
        r=[t['recovery'] for t in p['proof']['ranks']]
        b=np.sum([t['per_group'] for t in r],axis=(0,2))
        assert b[:,0].sum()==v['steps'] and b[:,1].sum()==v['completed']
        assert b[2,1]==b[2,2:].sum() and b[2,3:].sum()==v['restart'] and b[2,3]==v['restart_unsafe']
        assert b[2,1]<=sum(t['played'] for t in r) and b[:,3:].sum()==v['total']
        print(f"| {name} | {v['steps']:,} | {v['completed']:,} | {b[2,1]:,} | "
              f"{pct(b[2,0],v['steps'])} | {sum(t['played'] for t in r):,} | {max(t['error'] for t in r):.3g} |")
    print('\n## 按抽签前是否已有存档比较\n')
    print('两边都只保留抽签时有有效存档、且距训练结束至少 350 步的开局。'
          '每次独立以一半概率取存档，否则从相同训练编号的初态重新开始。'
          '不按之后又用了多少次筛名单。复用次数按两卡分别统计再相加，同刻按道号排列。'
          '训练中策略和材料可能变化，每次从头走也会影响后续存档。这里比较两种起点的数据构成，不能把两列差理解为挽回率。\n')
    table()
    for k,name in ARMS.items():
        print('| '+name+' | '+row(groups[k]['whole'])+' |')
    print('\n只有被用于存档重开的局才计一次复用。成败不同指一局成功、另一局安全失败或超时。'
          '从头走的局和当初促成存档的失败都不计入复用次数。\n')
    print('| 数据 | 有机会再用的存档 | 此后未被抽到该编号 | 复用零次 | 复用一次 | 至少两次 | 曾有成败两种结果 | 前两次同时开局 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for k,name in ARMS.items():
        w=groups[k]['whole']
        print('| '+name+' | '+' | '.join(f'{w[j]:,}' for j in
              ('written','never_offered','unused','once','repeated','mixed','first_two_same_start_time'))+' |')
    print('\n“有机会再用”要求存入后至少还有一次重置时刻可满足 350 步窗口。'
          '未被抽到该编号的存档也计入复用零次。若旧存档被替换，则从此不再累计它的使用次数。')
    for group,head,items in [('by_task','任务',['大齿轮','16 毫米销','12 毫米销','8 毫米杆','RJ45']),
                             ('by_prior','存档时已走步数',['1–8','9–24','25–120','121–342'])]:
        print('\n## 按'+head+'分开\n')
        table()
        for k,name in ARMS.items():
            ranks=groups[k]['records']
            for j,v in enumerate(items):
                entry=total(*(r[group][j] for r in ranks))
                print('| '+name+'，'+v+' | '+row(entry)+' |')
    if n==36:
        print('\n这 36 轮用于检查存档、还原和抽签。正式训练从同一个 84,000 轮起点重开。短测不用于模型选优。')
    else:
        print('\n每份存档是否复用与原始初态的抽样概率和存档更替有关。'
              '“有成败两种结果”的比例不能外推到所有初态，是否提升成功率需看五库测评。')


if __name__=='__main__':
    describe(Path(sys.argv[1]),int(sys.argv[2]))
