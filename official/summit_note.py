"""Summarize the original-environment, full-noise official PPO training checkpoints."""
from pathlib import Path
import json, sys, math
import numpy as np

PLAN=(97,100,105,110,113,115,120)
SEEDS=(8741,2454000,2454100,2454200,2454300)
TASKS=('gear_mesh_large','peg_insert_16mm','peg_insert_12mm','rod_insert_8mm','rj45')
DISPLAY=('大齿轮','16 毫米销','12 毫米销','8 毫米杆','RJ45')
PARENT='d09ca713921fc91fb99b824222a144db4e67f309d2cfd35e062d97ee436d34d4'
OLD='a97ppo97'
N=102400


def file(k):
    return f'summit138At{k}.json'


def name(k):
    return OLD if k==97 else f'a120ppo{k}'


def read(root,end):
    assert end in PLAN[1:]
    return {k:json.loads((root/file(k)).read_text()) for k in PLAN[1:] if k<=end}


def aligned(docs):
    assert sorted(docs)==[a for a in PLAN[1:] if a<=max(docs)]
    base,obs,pairs,token={},{},{},None
    def pair(a,b,p):
        x=obs[a][:,0]-obs[b][:,0]
        assert p['task_delta']==x.tolist()
        assert len(p['bank_delta'])==5 and sum(p['bank_delta'])==p['net']==int(x.sum())
        assert p['net']==p['gain']-p['loss']
        assert 0<=p['gain']<=min(N-int(obs[b][:,0].sum()),int(obs[a][:,0].sum()))
        assert 0<=p['loss']<=min(N-int(obs[a][:,0].sum()),int(obs[b][:,0].sum()))
        pairs[a,b]=p
    for at in sorted(docs):
        x=docs[at]
        assert x['machine']=='original' and x['at']==at*1000 and tuple(x['tasks'])==TASKS
        assert (x['slots'],x['trials'])==(37530,N)
        assert [r['seed'] for r in x['records']]==list(SEEDS)
        chain=x['prior'],x['manifest']
        if token is None:
            token=chain
        assert chain==token
        ages=(97,100,120) if at==120 else (97,at)
        assert x['order']==list(map(name,ages))
        for k in ages:
            n=name(k)
            y=x['training'][n]
            t=x['totals'][n]
            c=np.asarray(x['causes'][n])
            assert c.shape==(5,4) and np.issubdtype(c.dtype,np.integer) and (c>=0).all() and (c.sum(1)==20480).all()
            assert int(c[:,0].sum())==t['success'] and t['by_task']==c[:,0].tolist()
            assert t['safety']==c[:,1:3].sum(1).tolist() and t['timeout']==c[:,3].tolist()
            assert abs(t['macro']-t['success']/N)<1.e-12 and t['sha']==y['sha'] and y['age']==k*1000
            if k==97:
                assert y['sha']==PARENT and t['success']==101110
            else:
                assert y['parent']==PARENT and y['seeds']==[86,87] and y['entropy_off']==0
                assert y['entropy_on']==1000*(k-97) and y['total']['steps']==(k-97)*262144000
            refs=[]
            for j,row in enumerate(x['records']):
                rec=row['models'][n]
                assert rec['sha']==y['sha'] and len(rec['record'])==64 and row['logs'][n]['gpu']==j%2
                refs.append(rec['record'])
            val=(refs,y,t,x['causes'][n])
            assert base.setdefault(k,val)==val
            obs[k]=c
        pair(at,97,x['pair'])
        if at==120:
            z=x['endpoint']
            assert (z['draws'],z['family'],z['seed'])==(5000,3,138120)
            for a,b in [(100,97),(120,100),(120,97)]:
                k=f'{a}_{b}'
                p=z['detail'][k]
                if b==97:
                    assert p==pairs[a,b]
                pair(a,b,p)
                stat=z['items'][k]
                assert math.isclose(stat['pp'],p['net']/1024,abs_tol=1.e-10)
                if stat['joint'] is not None:
                    half=stat['se']*z['critical']
                    np.testing.assert_allclose(stat['joint'],[stat['pp']-half,stat['pp']+half],atol=1.e-11)
    return obs,pairs


def show(docs):
    obs,pairs=aligned(docs)
    end=max(obs)
    def success(k):
        return int(obs[k][:,0].sum())
    print(f'# 官方 PPO 从 97,000 轮接到 {end*1000:,} 轮的五库结果')
    print()
    d=pairs[end,97]['net']
    print(f'**{end*1000:,} 轮成功率 {success(end)/1024:.4f}%**，成功 {success(end):,} 局，失败 {N-success(end):,} 局。'
          f'对齐 97,000 轮后，净成功差为 {d:+,} 局（{d/1024:+.4f} 个百分点）。')
    if end==120:
        p=pairs[120,100]
        print(f"从 100,000 轮到终点挽回 {p['gain']:,} 局，同时丢失 {p['loss']:,} 局，合计 {p['net']:+,} 局。")
    else:
        print('这是续训中途的读数。正式三项比较等 120,000 轮五库齐全后一起计算。')
    print()
    print('原版仿真器、原噪声、官方开局采样。每个模型都按原卡序跑相同五库共 102,400 次，五任务各 20,480 次。'
          '所有行来自同一条分布式训练，两个进程各有一条随机流，未另做独立重复训练。')
    print()
    print('## 同一批评测试次上的变化')
    print()
    print('| 轮次 | 成功率 | 失败 | 超力 | 其他安全失败 | 纯超时 | 挽回 | 丢失 | 净成功差 |')
    print('|---|---|---|---|---|---|---|---|---|')
    for k in sorted(obs):
        s,f,g,t=obs[k].sum(0)
        if k==97:
            line='— | — | —'
        else:
            p=pairs[k,97]
            line=f"{p['gain']:,} | {p['loss']:,} | {p['net']:+,}"
        print(f'| {k*1000:,} | {s/1024:.4f}% | {f+g+t:,} | {f:,} | {g:,} | {t:,} | {line} |')
    print()
    print('挽回是该试次在 97,000 轮失败、本轮成功，丢失是相反情况。安全失败优先计数，其中涉及超力的归入超力。')
    print()
    print('## 每个任务还剩多少次失败')
    print()
    print('| 轮次 | '+' | '.join(DISPLAY)+' |')
    print('|---|---|---|---|---|---|')
    for k in sorted(obs):
        print(f'| {k*1000:,} | '+' | '.join(map(str,20480-obs[k][:,0]))+' |')
    print()
    if end==120:
        print('## 三项配对比较')
        print()
        print('| 后减前（千轮） | 净成功差 | 成功率差（百分点） | 95% 同时区间 |')
        print('|---|---|---|---|')
        for a,b in [(100,97),(120,100),(120,97)]:
            row=docs[120]['endpoint']['items'][f'{a}_{b}']
            ci=row['joint']
            line='不可估' if ci is None else f'[{ci[0]:+.4f}, {ci[1]:+.4f}]'
            print(f"| {a} − {b} | {pairs[a,b]['net']:+,} | {row['pp']:+.4f} | {line} |")
        print()
        print('按库和任务分层，在 37,530 个不同初态内保留所有重复试次的配对关系，整槽重抽 5,000 次。'
              '种子 138120。区间只量化该训练路径上的评测不确定性。其他轮次只描述走势。')
        print()
    print('## 接续条件与核对')
    print()
    steps=(end-97)*262144000
    print(f'官方前一段实际停在 97,000 轮，沿用策略、价值网络和 Adam，重启并行环境时按官方流程重新建库。'
          f'本段截至表末新增 {steps:,} 个环境步，训练时熵系数保持 0.006。测试用固定初态。')
    print()
    print(' · '.join([f'[{k*1000:,} 轮记录]({file(k)})' for k in sorted(docs)]))
    print()
    print('[接续方案](SUMMIT_CN.md) · [逐局配对](summit_panel.py) · [表格复算](summit_note.py)')


if __name__=='__main__':
    show(read(Path(sys.argv[1]),int(sys.argv[2])))
