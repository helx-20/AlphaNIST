"""Read public training summaries, including the draw offsets at every change of law."""
from itertools import accumulate
import json
from pathlib import Path
import sys

import numpy as np

from catalog_pairs import METHODS,context
from global_diversity import NAMES,TITLES
from global_traffic import read,traffic


def verify_draws(workers,laws):
    q=np.asarray(laws,dtype=np.float64)
    assert q.shape==(len(laws),5) and (q>0).all() and np.isfinite(q).all()
    np.testing.assert_allclose(q.sum(1),1.,rtol=0,atol=1.e-10)
    draws=np.zeros(len(laws),dtype=np.int64)
    for rank in workers:
        counts=rank['stage_draws']
        assert len(counts)==len(laws) and all(type(x) is int and x>0 for x in counts)
        assert list(accumulate(counts))==[*rank['versions'],rank['total_draws']]
        draws+=counts
    return draws.tolist(),(draws@q/draws.sum()).tolist()


def gather(folder,n):
    assert n in (36,5000)
    key=f'catalogCommonU{n}.json'
    sign,common=read(folder/key)
    assert common['updates']==n and common['steps']==8192*32*n
    articles={}
    for m in METHODS:
        stem=f'Search{m.capitalize()}S66U{n}'
        stamp,a=read(folder/(stem+'.json'))
        assert stamp==common['sources'][m] and a['stem']==stem
        assert common['totals'][m]==a['total'] and common['parent']==a['start']
        articles[m]=a
    context(n,articles)
    assert len(common['common'])==2
    for j,r in enumerate(common['common']):
        assert r['seed']==66+j
        assert r['uniforms']==min(v['ranks'][j]['total_draws'] for v in articles.values())
        assert r['risk_starts']==min(v['ranks'][j]['versions'][0]
                                    for k,v in articles.items() if k!='flatplain')
    out={}
    for m,a in articles.items():
        moves=a['history']['updates']
        z=traffic(a['arm'],a,common['steps'])
        q=[a['reference']['q']]+[r['q'] for r in moves]
        counts,mean=verify_draws(a['ranks'],q)
        assert sum(counts)==sum(z['starts'])
        x=[0]+[r['tick']//32 for r in moves]
        assert all(0<=r['tv']<=1 and 0<r['proposal_ess']<=1.00000001 and
                   0<r['seen']<=262144 for r in moves)
        out[m]=dict(**z,after=x,laws=q,draws=counts,mean_q=mean,
                    seen=[r['seen'] for r in moves],distance=[r['tv'] for r in moves])
    return dict(updates=n,stages=common['common'],common=sign,arms=out)


def render(folder,n):
    d=gather(folder,n)
    fn=f'catalogTraffic{n}.json'
    assert json.loads((folder/fn).read_bytes())==d
    print('# 逐槽历史与均匀组的抽样核验\n')
    if n==36:
        print('以下只用 36 轮短测检查四组能否按同一设置启动和切换，不能用这些数字判断策略优劣。'
              '第 16、32 轮后更新历史，第 25 轮起关掉熵奖励。均匀组不更新开局概率。\n')
    else:
        print('每组从相同官方 54,000 轮模型再训练 5,000 轮。前 4,000 轮熵系数为 0.006，'
              '后 1,000 轮为 0。历史组三条训练各更新 17 次开局概率，均匀组保持不变。\n')
    print('两张卡分别使用种子 66、67，同一卡位的四条训练从头逐个核对了 '
          + ' 和 '.join(f'{v["uniforms"]:,}' for v in d['stages'])+' 次相同的开局随机数。'
          '实际抽到的初态取决于当时的抽样概率。三条历史训练首次更新前，分别核对了 '
          + ' 和 '.join(f'{v["risk_starts"]:,}' for v in d['stages'])+' 次完全相同的初态抽取。\n')
    print('## 每次重置实际抽到的任务\n')
    print('| 训练 | 重置数 | '+' | '.join(TITLES)+' |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for m,r in d['arms'].items():
        print(f'| {NAMES[m]} | {sum(r["starts"]):,} | '+' | '.join(f'{x:.2%}' for x in r['start_share'])+' |')
    print('\n每个槽等概率时，任务出现的频率由大库各类槽数决定。所有组都在训练中用开局时的 $p/q$ '
          '校正到五任务等权，任务内各槽等概率。较长的任务即使开局相同，也会占去更多仿真步。\n')
    print('| 训练 | RJ45 原始开局 | 校正后开局 | 原始步数 | 校正后步数 | 额外副本 | 跨任务副本 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for m,r in d['arms'].items():
        tr=r['transfers'] or dict(copies=0,cross=0)
        print('| '+NAMES[m]+' | '+' | '.join(f'{r[f][-1]:.2%}' for f in
              ('start_share','corrected_start','step_share','corrected_step'))+
              f' | {tr["copies"]:,} | {tr["cross"]:,} |')
    print('\n## 更新概率后，下一批开局如何分配\n')
    print('表中列出生成开局时使用的各任务概率，每一行从对应轮次结束后起生效。'
          '更新当步已出生的开局沿用旧表。“本段重置”给出下次改表前两卡实际抽取的总次数。'
          '已观察槽数只计入已留足 350 步且有有效记录的初态。\n')
    print('| 训练 | 续训轮数 | 本段重置 | 已观察槽数 | '+' | '.join(TITLES)+' |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for k,v in d['arms'].items():
        for tick,count,seen,q in zip(v['after'],v['draws'],[0]+v['seen'],v['laws'],strict=True):
            print(f'| {NAMES[k]} | {tick:,} | {count:,} | {seen:,} | '+' | '.join(f'{x:.2%}' for x in q)+' |')
    print('\n[方法说明](CATALOG_CN.md) · [四组共同设置](catalogCommonU'+str(n)+'.json) · '
          f'[抽样和分裂统计]({fn}) · [计算代码](catalog_traffic.py)\n')
    print(' · '.join(f'[{NAMES[k]}](Search{k.capitalize()}S66U{n}.json)' for k in METHODS))


if __name__=='__main__':
    folder,n=Path(sys.argv[1]),int(sys.argv[2])
    if len(sys.argv)==4:
        assert sys.argv[3]=='display'
        render(folder,n)
    else:
        print(json.dumps(gather(folder,n),indent=2,allow_nan=False))
