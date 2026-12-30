"""Paired gain and loss accounting on matched same-device trials."""
import sys
from pathlib import Path
from itertools import combinations
import numpy as np
from dense_stage_note import read
from fixed_five import verify
from apex_grid_panel import choose,KEYS,LABELS,RATES,SHORT,SEED,ENDS

N=102400
FILE='apexGridCheck97.json'


def check(d):
    verify(d)
    assert tuple(d['order'])==KEYS and tuple(d['rates'])==RATES
    assert d['at']==92000 and d['trials']==N and d['slots']==37530
    x=d['diagnostic']
    assert tuple(x['order'])==SHORT and tuple(x['classes'])==ENDS
    assert x['seed']==SEED and x['draws']==5000 and x['table']['family']==18
    wins=np.array(x['by_bank'])
    assert x['held']==choose(wins)
    counts=[]
    for i,(label,k) in enumerate(zip(LABELS,KEYS,strict=True)):
        t=d['totals'][k]
        q=np.array(x['counts'][label])
        assert q.shape==(6,5) and q.dtype.kind in 'iu' and q.min()>=0 and (q.sum(0)==20480).all()
        assert q[0].tolist()==t['by_task'] and int(q[0].sum())==t['success']
        assert q[5].tolist()==t['timeout'] and q[1:5].sum(0).tolist()==t['safety']
        assert [r['models'][k]['success'] for r in d['records']]==wins[:,i].tolist()
        assert all(r['logs'][k]['gpu']==1 for r in d['records'])
        counts.append(q.sum(1))
    q=np.stack(counts)
    w=np.stack((q[:,0],q[:,1:4].sum(1),q[:,4],q[:,5]),axis=1)
    for a,b in combinations(range(4),2):
        key=LABELS[a]+'_'+LABELS[b]
        group=x['transfers'][key]
        z=np.array(group['all'])
        assert np.array_equal(z,np.sum(group['banks'],0))
        assert np.array_equal(z.sum(0),w[a]) and np.array_equal(z.sum(1),w[b])
        for k in (0,1,3):
            r=x['table']['items'][key+'_'+SHORT[k]]
            assert abs(r['pp']-100*(w[a,k]-w[b,k])/N)<1.e-10
            if r['joint'] is not None:
                v=x['table']['critical']*r['se']
                np.testing.assert_allclose([r['pp']-v,r['pp']+v],r['joint'])
    return q


def render(d):
    q=check(d)
    x=d['diagnostic']
    h=x['held']
    wins=q[:,0]
    top='、'.join(f'{v:g}' for v,n in zip(RATES,wins,strict=True) if n==max(wins))
    print('# 第 92 千轮动态重开模型的四档推理噪声')
    print()
    print(f'在同一张评测卡上，点估计最高的倍率为 **{top}**，成功率 **{100*max(wins)/N:.4f}%**，'
          f'102,400 局中失败 {N-max(wins):,} 次。'
          f'每次留一库、用另外四库选档，合计成功率 {100*h["success"]/N:.4f}%。')
    print()
    print('模型相同，推理时仅将训练所得的动作标准差乘一个统一倍率。'
          '原噪声在这里也用了同一张卡，先前两张卡分摊五库的原噪声主表保留。'
          '这是看过模型、时点和部分倍率表现后的补测，不能当成只改训练数据的效果。')
    print()
    print('|倍率|成功率|成功|失败|前 5 步超力|6–32 步超力|此后超力|其他安全失败|纯超时|')
    print('|---:|'+'---:|'*8)
    for r,(u,*v) in zip(RATES,q,strict=True):
        print(f'|{r:g}|{100*u/N:.4f}%|{u:,}|{N-u:,}|'+ '|'.join(f'{i:,}' for i in v)+'|')
    print()
    print('## 净增来自哪里')
    print()
    print('每行从左边的较大倍率换到右边的较小倍率。救回是失败转成功，失去是成功转失败。'
          '超力和超时分别列出与成功直接互转的次数，其他安全失败的互转也计入总数。')
    print()
    print('|倍率变化|净增成功|救回|失去|超力转成功|成功转超力|超时转成功|成功转超时|')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for i,j in combinations(reversed(range(4)),2):
        z=np.array(x['transfers'][LABELS[j]+'_'+LABELS[i]]['all'])
        print(f'|{RATES[i]:g} → {RATES[j]:g}|{wins[j]-wins[i]:+,}|{z[1:,0].sum()}|{z[0,1:].sum()}|'
              f'{z[1,0]}|{z[0,1]}|{z[3,0]}|{z[0,3]}|')
    print()
    print('## 同一试次的变化和同时 95% 区间')
    print()
    print('以下均为较小倍率减较大倍率，单位为百分点。成功率增加、超力率或纯超时率减少均有利。')
    print()
    print('|倍率比较|成功率差|超力率差|纯超时率差|')
    print('|---|---:|---:|---:|')
    for i,j in combinations(reversed(range(4)),2):
        cells=[]
        for k in (0,1,3):
            row=x['table']['items'][LABELS[j]+'_'+LABELS[i]+'_'+SHORT[k]]
            b=row['joint']
            s='不可估' if b is None else f'[{b[0]:+.4f}, {b[1]:+.4f}]'
            cells.append(f"{row['pp']:+.4f} {s}")
        print(f'|{RATES[j]:g} − {RATES[i]:g}|'+'|'.join(cells)+'|')
    print()
    print('## 用另外四库选择一个倍率')
    print()
    print('|留出库|所选倍率|该库成功|该库失败|与固定 0.6 相差的成功次数|')
    print('|---|---:|---:|---:|---:|')
    for i,(r,u) in enumerate(zip(h['multipliers'],h['by_bank'],strict=True)):
        print(f"|{i+1}|{r:g}|{u:,}|{20480-u}|{u-x['by_bank'][i][2]:+}|")
    print()
    print(f"与固定 0.6 相比，成功局数变化为 {h['success']-wins[2]:+} 局。"
          f"按库和任务分层，37,530 个初态成组共同重抽 5,000 次，18 项临界倍数 {x['table']['critical']:.4f}。"
          "这些区间衡量已选模型在评测初态上的抽样波动。留一库没有消除此前挑选模型和时点的影响。"
          "详见[方案](APEX_GRID_CN.md)和[互转计数及区间](apexGridCheck97.json)。")


if __name__=='__main__':
    root=Path(sys.argv[1])
    d=read(root/FILE)
    for k,v in d['files'].items():
        read(root/k,v)
    render(d)
