"""Frozen-offer contrasts. These are one-decision quantities, not projections of training success."""
import sys,json,hashlib
from pathlib import Path
import numpy as np

root=Path(sys.argv[1])
tags={'backmild':'84–88','stayback':'88–92','lateback':'88–92 千轮首次读档组'}
bins=['9–32','33–39','40–64','65–350']
tasks=['大齿轮','16 毫米销','12 毫米销','8 毫米杆','RJ45']
show=list(tags) if sys.argv[2]=='check' else list(tags)[:2]
print('# 多读第 33 步以后才发生安全失败的存档，会增加多少晚段练习？')
print()
if sys.argv[2]=='check':
    print('在前两段之外，补看从 88 千轮才开始读档的训练线。若把原第 33 步起发生安全失败的档从一半改为八分之七概率读档，固定已有抽签机会，三份记录各多遇到约五万次晚段安全失败，同时各少走约两千三百万步晚段动作。这反映了训练数据向容易出错的时点集中，实际效果还要看续训。')
else:
    print('固定前两段实际抽签机会，把原失败在第 33 步及以后的档从一半改成八分之七概率读档。每段约有 120 万次从头开局改为读档。按原局龄算，两段遇到的晚段安全失败各增加约五万次，晚段实际动作却都减少了两千多万步。训练会更集中在容易出错的几步。')
print()
print('每次只看抽签前已有的存档。原完整开局第 n 步安全失败，读档从原第 n−7 步开始，读档后走 L 步，原第 33 步及以后的步数是 max(0, L−max(0, 40−n))。第 33–39 步的档还可能走到前 32 步，40 步起的档必定全在晚段。未读档从第 1 步开始。超时单列。')
print()
print('只纳入当前训练段还剩至少 350 步的开局。若原档发生于第 33 步以后（含第 33 步），八分之七相对一半，每次抽签多 3/8 概率读档。开局替换量直接用机会数乘 3/8。对步数、失败数等结果，原日志两臂抽中概率均为 1/2，故变化估计为 3/4 乘以原日志中读档组总量减从头组总量。总步数先逐局减去 64 再计算差值，减少两臂人数不等的噪声。每个存档的首次机会只取按时间和道号排序的第一条。')
print()
print('这些是同一批训练开局只改当次抽签的估计。策略、后续重置次数和新档供给会随训练变化。该表无法给出固定总步数下的实际训练效果，也没有用评测库生成训练数据。')
for t in show:
    name=f'offer97{t}4000.json'
    a=json.loads((root/name).read_bytes())
    assert hashlib.sha256((root/a['parent']).read_bytes()).hexdigest()==a['sha']
    assert a['bands']==[32,39,64,350] and a['n']==4000 and a['arm']==t
    starts=sum(q['starts'] for q in a['ranks'])
    work=sum(q['steps'] for q in a['ranks'])
    raw=np.sum([q['all'] for q in a['ranks']],0)
    single=np.sum([q['first'] for q in a['ranks']],0)
    assert raw.shape==single.shape==(4,5,2,13) and np.all(single<=raw)
    def shift(x):
        one,two=x.astype(float)
        d=(two-one)*.75
        d[5]-=d[0]*64
        d[0]=x[:,0].sum()*.375
        return d
    print()
    print(f'## {tags[t]}'+(' 千轮' if t!='lateback' else ''))
    print()
    print(f'本段共 {starts:,} 次可完整观察的开局，走了 {work:,} 步。其中 {raw[1:,:,:,0].sum():,} 次有原失败在晚段的存档，占 {raw[1:,:,:,0].sum()/starts:.2%}。[逐卡分表]({name})')
    print()
    print('| 原失败步 | 抽签结果 | 开局数 | 执行过晚段动作 | 晚段步数 | 启动后第 1–4 步安全失败 | 第 5–8 步 | 原局龄晚段安全失败 | 超时 |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|')
    for b,rows in zip(bins,raw.sum(1),strict=True):
        for mode,v in zip(('从头','读档'),rows,strict=True):
            n=v[0]
            print(f'| {b} | {mode} | {n:,} | {v[6]/n:.2%} | {v[7]:,} | {v[11]/n:.2%} | {v[12]/n:.2%} | {v[9]/n:.2%} | {v[4]/n:.2%} |')
    print()
    print('增加读档概率后的差值，按实际观察的开局总数计。末行只用每档第一次机会，已含在合计中。')
    print()
    print('| 范围 | 多读档次数 | 总步数差 | 晚段步数差 | 前 32 步安全失败差 | 晚段安全失败差 | 超时差 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    rows=raw[1:].sum(0)
    for label,v in zip([*tasks,'合计','只取首次'],[*rows,rows.sum(0),single[1:].sum((0,1))],strict=True):
        d=shift(v)
        print('| '+label+' | '+' | '.join(f'{d[i]:+,.1f}' for i in [0,5,7,8,9,4])+' |')
