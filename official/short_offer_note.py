"""Summarize opportunities after early failures, never a simulation of a different restart."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np

TASKS=['大齿轮','16 毫米销','12 毫米销','8 毫米杆','RJ45']
NAMES={'backmild':'84–88 千轮','stayback':'88–92 千轮','lateback':'88–92 千轮，后段新开重试'}
DETAIL=['starts','coin','success','unsafe1_8','unsafe9_32','unsafe33_350','timeout','steps',
        'unsafe_no_later','unsafe_same_step','coin_steps']
FIELDS=['unsafe','effective','offered','mature_write','has_mature_start','used_coin','played','played_coin']


def source(root,tag,n=4000):
    file=f'shortOffer97{tag}{n}.json'
    record=json.loads((root/file).read_bytes())
    assert record['arm']==tag and record['n']==n and record['fields']==FIELDS and record['detail']==DETAIL
    seed=80 if tag=='backmild' else 82
    stem=f'{tag.capitalize()}GrowplainS{seed}U{n}.json'
    data=(root/stem).read_bytes()
    assert record['trials']==stem and record['sha']==sha256(data).hexdigest()
    out=[]
    for k,(r,m) in enumerate(zip(record['ranks'],json.loads(data)['ranks'],strict=True)):
        assert m['seed']==r['seed']==seed+k
        x,first,all_=items=[np.array(r[j]) for j in ('offers','first','all')]
        assert x.shape==(8,5,8) and first.shape==all_.shape==(8,5,11)
        assert all(t.dtype.kind in 'iu' and (t>=0).all() for t in items)
        np.testing.assert_array_equal(x[...,6].sum(0),m['recovery']['starts'][1])
        np.testing.assert_array_equal(first[...,0],x[...,4])
        assert (first<=all_).all() and (all_[...,0]<=x[...,6]).all()
        for z in [first,all_]:
            np.testing.assert_array_equal(z[...,2:7].sum(-1),z[...,0])
            assert (z[...,9]<=z[...,8]).all() and (z[...,8]<=z[...,3]).all()
            assert (z[...,1]<=z[...,0]).all() and (z[...,10]<=z[...,7]).all()
        for low,high in ((1,0),(2,1),(3,1),(4,3),(4,2),(5,2),(7,6)):
            assert (x[...,low]<=x[...,high]).all()
        out.append(items)
    assert len(out)==2
    return tuple(a+b for a,b in zip(*out,strict=True))


def pct(a,b):
    return f'{100*a/b:.2f}%' if b else '—'


def report(values,title):
    x,f,t=values
    def row(name,idx,tasks):
        v,w,h=[a[idx,tasks,:].reshape(-1,a.shape[-1]).sum(0) for a in values]
        print(f'| {name} | {v[1]:,} | {v[2]:,} | {pct(v[2],v[1])} | {w[0]:,} | {pct(w[2],w[0])} | {pct(w[8],w[0])} | {h[0]:,} | {pct(h[2],h[0])} |')
    print(f'\n## {title}\n')
    a=x[1:].sum((0,1))
    b=f[1:].sum((0,1))
    c=t[1:].sum((0,1))
    assert a[0]>=a[1]>=a[2]>=b[0]
    print(f'从头走在第 2–8 步发生安全失败共 {a[0]:,} 次。同刻同槽只保留最小道号，剩 {a[1]:,} 次。'
          f'其中 {a[2]:,} 次在被下一次写入覆盖或训练段结束之前至少又抽到过一次，{a[5]:,} 次至少有一次抽签落在读档的那一半。')
    print(f'\n严格留足后续时限时，有 {a[3]:,} 次写入在时间上允许再次从头走满 350 步，其中 {b[0]:,} 次有实际的同槽重访。'
          f'每次写入只看首次这样的重访，{b[2]:,} 次成功，{b[3]:,} 次在头八步再次安全失败，'
          f'其中 {b[9]:,} 次恰好在原来的同一步失败。')
    print(f'\n若沿用原来的随机数，固定已发生的抽签机会，{c[1]:,} 次完整重访会抽中从中途走。'
          f'这些试次原来从头走了 {c[10]:,} 步，占两卡训练步数的 {pct(c[10],1048576000)}。'
          '实际改变起步时点后，后续机会及结果会变化。\n')
    print('| 原失败步或任务 | 有效写入 | 曾重访 | 重访占比 | 留足时限首访 | 首访成功率 | 不晚于原步安全失败 | 全部完整重访 | 成功率 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for i in range(8):
        row(str(i+1),i,slice(None))
    row('2–8 合计',slice(1,None),slice(None))
    for j,task in enumerate(TASKS):
        row(task+' 第 2–8 步',slice(1,None),j)


def main(root,names):
    print('# 早期安全失败之后，同一初态还有多少训练机会？\n')
    print('提前八步重开的旧规则在原第 1–8 步发生安全失败时清空该初态的旧档。这里追踪被清空的那一次写入，'
          '只检查同卡训练记录中此后抽到相同初态的情况。第 1 步之前只有原初态，单列作参照。'
          '**下表中重访全部从头走，未检验走到一半时还能否挽回。**')
    for tag in names:
        report(source(root,tag),NAMES[tag])
    print('\n## 计数方法\n')
    print('把训练开始记作时刻 0。在时刻 t 结束的安全失败，最早供起步时刻 t+2 的开局使用。'
          '起步时刻 t+1 的下一局在同一轮先抽签、后写入，因此使用更早的历史。'
          '首访取可用后最早的同槽起步，若同时起步则取道号最小者。曾重访只要求实际执行至少一次动作。'
          '完整重访按起步时刻筛选，最迟为 128,000−350。时限留足以免仅保留很快结束的开局。'
          '各段独立从空档开始。记录以写入事件为单位，允许同一初态多次出现。')
    print('\n[计算脚本](short_offer.py) · [逐步对照测试](test_short_offer.py) · '+
          ' · '.join(f'[{NAMES[k]}](shortOffer97{k}4000.json)' for k in names))


if __name__=='__main__':
    assert sys.argv[2] in ('main','check')
    main(Path(sys.argv[1]),['lateback'] if sys.argv[2]=='check' else ['backmild','stayback'])
