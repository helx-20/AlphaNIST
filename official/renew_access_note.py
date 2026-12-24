"""Human-readable accounting of the historical eligibility and pre-weighting ablation."""
from pathlib import Path
import json
import numpy as np
import sys


def report(folder,n):
    d=json.loads((folder/f'renewAccess{n}.json').read_bytes())
    ref=json.loads((folder/f'renewBinary{n}.json').read_bytes())
    assert d['updates']==n==ref['updates']
    print(f'# 分裂检查能碰到哪些开局 · {n:,} 轮\n')
    print('按原道最终结果分组。出生后留足 350 步，每次真正开局只计一次，借给副本的新道不计。重排保留同刻所有竞争者，包括统计截点以后出生的开局。使用训练记录的真实重置串和每 8 步的整道分数，每次重建候选和入选者都与原件核对。\n')
    for key,title in [('head','学习打分'),('duration','时长校正')]:
        g=d['groups'][key]
        orig=ref['groups'][key]
        assert g['proof']==orig['proof']
        rows=np.array(g['best']['n'])
        assert rows.sum()==orig['all']['roots'] and rows[:,0].sum()==orig['all']['split']
        total=sum(r['selected'] for r in g['ranks'])
        checks=2*(n*4-1)
        limited=sum(r['restricted'] for r in g['ranks'])
        print('## '+title+'\n')
        print(f'两卡共 {checks:,} 次检查，实际分裂 {total:,} 次。新道数限制了 {limited:,} 次检查的名额。下面的名次取每个开局从第 32 步起至第 128 步止、首次终止之前的最佳名次。同分按道号稳定排序。\n')
        print('|原道结果|口径|开局总数或权重和|分过|不晚于第 32 步终止|等不到下次检查|进过前 20 仍无空位|21–40|41–80|80 以后|')
        print('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
        for q,scale in [('n','次数'),('w','出生权重')]:
            for row,label in zip(np.array(g['best'][q]),['成功','安全失败','纯超时'],strict=True):
                a=[label,scale,f'{row.sum():,.{0 if q=="n" else 2}f}']
                print('|'+'|'.join(a+[f'{r/row.sum():.3%}' for r in row])+'|')
        print('\n出生权重使用完整的 p/q，反映抽样调整后的覆盖，未把原道已分出的半权扣掉。原道是否失败和两条中任一路失败是不同问题。\n')
        print('|任务|原道安全失败|不晚于第 32 步|分过|未进过前 80 且有检查|')
        print('|---|---:|---:|---:|---:|')
        t=np.array([v['best']['n'] for v in g['ranks']]).sum(0)[:,1]
        for task,row in zip(d['tasks'],t,strict=True):
            print(f'|{task}|{row.sum():,}|{row[1]:,}|{row[0]:,}|{row[-1]:,}|')
        print('\n### 同一次检查去掉开局权重平方\n')
        print('|原道结果|实际选过|新排选过|新增|失去|净变化|新排重复占位|净变化按出生权重|')
        print('|---|---:|---:|---:|---:|---:|---:|---:|')
        slots=np.array([r['slots'] for r in g['ranks']]).sum(0)
        assert slots[:,0].sum()==slots[:,1].sum()==total
        for i,label in enumerate(['成功','安全失败','纯超时']):
            _,lost,extra,both=g['swap']['n'][i]
            wt=g['swap']['w'][i]
            assert lost+both==slots[i,2]
            print(f'|{label}|{lost+both:,}|{extra+both:,}|{extra:,}|{lost:,}|{extra-lost:+,}|{slots[i,3]-extra-both:,}|{wt[2]-wt[1]:+,.1f}|')
        ties=sum(r['ties'] for r in g['ranks'])
        print(f'\n分数除以出生权重的平方后，入选边界恰好并列 {ties:,} 次。同一开局可以在不同检查中被重排反复选中，覆盖按进程和原开局去重，额外占位单列。重排沿用真实历史，不能预测换规则后新副本会怎么走。\n')
    if n==4000:
        print('## 判断\n')
        print('两种规则都在能够分裂之前失去了大部分原道安全失败。即使把每次名额加到 80，按旧名单也不会覆盖大部分遇过检查的安全失败。移除开局权重对时长校正组的纯超时覆盖影响更大。真正要检验的是分得更早能否节省足够的梯度方差，抵偿通常更长的副本。两条分支即使都成功，梯度也可能不同。\n')
    print(f'[汇总数据](renewAccess{n}.json) · [逐检查还原](renew_access.py) · [两路成败及代价](RENEW_BINARY{n}_CN.md)')


if __name__=='__main__':
    report(Path(sys.argv[1]),int(sys.argv[2]))
