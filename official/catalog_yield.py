"""Descriptive cross-check, after the endpoint lock. No changes to model selection."""
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import sys

from catalog_rank_note import read as ranked
from global_diversity import NAMES,MATCHES,read
from uniform_strength_note import verify,combine

METHODS=tuple(NAMES)
CONTROL='flatplain'
NOSPLIT=('poolplain','flowplain','histplain',CONTROL)
SPLIT=tuple(MATCHES[:4])
LABELS=('失败路径','失败开局','实际开局 ESS','PPO 终止行 ESS','均匀轨迹估计的开局 ESS')


def agreement(pairs,predictor,success):
    """Count ties once, even when both the predictor and success are tied."""
    same=opposite=ties=0
    for a,b in pairs:
        x,y=predictor[a],predictor[b]
        u,v=success[a],success[b]
        assert a!=b and all(math.isfinite(i) for i in (x,y,u,v))
        if x==y or u==v:
            ties+=1
        elif (x>y)==(u>v):
            same+=1
        else:
            opposite+=1
    return same,opposite,ties


def actual(folder):
    ref=json.loads((folder/'uniformTransfer63.json').read_bytes())
    assert ref['budget']==5000 and ref['control']==CONTROL
    assert ref['cohort']==sha256((folder/'cohort635000flatplain.json').read_bytes()).hexdigest()
    assert set(ref['sources'])==set(METHODS)-{'poolplain'}
    grid=verify(folder)
    panel=combine(grid,list(grid))
    rows={}
    for m in METHODS:
        cohort=read(folder,m,5000)
        if m!='poolplain':
            assert ref['sources'][m]==cohort['source']
        d=cohort['full']['per_10k']
        projected=panel['pooltree' if m in (CONTROL,'poolplain') else m][0 if m==CONTROL else 4]
        rows[m]=(d['paths'],d['roots'],d['root_ess'],d['loss_root_ess'],projected['ess_per_10k'][0])
        assert all(math.isfinite(x) and x>0 for x in rows[m])
        if m in NOSPLIT:
            assert d['paths']==d['roots']
    assert rows['poolplain'][-1]==rows['pooltree'][-1]
    return rows


def outcomes(folder):
    rank,lock=ranked(folder)
    full=json.loads((folder/'catalog59.json').read_bytes())
    assert full['closed_endpoint'] and full['at']==59000
    scores=lock['scores']
    for m in METHODS:
        a=json.loads((folder/f'Search{m.capitalize()}S66U5000.json').read_bytes())
        release=full['training'][m+'59']
        assert release['sha']==a['model']['sha'] and release['parent']==a['start']==full['parent']
        assert (release['entropy_on'],release['entropy_off'])==(4000,1000)
        assert scores[m]==full['counts'][m]['clean']==full['totals'][m+'59']['success']
    assert scores[rank['selected']]==max(scores[m] for m in METHODS if m!=CONTROL)
    return scores


def tally(rows,scores):
    families=(tuple(combinations(METHODS,2)),tuple(combinations(NOSPLIT,2)),SPLIT)
    assert tuple(map(len,families))==(28,6,4)
    output=[]
    for i in range(len(LABELS)):
        predictor={m:rows[m][i] for m in METHODS}
        values=[agreement(p,predictor,scores) for p in families]
        assert [sum(c) for c in values]==[28,6,4]
        output.append(values)
    return output


def render(folder):
    scores=outcomes(folder)
    rows=actual(folder)
    counts=tally(rows,scores)
    lead=max(METHODS,key=scores.get)
    print('# 训练时遇到更多失败，终点成功率也更高吗？\n')
    print('比较同一份官方起点、同样 5,000 轮和相同熵日程下的八条训练。'
          '在全部 28 对中，训练时失败路径更多且终点成功率更高的有 '
          f'{counts[0][0][0]} 对。用失败开局的权重有效样本量（ESS）来排，有 '
          f'{counts[2][0][0]} 对同向。实际成绩最高的方案为{NAMES[lead]}'
          f'（{scores[lead]:,} / 102,400）'
          +('，有并列。' if list(scores[m] for m in METHODS).count(scores[lead])>1 else '。'))
    print('\n## 每万仿真步的训练统计与第 59,000 轮评测\n')
    print('| 方案 | 失败路径 | 失败开局 | 实际开局 ESS | PPO 终止行 ESS | 均匀轨迹估计的开局 ESS | 五库成功率 | 比均匀多成功的局数 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for m in sorted(METHODS,key=scores.get,reverse=True):
        print(f'| {NAMES[m]} | '+' | '.join(f'{v:.4f}' for v in rows[m])
              +f' | {scores[m]/102400:.3%} | {scores[m]-scores[CONTROL]:+,} |')
    print('\n前四列来自[各自实际的训练轨迹](GLOBAL_DIVERSITY_CN.md)。失败开局只要求至少一支失败。'
          '两列实际 ESS 都先合并同一开局的失败分支权重，再取权重和的平方除以平方和，'
          '分别使用开局概率校正乘分支权重，以及 PPO 归一化后的实际终止行权重。')
    print('\n最后一列 ESS 来自[同一批均匀轨迹上的估计](UNIFORM_STRENGTH_CN.md)。'
          '按开局时刻分段，末尾留足 350 步。只替换开局表，保留均匀策略的局长和结局，不模拟分裂。'
          '实际统计按终止时刻计数，故均匀组两种口径也有小差异。固定风险两条线共用同一张表，按并列处理。其余方法的表会随训练记录而改变。\n')
    print('## 两两比较\n')
    print('每格依次列出**同向 / 反向 / 并列**的对数。任一侧数值相同就计一次并列，使用舍入前的值。'
          '不分裂列含三种重采样和均匀 PPO。末列比较每种方法加分裂相对其不分裂版本的变化，逐槽历史有两种分裂比例。\n')
    print('| 排序指标 | 全部 28 对 | 不分裂 6 对 | 同方法加分裂 4 对 |')
    print('|---|---:|---:|---:|')
    for label,c in zip(LABELS,counts,strict=True):
        print(f'| {label} | '+' | '.join(' / '.join(map(str,t)) for t in c)+' |')
    print('\n| 加分裂的方案 | 每万步失败路径变化 | 每万步实际开局 ESS 变化 | 五库成功局数变化 |')
    print('|---|---:|---:|---:|')
    for a,b in SPLIT:
        print(f'| {NAMES[b]} | {rows[b][0]-rows[a][0]:+.4f} | {rows[b][2]-rows[a][2]:+.4f} | {scores[b]-scores[a]:+,} |')
    print('\n每种方案只训练一次，同一条训练参与多对比较。28 对共享八个模型，不能据此计算独立试验的显著性。'
          '较弱的策略也可能产生更多失败，权重集中程度不能直接衡量梯度质量。'
          '表中数字只用于描述本轮，方法已按[终点成绩](CATALOG_RANK_CN.md)锁定，仍要靠换种子复核。')
    print('\n[计算](catalog_yield.py) · [测试](test_catalog_yield.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
