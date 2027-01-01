"""Read back the residual-failure overlap and same-start permutation reference."""
from pathlib import Path
import sys,json
import numpy as np


def show(d):
    assert d['ages']==[113,114,115,116] and len(d['raw'])==8 and len(d['initial'])==5
    names=['大齿轮','16 毫米销','12 毫米销','8 毫米杆','RJ45']
    a=d['half']['all']
    b=d['native']['all']
    common=d['common_all']
    assert 0<=common<=min(a['repeats'][4],b['repeats'][4])
    print('# 继续训练后，哪些失败会重复出现')
    print()
    print(f"五成噪声下，113,000 轮的 262 次失败中，有 **{a['repeats'][4]} 次**在接下来三个保存点也全部失败，"
          f"另外 {262-a['repeats'][4]} 次至少成功过一次。四点、两种噪声下都失败的同一试次有 **{common} 次**。")
    print()
    print('每个保存点都用原版仿真器从头评测，固定五库、任务、初态、道、随机种子和显卡顺序。'
          '共 102,400 次试验，37,530 个不同初态。重复失败只描述这四次测试，不能证明场景不可解。')
    print()
    print('## 同一试次，在四个保存点分别失败几次')
    print()
    print('| 测试时的动作噪声 | 0 次 | 1 次 | 2 次 | 3 次 | 4 次 |')
    print('|---|---|---|---|---|---|')
    for label,v in [('原噪声',b),('五成噪声',a)]:
        assert sum(v['repeats'])==102400 and sum(i*x for i,x in enumerate(v['repeats']))==sum(102400-x[0] for x in v['causes'])
        print('| '+label+' | '+' | '.join(f'{k:,}' for k in v['repeats'])+' |')
        print('| 同初态内打乱 | '+' | '.join(f'{k:,.2f}' for k in v['shuffled'])+' |')
    print()
    print('打乱参照保持每个初态在各轮的失败次数，在该初态内独立重排四轮的试次顺序。表中给出精确期望。'
          '单次出现的 8,383 个初态不受打乱影响。实测和打乱的差异也可能来自固定道和共享随机流。')
    print()
    print('## 从 113,000 轮失败的试次往后看')
    print()
    print('| 噪声 | 可比的起点失败数 | 后续比较 | 114,000 | 115,000 | 116,000 |')
    print('|---|---|---|---|---|---|')
    for label,v in [('原噪声',b),('五成噪声',a)]:
        n=v['opportunities']
        assert n>0 and n+v['singleton_bad']==102400-v['causes'][0][0]
        for arm,key in [('同一试次','same'),('换同初态另一试次','other')]:
            print(f"| {label} | {n} | {arm} | "+' | '.join(f'{h/n:.2%}' for h in v[key])+' |')
    print()
    print('这些百分数是后续仍失败的比例。只纳入同初态有多次试验的起点失败，每次起点失败权重相同。'
          '换一试次时，在原试次之外的所有同初态结果中等概率取一次。两行使用相同的分母，未新增仿真。')
    print()
    print('## 从原噪声减到五成后，同一试次的变化')
    print()
    print('| 轮次 | 两档都失败 | 转成功 | 转失败 | 净增成功 |')
    print('|---|---|---|---|---|')
    for j,(k,rows) in enumerate(zip(d['ages'],d['changed'],strict=True)):
        t=np.array(rows)
        assert t.sum(1).tolist()==b['causes'][j] and t.sum(0).tolist()==a['causes'][j]
        gain=t[1:,0].sum()
        lose=t[0,1:].sum()
        print(f'| {1000*k:,} | {t[1:,1:].sum()} | {gain} | {lose} | {gain-lose:+} |')
    print()
    print('## 五成噪声下连续四点都失败的任务')
    print()
    print('| 任务 | 起点失败 | 四点都失败 | 四点失败类型相同 | 初态的所有试次均连续失败 |')
    print('|---|---|---|---|---|')
    for k,x in zip([*names,'合计'],[*d['half']['by_task'],a],strict=True):
        print(f"| {k} | {x['trials']-x['causes'][0][0]} | {x['repeats'][4]} | {x['same_cause']} | {x['all_seen']} |")
    print()
    print('最后一列仍以试次计数，包含只见过一次的初态。失败分为超力、其他安全失败和纯超时。'
          '这项补充不参与选模型，也不把评测初态、失败名单交给训练。')
    print()
    print('[四点趋势](TREND_CN.md) · [四十份原始记录的摘要和各任务计数](trendOverlap137.json) · [配对复算](trend_overlap.py)')


if __name__=='__main__':
    show(json.loads((Path(sys.argv[1])/'trendOverlap137.json').read_bytes()))
