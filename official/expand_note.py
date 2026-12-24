"""Summarize the planned families. Avoid ranking untested continuous variants."""
from pathlib import Path
import sys,json
import numpy as np
from expand_report import CODE,POLICY,PIN,FITTED,SCHEMA
from expand_stats import analyze,METHODS,KEYS,TIMES,CAPS

LABEL=('前 24 名','前 48 名','前 96 名','24 增到 48','48 增到 96')


def read(root):
    obj=json.loads((root/'expand76formal.json').read_bytes())
    assert (obj['version'],obj['policy'],obj['center'],obj['head'])==(CODE,POLICY,PIN,FITTED)
    assert obj['mode']=='formal' and obj['n']==256
    assert [r['index']*2+r['rank'] for r in obj['source']]==list(range(16000,16512))
    a=np.array(obj['measure']).reshape(2,32,4,12).transpose(0,2,1,3)
    expected=analyze(a)
    stats=obj['stats']
    assert stats['defined']==expected['defined']
    np.testing.assert_allclose(expected['averages'],stats['averages'])
    if stats['defined']:
        assert (stats['primary_n'],stats['secondary_n'])==(2,50)
        for t in TIMES:
            for m in METHODS:
                for k in KEYS:
                    y=stats['rows'][t][m][k]
                    z=expected['rows'][t][m][k]
                    for field in ('joint','primary','value'):
                        if field in y or field in z:
                            np.testing.assert_allclose(y[field],z[field],atol=1.e-12)
    return obj


def fmt(r,limits='joint'):
    if r['constant']:
        return f"{r['value']:+.4%}（重抽值相同）"
    lo,hi=r[limits]
    return f"{r['value']:+.4%} [{lo:+.4%}, {hi:+.4%}]"


def direction(r):
    if r['constant']:
        return '没有可用区间'
    lo,hi=r['primary']
    return '有净节省' if hi<0 else '净成本增加' if lo>0 else '仍不能确定'


def render(root):
    z=read(root)
    q=z['stats']
    print('# 学习打分的分裂名额扩大后，每步方差怎样变化\n')
    if q['defined']:
        r=q['rows']['all']['raw']
        print('初始名额为每卡 24 个。**增加到 48 个'+direction(r['add25_48'])+'，从 48 增加到 96 个'+direction(r['add49_96'])+'。**')
    else:
        print('重抽或原样本的参照方差有非正值，不报告归一化的区间。[原始收支](expand76formal.json)保留分母及差额。')
    print('\n冻结同一份 72,000 轮策略。每张卡一次排序，取前 96 名全部走两路，前 24、48 名从中取对应子集。四个时点各 64 个双卡批次。主指标是相对不分裂的固定步数方差变化，负数为节省。所有成本按首次终止前实际走过的步数估算，含终止步。')
    if q['defined']:
        print('\n## 增加名额的净变化\n')
        print('主比较只包括[预先约定](EXTEND_DESIGN_CN.md)的两次扩容。二者使用相同的归一化分母。区间同时覆盖两项。')
        print('\n| 扩容 | 原始梯度的方差变化与同时 95% 区间 |')
        print('|---|---:|')
        for name,k in zip(LABEL[3:],KEYS[3:],strict=True):
            print('| '+name+' | '+fmt(r[k],'primary')+' |')
    print('\n## 各档实测\n')
    print('每一档只统计新增的副本。每一对的步数为两条后缀的平均长度，节省量除以成本用总节省量除以总步数。')
    print('\n| 名次 | 实际对数 | 两路都成功 | 一成一败 | 两路都失败 | 平均额外步数 | 每步节省量 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for i,k in enumerate(SCHEMA):
        y=z['by_age']['all'][k]
        n=y['n']
        base=0 if not i else CAPS[i-1]
        assert n==sum(max(0,min(v['eligible'],CAPS[i])-base) for v in z['source'])
        assert sum(x['n'] for x in y['failure_count'])==n
        step=f"{y['d']/n:.2f}" if n else '—'
        gain=f"{y['raw']/y['d']:.2f}" if y['d'] else '—'
        print(f'| {k} | {n:,} | '+' | '.join(f"{r['n']:,}" for r in y['failure_count'])+' | '+step+' | '+gain+' |')
    if q['defined']:
        print('\n## 相对不分裂的累计变化以及时点差别\n')
        print('以下同时区间覆盖五个比较、五个时点口径、两种梯度度量共 50 项，范围比主比较更大。固定分母一列以第 72,000 轮 Adam 的二阶矩逐维缩放梯度和中心向量。两种度量使用相同的分支名单。')
        for t in ('all',*TIMES[:-1]):
            print('\n### '+('四个时点等权汇总' if t=='all' else '已执行 '+t+' 步')+'\n')
            print('| 比较 | 原梯度 | 固定分母缩放后 |')
            print('|---|---:|---:|')
            for name,k in zip(LABEL,KEYS,strict=True):
                print('| '+name+' | '+' | '.join(fmt(q['rows'][t][m][k]) for m in METHODS)+' |')
    print('\n各卡组和时点内按双卡批次配对重抽 10,000 次。区间以冻结的模型和中心向量为条件。这里每个开局最多有一次选择机会。连续训练的空位数量随终止情况变化，不能直接把这份表中的名额用于训练，也不能从方差比例推算成功率增量。')
    print('\n[汇总](expand76formal.json) · [分裂名单](cycle_expand.py) · [复核](expand_report.py) · [区间](expand_stats.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
