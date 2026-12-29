"""Decompose the two registered changes of training-data allocation by other-lane history."""
from pathlib import Path
import sys
import numpy as np
from force_other_note import check,combine,intro,pc,GROUP,PAIRS


def note(folder,k):
    assert k in (88,92)
    base=check(folder,84)
    panels=[check(folder,t) for t in range(88,k+1,4)]
    yield f'# 超力加权影响了哪些初态，第 85–{k} 千轮\n'
    yield '[起点分组](FORCE_OTHER_BASE_CN.md) · [训练方案](FORCE_DATA_CN.md)\n'
    yield from intro()
    yield 'M 和 MR 的附加份额按同一起点有成有败的频率分配，C 和 CR 只把其中超力对应的分数乘三，再在任务内重新分配等量份额。MR 和 CR 可从失败前八步重开。\n'
    for d in panels:
        assert d['anchor']==base['anchor'] and d['counts']==base['counts']
        for a,v in d['rows'].items():
            for m in ('P','M','MR'):
                assert v['tables'][m]==base['rows'][a]['tables'][m]
        end=d['end']
        yield f'## 第 {end-3}–{end} 千轮\n'
        yield f'[分任务汇总](forceOther{end}.json)为同编号试次的配对计数。挽回是改表后从失败变成功，丢失反之。失败变化为新减旧，负数表示该类失败减少。各组最后三列之和等于净增成功取反。\n'
        for x,y in PAIRS:
            t=x+'_to_'+y
            z=sum(np.array(r['paired'][t]).sum(0) for r in d['rows'].values())
            assert z.sum((1,2)).tolist()==[4*q for q in d['counts']]
            np.testing.assert_array_equal(z.sum(-1),combine(d,x)[0])
            np.testing.assert_array_equal(z.sum(-2),combine(d,y)[0])
            yield f'### {y} 对 {x}\n'
            yield '| 起点其他道 | 试次数 | 原超力 | 挽回 | 丢失 | 净增成功 | 超力变化 | 其他安全失败变化 | 纯超时变化 |'
            yield '|---|---:|---:|---:|---:|---:|---:|---:|---:|'
            for group,mat in zip((*GROUP,'合计'),[*z,z.sum(0)],strict=True):
                gain=mat[1:,0].sum()
                loss=mat[0,1:].sum()
                old=mat[1:4,:].sum()
                diff=mat.sum(0)-mat.sum(1)
                assert diff[0]==gain-loss and diff.sum()==0
                yield (f'| {group} | {mat.sum():,} | {old:,} | {gain:,} | {loss:,} | {gain-loss:+,} | '
                       f'{diff[1:4].sum():+,} | {diff[4]:+,} | {diff[5]:+,} |')
            yield ''
        yield '### 超力发生时段\n'
        yield '表中为四点合计的超力次数变化。出现时段可能改变，也可能与成功或其他失败互转。\n'
        yield '| 比较 | 起点其他道 | 首步 | 第 2–5 步 | 第 6 步起 | 原超力率 | 新超力率 |'
        yield '|---|---|---:|---:|---:|---:|---:|'
        for x,y in PAIRS:
            old,new=(combine(d,v)[0] for v in (x,y))
            for g,b,c in zip(GROUP,old,new,strict=True):
                q=c-b
                yield (f'| {y}−{x} | {g} | {q[1]:+,} | {q[2]:+,} | {q[3]:+,} | '
                       f'{pc(b[1:4].sum(),b.sum())} | {pc(c[1:4].sum(),c.sum())} |')
        yield ''
    yield '风险越高的组不一定贡献最多的净变化。原始试次数、失败率和改善量应分别看。这里没有按分组选择模型，整体结论仍以事前登记的 18 项同时区间为准。'


if __name__=='__main__':
    print('\n'.join(note(Path(sys.argv[1]),int(sys.argv[2]))))
