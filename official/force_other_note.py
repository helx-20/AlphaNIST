"""Seal explanatory counts by leave-one-out initial condition history. No outcome-based tuning."""
from pathlib import Path
import sys
import numpy as np
from force_other import GROUPS,ENDS,TASKS,read,REFERENCE,PAIRS

GROUP=('另有超力','只见其他失败','其余道全成功','仅测一次')
STAGES=('首步超力','第 2–5 步超力','第 6 步起超力','其他安全失败','纯超时')
NAME={'P':'原库','M':'加一倍','MR':'加一倍并重开','C':'超力加权','CR':'超力加权并重开'}


def check(folder,k):
    d=read(folder/f'forceOther{k}.json')
    assert d['end']==k and d['groups']==list(GROUPS) and d['types']==list(ENDS)
    assert d['tasks']==list(TASKS) and sum(d['counts'])==102400
    assert np.array(d['anchor']).sum((0,2)).tolist()==d['counts']
    inputs={f:read(folder/f,h) for f,h in d['inputs'].items()}
    kinds=('P','M','MR') if k==84 else tuple(NAME)
    for a,r in d['rows'].items():
        f=inputs[('hundred' if k==84 else 'force')+'Point'+a+'.json']
        for m,key in zip(kinds,f['order'][1:],strict=True):
            counted=np.array(r['tables'][m])
            assert counted.shape==(5,4,6) and (counted>=0).all()
            assert counted.sum((0,2)).tolist()==d['counts']
            total=f['totals'][key]
            assert counted[:,:,0].sum(1).tolist()==total['by_task']
            assert counted[:,:,1:5].sum((1,2)).tolist()==total['safety']
            assert counted[:,:,5].sum(1).tolist()==total['timeout']
            np.testing.assert_allclose(np.sum(r['expected'][m],0),counted.sum((0,1)))
        if k>84:
            for x,y in PAIRS:
                t=x+'_to_'+y
                v=np.asarray(r['paired'][t])
                assert v.sum(-1).tolist()==r['tables'][x] and v.sum(-2).tolist()==r['tables'][y]
                assert v.sum(1).tolist()==f['reasons']['transfers'][t]
    return d


def combine(d,m,low=85,high=92):
    rows=[r for a,r in d['rows'].items() if low<=int(a)<=high]
    out=np.sum([r['tables'][m] for r in rows],axis=(0,1))
    ref=np.sum([r['expected'][m] for r in rows],axis=0)
    assert out.sum(1).tolist()==[n*len(rows) for n in d['counts']]
    return out,ref


def pc(x,n):
    return f'{100*x/n:.2f}%' if n else '—'


def intro():
    yield '每次都从五库原始初态评测。按第 84 千轮原模型分组。对每一道，先在同库、同任务、同初态中排除这道，再看其余道。其余道有一次超力就归第一类，有失败但无超力归第二类，全成功归第三类，没有其他道的单列。同槽的不同道可能分属不同组。每点四组分母固定，不按后续模型表现改变。五库没有用于训练。\n'
    yield '统计单位为评测试次，跨轮次包含同一批初态，不能按独立样本数解读。分组只描述风险集中程度和结局变化。其他安全失败包含越界和异常，超力优先。\n'


def base(d):
    yield '# 同一起点另一次出现过的失败，能解释多少后续失败\n'
    rows,_=combine(d,'MR')
    f=rows[:,1:4].sum(1)
    yield f"第 85–92 千轮，给有成有败的起点加一倍份额并从安全失败前八步重开（MR），共测 {rows.sum():,} 次。其余道在第 84 千轮全成功的组仍占后来超力的 **{pc(f[2],f.sum())}**（{f[2]:,}/{f.sum():,}）。同槽另有超力的组只占每点试次的 {pc(d['counts'][0],102400)}，但包含后来首步超力的 {pc(rows[0,1],rows[:,1].sum())}。\n"
    yield from intro()
    yield '## 起点的其他道和本次结果\n'
    yield '| 其他道记录 | 每点分母 | 本道超力 | 本道其他安全失败 | 本道纯超时 |'
    yield '|---|---:|---:|---:|---:|'
    for g,v in zip(GROUP,np.sum(d['anchor'],0),strict=True):
        yield f'| {g} | {v.sum():,} | {v[1:4].sum():,} | {v[4]:,} | {v[5]:,} |'
    yield '\n## MR 后续失败中，有多少落在各自的历史风险组\n'
    yield '超力三行看同一起点另有超力的组。后两行合用“只见其他失败”组，其中越界、异常和超时不再细分。分子为该组发生的次数，分母为所有组中该行失败的总次数。\n'
    yield '| 后续失败 | 85–88 千轮 | 89–92 千轮 | 合计 | 合计比例 |'
    yield '|---|---:|---:|---:|---:|'
    for i,s in enumerate(STAGES,1):
        j=int(i>3)
        cells=[]
        for a,b in ((85,88),(89,92),(85,92)):
            block=combine(d,'MR',a,b)[0]
            x,n=block[j,i],block[:,i].sum()
            cells.append(f'{x:,} / {n:,}')
        yield '| '+' | '.join([s,*cells,pc(x,n)])+' |'
    yield '\n## 训练方式和历史分组\n'
    yield 'P 继续原库训练，M 只增加初态份额，MR 再加重开。参照数保留每组的库、任务及同槽试次数构成，每层用该模型当轮的全层超力率折算。仅测一次组按定义与参照相同。\n'
    yield '| 模型 | 历史 | 八点试次数 | 超力 | 超力率 | 参照超力 | 其他安全失败 | 纯超时 |'
    yield '|---|---|---:|---:|---:|---:|---:|---:|'
    for m in REFERENCE:
        obs,ref=combine(d,m)
        for g,x,z in zip(GROUP,obs,ref,strict=True):
            n=x.sum()
            f=x[1:4].sum()
            yield f'| {m} | {g} | {n:,} | {f:,} | {pc(f,n)} | {z[1:4].sum():,.1f} | {x[4]:,} | {x[5]:,} |'
    yield '\n[分组计数](forceOther84.json) · [试次划分](force_other.py) · [超力改表方案](FORCE_DATA_CN.md)\n'
    yield '一次没看到失败不等于风险为零。这里同槽测试次数很少，训练库的每个初态被反复抽到更多次。这些比例不能直接作为训练表能覆盖多少失败的上限。'


if __name__=='__main__':
    print('\n'.join(base(check(Path(sys.argv[1]),84))))
