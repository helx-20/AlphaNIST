"""Describe history visibility with training records only, at common fixed distributions."""
from pathlib import Path
import sys
import numpy as np
from dense_stage_note import read

LABEL=['首步超力','第 2–5 步超力','第 6 步起超力','其他安全失败','纯超时','任意时段超力','任意失败']
ORDER=['first','two_five','later','other_safety','timeout','force','failure']


def check(root):
    d=read(root/'forceHistory105.json')
    standard=read(root/'forceForward105.json')
    assert (d['history'],d['future'])==(standard['history'],standard['future'])
    assert d['draws']==[1,2,4,8,16,32] and d['short']==[0]*6
    assert d['schedules']==[88,92,96,100] and d['slots']==262144 and d['attempts']==35728420
    assert [e['event'] for e in d['events']]==ORDER
    for law in ('uniform','M','C'):
        for i,event in enumerate(d['events']):
            s=event['views'][law]
            v=np.array(s['total'])
            limited=np.array(s['limited'])
            assert limited.shape==(4,6,2) and v.shape==(4,5)
            assert np.all(limited[:,:,1]<=limited[:,:,0]+1.e-13) and np.all(limited[:,0,1]<1.e-13)
            assert np.all(np.diff(limited,axis=1)>=-1.e-13)
            slots=s['slots']
            np.testing.assert_allclose(np.add(slots['seen'],np.add(slots['clean'],slots['other_only'])),v)
            np.testing.assert_allclose(np.add(slots['mixed'],slots['no_success']),slots['seen'])
            for j,name in enumerate(('seen','mixed')):
                assert np.all(limited[:,-1,j]<=np.sum(slots[name],1)+1.e-12)
            if i>=5:
                k=3 if i==5 else 5
                np.testing.assert_allclose(v,np.sum([m['views'][law]['total'] for m in d['events'][:k]],0))
            elif law!='uniform':
                assert d['hashes'][law]==standard['tables'][law]['table']
                orig=[[entry['frequencies'][i] for entry in standard['windows'][str(w)]['laws'][law]] for w in d['schedules']]
                np.testing.assert_allclose(v,orig)
    return d


def pct(a,b):
    return f'{100*a/b:.2f}%'


def note(d):
    def view(i,law='uniform'):
        return d['events'][i]['views'][law]
    def fraction(i,key,law='uniform'):
        r=view(i,law)
        return pct(np.sum(r['slots'][key]),np.sum(r['total']))
    r=view(5)
    total=np.sum(r['total'])
    limited=np.sum(r['limited'],0)
    yield '# 每个训练起点多试几次，能提前看见多少超力\n'
    yield (f"在实际训练库里，后续超力有 **{fraction(5,'seen')}** 出现在过去就有过超力的起点，"
           f"占全部后续超力 **{fraction(5,'mixed')}** 的起点还成功过。若每个起点只随机保留四次历史，"
           f"能看到超力的比例降到 **{pct(limited[2,0],total)}**。以上都按五任务等权、任务内起点等权计算。\n")
    yield (f"采用第 76–84 千轮的 {d['attempts']:,} 次已完成的训练记录，{d['slots']:,} 个起点各试过 {d['nmin']}–{d['nmax']:,} 次。"
           "以后四个四千轮窗口均取原库从头训练，不含读档。每窗先用该槽实际完成的试次算失败率，再按指定初态概率折算。四窗等权合并分子和分母。"
           "这是一项历史覆盖分析。改变训练抽样以后，策略和失败率也可能变化。\n")
    yield '## 只保留部分历史\n'
    yield '分母为后续对应模式的失败量。分子还要求旧记录中至少出现过一次相应失败。各列只改变可见的历史条数，不改变后续失败量。\n'
    yield '| 后续模式 | 1 次 | 2 次 | 4 次 | 8 次 | 16 次 | 32 次 | 全部 | 全部且成功过 |'
    yield '|---|---:|---:|---:|---:|---:|---:|---:|---:|'
    for i,label in enumerate(LABEL):
        r=view(i)
        vals=[pct(w,np.sum(r['total'])) for w in np.sum(r['limited'],0)[:,0]]
        yield '| '+' | '.join([label,*vals,fraction(i,'seen'),fraction(i,'mixed')])+' |'
    yield '\n同一初态历史共 n 次，其中 f 次失败、c 次是相应类型。从中不放回抽 k 次，没抽到指定的 b 次记录的概率为 H(b) = C(n−b,k) / C(n,k)。看见该类型的概率为 1−H(c)，且还见过成功的概率为 1−H(c)−H(n−f)+H(n−f+c)。直接计算精确概率，无需再跑模拟。\n'
    yield '## 不同初态分布下，哪些后续失败有机会加份\n'
    yield 'M 是只看成败分歧的起始抽样表，C 是把超力对应的分数乘三后重分配的起始抽样表。两表都使用 84 千轮风险值。仍用同样的后续原库记录，比较同一批失败在三种权重下的构成。\n'
    yield '| 分布 | 失败类型 | 每万次 | 历史同类 | 同类且成功过 | 历史全胜 | C 比 M 份数更多 |'
    yield '|---|---|---:|---:|---:|---:|---:|'
    for law in ('uniform','M','C'):
        for i in (5,6):
            v=view(i,law)
            cells=[fraction(i,j,law) for j in ('seen','mixed','clean','more_in_C')]
            label='任务内等权' if law=='uniform' else law
            yield '| '+' | '.join([label,LABEL[i],f"{2500*np.sum(v['total']):.2f}",*cells])+' |'
    yield '\n## 分窗看超力\n'
    yield '| 原库训练段（千轮） | 历史超力过 | 超力且成功过 | 历史全胜 |'
    yield '|---|---:|---:|---:|'
    r=view(5)
    for j,k in enumerate(d['schedules']):
        v=[pct(np.sum(r['slots'][m][j]),np.sum(r['total'][j])) for m in ('seen','mixed','clean')]
        yield f'| {k-4}–{k} | '+' | '.join(v)+' |'
    yield '\n[计算和逐项分母](forceHistory105.json) · [同一时段的重复性](FORCE_FORWARD_CN.md) · [五库另一次尝试](FORCE_OTHER_BASE_CN.md)\n'
    yield '五库每个起点仅有少量重复，且模型和初态库不同。训练库中的随机删减只说明历史条数本身会影响可见比例。五库的分组没有参与训练，也不能由这张表断言超力加权能提高成功率。'


if __name__=='__main__':
    print('\n'.join(note(check(Path(sys.argv[1])))))
