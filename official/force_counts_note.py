"""Show target, actual sampling probability and coverage changes separately."""
import json,sys
from pathlib import Path
from hashlib import sha256
import numpy as np

TASKS=('大齿轮','16 毫米销','12 毫米销','8 毫米圆杆','RJ45')
GROUPS={'no_history':'没有历史','all_success':'全成功','one_force':'只测一次且超力',
        'all_force_repeated':'至少两次且次次超力','other_all_failed':'其余全失败',
        'success_and_force':'有成功也有超力','success_and_other_only':'有成功和失败但从未超力'}


def verify(root):
    x=json.loads((root/'forceCounts105.json').read_bytes())
    a,b=[(root/f).read_bytes() for f in ('dense97mildbag.json','force105starts.json')]
    assert [sha256(f).hexdigest() for f in (a,b)]==[x['old'],x['new']]
    m,z=[np.asarray(json.loads(f)['copies']) for f in (a,b)]
    t=x['total']
    assert t['moved']==np.abs(z-m).sum()//2==40140
    assert t['lost']==np.sum((m>1)&(z==1)) and t['gained']==np.sum((m==1)&(z>1))
    assert sum(s['moved'] for s in x['tasks'])==t['moved']
    for h in x['tasks']+[t]:
        assert set(h['strata'])==set(GROUPS)
        assert h['all']['slots']==sum(g['slots'] for g in h['strata'].values())
        for k in ('C','M'):
            for u in ('extras','distinct','p','q'):
                assert np.isclose(h['all'][k][u],sum(g[k][u] for g in h['strata'].values()))
            assert h['all'][k]['extras']==h['all']['slots']
        assert np.isclose(sum(h['old_share']),1) and np.isclose(sum(h['new_share']),1)
    for k,u in zip(('M','C'),(m,z),strict=True):
        v=t['all'][k]
        assert v['peak']==u.max()-1 and v['distinct']==np.sum(u>1)
        assert np.isclose(v['ess'],(u.size**2)/np.square(u-1).sum())
    return x


def row(*x):
    print('| '+' | '.join(map(str,x))+' |')


def head(*x):
    print()
    row(*x)
    row('---',*['---:' for _ in x[1:]])


def pair(a,b):
    return f'{a:.2%} → {b:.2%}'


def render(x):
    v=x['total']
    g=v['strata']['success_and_force']
    h=x['tasks']+[v]
    print('# 超力分数乘三，实际多练到哪些起点？')
    print()
    print(f"**曾经成功也曾超力的起点，首张抽样表的合计概率从 {g['M']['q']:.2%} 升到 {g['C']['q']:.2%}。** 此类共有 {g['slots']:,} 个起点，额外份数从 {g['M']['extras']:,} 增加到 {g['C']['extras']:,}。连续多次只出现超力的 11 个起点仍各保留一份。这些都是轨迹历史标签，不能当作新策略的超力率。")
    print()
    print('原表 M 和超力表 C 都使用第 76–84 千轮的训练记录。两表都给每个初态保留一份，再在每个任务内分配一倍额外份数。C 将首步、第 2–5 步和更晚三类超力对应的分数乘三。其他安全失败和超时对应的分数不变。')
    print()
    print('## 从分数到份数')
    print()
    print('原分数中超力占比为 r，任务内按原分数加权的平均占比为 R。原分数非零时，取整前该初态额外份数倍率为 (1 + 2r) / (1 + 2R)。下表按任务列出超力分数占比和取整后调换的份数。合计的分数占比按各任务额外份数加权。')
    head('任务','超力分数占比，M → C','额外份数','更换起点的份数','更换比例','失去加份的初态','新获得加份的初态')
    for k,z in zip((*TASKS,'合计'),h,strict=True):
        n=z['all']['slots']
        row(k,pair(sum(z['old_share'][:3]),sum(z['new_share'][:3])),f'{n:,}',f"{z['moved']:,}",f"{z['moved']/n:.2%}",f"{z['lost']:,}",f"{z['gained']:,}")
    head('任务','M 有加份','C 有加份','M 等效初态','C 等效初态','M 单个最高加份','C 单个最高加份')
    for k,z in zip((*TASKS,'合计'),h,strict=True):
        row(k,*[f"{z['all'][a][u]:,.0f}" for u in ('distinct','ess','peak') for a in ('M','C')])
    print()
    print('等效初态按额外份数 a 计算，公式为 (Σa)²/Σa²。这里不含保底份。它只刻画份数有多集中，不能直接换算成有效梯度样本数。')
    print()
    print('## 从份数到开局')
    print()
    print('目标分布对五个任务各给两成，任务内按份数分配。实际抽样概率还受风险表影响。下表用同一份第 84 千轮风险表，取起步时每抽一次选中该类初态的概率。下次刷新后各组的风险表会独立变化，重开也会影响每步能开始多少局。')
    head('训练历史','初态数','M 额外份数','C 额外份数','目标概率，M → C','起步抽样概率，M → C')
    for k,lab in GROUPS.items():
        z=v['strata'][k]
        row(lab,f"{z['slots']:,}",f"{z['M']['extras']:,}",f"{z['C']['extras']:,}",
            *[pair(z['M'][s],z['C'][s]) for s in ('p','q')])
    head('任务','抽中该任务，M → C','任务内目标为成功与超力混合起点','任务内抽到成功与超力混合起点')
    for k,z in zip(TASKS,x['tasks'],strict=True):
        a=z['all']
        b=z['strata']['success_and_force']
        row(k,pair(a['M']['q'],a['C']['q']),*[pair(*[b[m][s]/a[m][s] for m in ('M','C')]) for s in ('p','q')])
    print()
    print('RJ45 在旧表中已高度集中于有成功也有超力的初态。该类在任务内部抽中率略升，但 RJ45 本身的抽中率下降。只看总份数会漏掉这一步。')
    print()
    print(f"两张表的目标概率总变差距离为 {v['tv_target']:.2%}，起步抽样概率总变差距离为 {v['tv_draw']:.2%}。两者均按全库逐初态的概率差绝对值之和除以二计算。")
    print()
    print('[方案](FORCE_DATA_CN.md) · [分任务和分组计数](forceCounts105.json) · [计算](force_counts.py)')


if __name__=='__main__':
    render(verify(Path(sys.argv[1])))
