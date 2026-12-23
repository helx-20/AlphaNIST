"""Render the six-table diagnostic from the nine unmodified checkpoint digests."""
from pathlib import Path

from trials_index import read

ROOT=Path(__file__).parent
STAMP='6915268a6fd54f205deb35f8935eaf8430f0c1c563294cb47319671ec9b85408'
ARMS={'ordinary':'普通 PPO','history':'半衰期 300','long':'半衰期 900'}
EST=['long-ordinary','history-ordinary','long-history']
FIRST=[66,70,72]
N=20480


def span(x):
    lo,hi=x['interval']
    assert lo<=hi
    return f"{x['pp']:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def verify(plan,r,other):
    assert r['plan']==STAMP and r['tasks']==other['tasks']
    assert plan['matched']==other['plan'] and plan['diagnostic_only'] is True
    assert (r['own_trials'],r['other_trials'],r['trials_per_bank'],r['reps'])==(6*N,12*N,N,5000)
    assert plan['estimands']==EST and set(r['contrasts'])==set(EST)
    assert set(plan['stems'])==set(r['training'])==set(other['training'])
    assert len(plan['catalogs'])==len(r['evaluations'])==6
    assert [x['pair'] for x in plan['catalogs']]==[s for s in FIRST for _ in range(2)]
    assert [x['worker'] for x in plan['catalogs']]==[s+i for s in FIRST for i in (0,1)]
    assert len(set(q['source'] for q in plan['catalogs']))==6
    assert len(set(q['bank'] for q in plan['catalogs']))==6
    records=set()
    for x,b in zip(r['evaluations'],plan['catalogs'],strict=True):
        assert len(x['slots'])==5 and all(0<n<=4096 for n in x['slots'])
        assert sum(x['slots'])<=8192
        assert (x['seed'],x['bank'])==(b['seed'],b['bank'])
        assert set(x['checks'])==set(x['models'])==set(r['training'])
        for key,model in x['models'].items():
            assert r['training'][key]['model']==model['sha']
            assert model['record'] not in records
            records.add(model['record'])
            assert model['success']==sum(model['by_task'])==N-sum(model['safety'])-sum(model['timeout'])
    assert len(records)==54
    for arm in ARMS:
        a=r['scores'][arm]
        assert len(a['success'])==6
        for j,s in enumerate(FIRST):
            name=arm+str(s)
            t=r['training'][name]
            old=other['training'][name]
            for k in ('report','model','log'):
                assert t[k]==old[k]
            assert t['steps']==old['counts']['steps']==262144000
            assert len(t['exposure'])==2
            for i,h in enumerate(t['exposure']):
                b=plan['catalogs'][2*j+i]
                assert (h['bank'],h['worker'])==(b['source'],b['worker'])
                assert 0<h['visited']<=8192 and (h['min_steps']>0)==(h['visited']==8192)
            v=[e['models'][name]['success'] for e in r['evaluations']]
            assert [row[j] for row in a['success']]==v
            own=sum(v[j*2:j*2+2])
            assert [own,sum(v)-own]==[a['own_counts'][j],a['other_counts'][j]]
        for k,n in [('own',6*N),('other',12*N)]:
            assert abs(a[k]['pp']-100*sum(a[k+'_counts'])/n)<1e-10
        assert abs(a['gap']['pp']-a['own']['pp']+a['other']['pp'])<1e-10
    for case in EST:
        e=r['contrasts'][case]
        a,b=[r['scores'][k] for k in case.split('-')]
        for k in ('own','other','gap'):
            assert abs(e[k]['pp']-a[k]['pp']+b[k]['pp'])<1e-10
        for k in ('own','other'):
            assert e['net_'+k]==[x-y for x,y in zip(a[k+'_counts'],b[k+'_counts'],strict=True)]
        for j,x in enumerate(e['by_pair_pp']):
            assert abs(x-100*(e['net_own'][j]-.5*e['net_other'][j])/(2*N))<1e-10
        for i,x in enumerate(e['by_bank_pp']):
            p=[l-h for l,h in zip(a['success'][i],b['success'][i],strict=True)]
            assert e['net'][i]==p
            assert abs(x-50*(3*p[i//2]-sum(p))/N)<1e-10
        for k,n in [('by_pair_pp',3),('by_bank_pp',6)]:
            assert len(e[k])==n and abs(sum(e[k])/n-e['gap']['pp'])<1e-10


def label(case):
    return ' 减 '.join(ARMS[k] for k in case.split('-'))


def render(root=ROOT):
    plan,sha=read(root,'familiarDesign53')
    assert sha==STAMP
    r,_=read(root,'familiarScore53')
    other,_=read(root,'decayScore53')
    verify(plan,r,other)
    x=r['contrasts'][EST[0]]
    cover=[v['visited'] for a in r['training'].values() for v in a['exposure']]
    fully=sum(c==8192 for c in cover)
    sampled=[sum(v['slots']) for v in r['evaluations']]
    lines=['# 开局抽样的收益能否转移到其他训练初态表','',
           '半衰期 900 的开局抽样相对普通 PPO，在自己续训用过的两张表上'
           f"平均变化为 **{x['own']['pp']:+.3f} 个百分点**，在另外两对模型的四张表上"
           f"为 **{x['other']['pp']:+.3f} 个百分点**。两者相差 {span(x['gap'])} 个百分点。",'',
           '沿用[同种子对照](DECAY_CN.md)的九个模型。每个模型在六张表上各测 20,480 局，共 1,105,920 局。'
           '每个策略对应两张续训表，其余四张来自另两对训练种子。每组设置在自用表上共测 122,880 局，在其他表上共测 245,760 局。'
           '同一张表的九次评测共用对应的初态、评测随机种子和设备。仍用 0.9 限幅和 15 秒时限。','',
           '## 五任务平均成功率','',
           '| 设置 | 自用表 | 其他表 | 差值及 95% 区间（百分点） |',
           '|---|---:|---:|---:|']
    for m,label0 in ARMS.items():
        v=r['scores'][m]
        lines.append(f"| {label0} | {v['own']['pp']:.3f}% | {v['other']['pp']:.3f}% | {span(v['gap'])} |")
    lines+=['','## 同一张表上，方法相对对照多提高了多少','',
            '在每张表上，先用该表所属训练对计算增益，减去另两对在同一表上的平均增益。最后对六张表等权平均。'
            '正值表示用自己续训的表评测时，方法相对对照更有利。各列单位为百分点。','',
            '| 比较 | 自用表增益 | 其他表增益 | 两者之差 |',
            '|---|---:|---:|---:|']
    for case in EST:
        e=r['contrasts'][case]
        lines.append('| '+' | '.join([label(case),*(span(e[k]) for k in ('own','other','gap'))])+' |')
    lines+=['','## 按训练对列出增益差','',
            '| 比较 | 66/67 | 70/71 | 72/73 |','|---|---:|---:|---:|']
    for case in EST:
        e=r['contrasts'][case]
        lines.append('| '+' | '.join([label(case),*(f'{z:+.3f}' for z in e['by_pair_pp'])])+' |')
    lines+=['',f'六张表合计 49,152 个互不相同的初态。评测时实际抽中 {sum(sampled):,} 个，按库依次为 '
            +'、'.join(f'{n:,}' for n in sampled)+' 个。'
            +f'18 份分卡训练记录中，{fully} 份用过本表全部 8,192 个初态，'
            f'最少的一份用过 {min(cover):,} 个。只复用表中的任务、类型和物理初态，评测时重新生成材质与动作。'
            '其他表与本轮续训表没有重复的任务和物理初态，无法据此排除早期训练接触过相同或相似的状态。','',
            '在各表各任务内整槽配对重抽 5,000 次，保留九个模型在同一初态上的所有试验，先算差再取区间。'
            '区间只描述已训练策略在抽取初态时的波动。每一训练对的自用表不同，单对差值也受表的难度影响。'
            '这些都是开发数据，不能用于确认成功或补救此前未通过的复核。','',
            '[设计](FAMILIAR.md) · [逐表数据](familiarScore53.json) · [计分脚本](familiar_score.py) · [生成本页](familiar_summary.py)']
    return '\n'.join(lines)


if __name__=='__main__':
    print(render())
