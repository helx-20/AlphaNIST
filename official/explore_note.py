"""Report the triggered history comparison separately, without assigning another pass or fail."""
from pathlib import Path
import sys
import numpy as np

from explore_condition import CANDIDATE,CONTROL,SELECTED,FIRST,CHOICE,rationale
from explore_effect import AGES,METHODS,labels
from grow_progress import here,digest,verify,TASK_NAMES
from replica_build import SMOKE
from replica_note import key,endpoint,stable,estimate,exposure,OFFICIAL,N,STEPS

NAMES={CONTROL:'均匀 PPO',SELECTED:'更新风险',CANDIDATE:'逐槽历史'}
FIELDS=('clean','safety','timeout')


def rebuild(stats,by_task,by_bank):
    # time, seed, method, outcome, stratum
    assert by_task.shape==by_bank.shape==(3,2,3,3,5)
    counts=by_task.sum(-1)
    assert np.array_equal(counts,by_bank.sum(-1))
    assert np.all(by_task.sum(-2)==N//5) and np.all(by_bank.sum(-2)==N//5)
    assert stats['successful']==counts[...,0].tolist()
    assert stats['exploratory'] and set(stats['stats'])==set(labels())
    assert tuple(stats['methods'])==METHODS and tuple(stats['ages'])==AGES and tuple(stats['seeds'])==FIRST
    for field,t in [('by_task',by_task),('by_bank',by_bank)]:
        for i,m in enumerate(METHODS[:2]):
            diff=t[:,:,2]-t[:,:,i]
            for stage,z in [('last',diff[-1]),('mean',diff.mean(0))]:
                for s,y in zip((*FIRST,'both'),(*z,z.mean(0)),strict=True):
                    row=stats['stats'][f'{m}_{stage}_{s}']
                    for j,outcome in enumerate(FIELDS):
                        rec=row[outcome]
                        np.testing.assert_allclose(rec[field],y[j],atol=1.e-8,rtol=0)
                        assert abs(rec['net']-y[j].sum())<1.e-8
                    estimate(row['ci'],row['clean']['net'])


def stream(root,seal,s):
    n=36 if s==SMOKE else 5000
    d=here(root,f'exploreStream{s}.json')
    src=here(root,f'replicaStream{s}.json')
    assert d['condition']==seal and d['exploratory'] and d['choice']==src['choice']==CHOICE
    assert d['first']==s and d['updates']==n
    new=d['history_to_uniform']
    old=d['selected_to_uniform']
    assert old=={k:v for k,v in src.items() if k!='choice'}
    for k in ('parent','bank','reference','steps','first','updates','control'):
        assert old[k]==new[k]
    assert new['method']==CANDIDATE and new['steps']==n*262144 and new['parent']==OFFICIAL
    for k in ('sources','models','totals'):
        assert new[k][CONTROL]==old[k][CONTROL]
    path=f'SearchHistplainS{s}U{n}.json'
    item=here(root,path)
    assert new['sources'][CANDIDATE]==digest(root/path)
    assert item['total']==new['totals'][CANDIDATE] and item['model']['sha']==new['models'][CANDIDATE]
    assert not item['solver_faults'] and item['start']==OFFICIAL and item['arm']=='control'
    for j,v in enumerate(d['history_to_selected']):
        assert v['seed']==s+j and v['common']>=v['common_slot']>=4096
        assert v['initial']==item['ranks'][j]['initial']
    assert len(d['history_to_selected'])==2
    return {**old['totals'],CANDIDATE:item['total']},new['models'][CANDIDATE]


def check(root):
    a=here(root,'replicaRound1.json')
    b=here(root,'replicaStability1.json')
    c=here(root,'exploreCondition63.json')
    d=here(root,'exploreSuite63.json')
    seal=digest(root/'exploreCondition63.json')
    assert d['choice']==c['choice']==CHOICE and d['condition']==seal
    assert c['screen']==rationale(root) and c['failed_rule'] and c['candidate']==CANDIDATE
    assert c['endpoint']==d['endpoint']==digest(root/'replicaRound1.json')
    assert d['stability']==digest(root/'replicaStability1.json') and d['manifest']==a['manifest']
    assert not endpoint(a,SELECTED,CHOICE,1)
    stable(a,b,d['endpoint'])
    assert d['analysis']['reps']==5000
    stream(root,seal,SMOKE)
    histories=[stream(root,seal,s) for s in FIRST]
    task=np.empty((3,2,3,3,5),np.int64)
    bank=np.empty_like(task)
    for j,(age,extra,old) in enumerate(zip(AGES,d['stages'],[*b['stages'],a],strict=True)):
        assert verify(extra)==verify(a)
        assert extra['order']==[key(CANDIDATE,s,age) for s in FIRST]
        assert extra['at']==old['at']==age and extra['condition']==seal and extra['exploratory']
        assert extra['parent']==OFFICIAL and tuple(extra['seeds'])==FIRST
        for h,s in enumerate(FIRST):
            name=key(CANDIDATE,s,age)
            q=extra['training'][name]
            assert q['initial']==old['training'][key(SELECTED,s,age)]['initial']
            assert q['condition']==seal and q['sha']==extra['totals'][name]['sha']
            assert (q['seed'],q['age'],q['choice'],q['method'])==(s,age,CHOICE,CANDIDATE)
            assert q['parent']==OFFICIAL and q['exploratory'] and q['arm']=='control'
            assert q['pilot']==digest(root/f'SearchHistplainS{SMOKE}U36.json')
            assert (q['entropy_on'],q['entropy_off'])==(min(4000,age-54000),max(0,age-58000))
            if j==2:
                assert q['sha']==histories[h][1] and exposure(q)[3]==STEPS
            for i,m in enumerate(METHODS):
                view=extra if i==2 else old
                tag=key(m,s,age)
                for k,field in enumerate(('by_task','safety','timeout')):
                    task[j,h,i,k]=view['totals'][tag][field]
                    bank[j,h,i,k]=[sum(r['models'][tag][field]) for r in view['records']]
    rebuild(d['analysis'],task,bank)
    return d['analysis'],[v[0] for v in histories]


def number(v):
    return (f'{v:+,.1f}'.removesuffix('.0') if abs(v)>.049 else '0').replace('-','−')


def render(stats,training):
    f=stats['stats']
    def result(m):
        row=f[m+'_last_both']
        return f"{NAMES[m]} {estimate(row['ci'],row['clean']['net'])}"
    lines=['# 逐槽历史的条件补测','',
           f"第 59,000 轮，逐槽历史减去两种已有对照的平均成功率差为 {result(CONTROL)}、{result(SELECTED)}，单位为百分点，括号内为 95% 配对区间。",'',
           '这是[第一轮复核](FRESH_CN.md)未通过才启动的[补充实验](EXPLORATION_CN.md)。'
           '逐槽历史是看过筛选曲线后挑出的。对照中均匀组若碰巧偏强，和它比的增益可能偏低。更新风险组若碰巧偏弱，'
           '和它比的增益可能偏高。两个比较都不能消除这种选择影响，原复核结论不变。','',
           '## 相同起点和预算','',
           '从官方 54,000 轮继续训练，三种方法都不分裂，开熵训练 4,000 轮，再关熵 1,000 轮。每行是一个单策略在相同五库 102,400 局中的成功率。','',
           '| 双卡种子 | 方法 | 57,000 | 58,000 | 59,000 | 等步数训练失败局数 | 每万步失败数 |',
           '|---|---|---:|---:|---:|---:|---:|']
    for j,s in enumerate(FIRST):
        for i,m in enumerate(METHODS):
            v=training[j][m]
            assert v['steps']==STEPS and v['failed']==v['safety']+v['timeout']
            rates=' | '.join(f"{x[j][i]/1024:.3f}%" for x in stats['successful'])
            lines.append(f"| {s}/{s+1} | {NAMES[m]} | {rates} | {v['failed']:,} | {v['failed']*10000/STEPS:.3f} |")
    for t,caption in [('last','终点'),('mean','末三次评测的等权均值')]:
        lines+=['',f'## {caption}','','逐槽历史减去表中对照。失败列以减少为正。局数按每 102,400 局折算。','',
                '| 对照 | 双卡种子 | 净增成功 | 少安全失败 | 少纯超时 | 成功率差与 95% 区间（百分点） |',
                '|---|---|---:|---:|---:|---:|']
        whole=[]
        for m in METHODS[:2]:
            for s in (*FIRST,'both'):
                row=f[f'{m}_{t}_{s}']
                clean=row['clean']['net']
                tag='两组等权' if s=='both' else f'{s}/{s+1}'
                lines.append(f"| {NAMES[m]} | {tag} | {number(clean)} | {number(-row['safety']['net'])} | "
                             f"{number(-row['timeout']['net'])} | {estimate(row['ci'],clean)} |")
                whole.append(f"| {NAMES[m]} | {tag} | "+' | '.join(map(number,row['clean']['by_task']))+' |')
        lines+=['','各任务的净增成功数按每项 20,480 局折算。','','| 对照 | 双卡种子 | '+' | '.join(TASK_NAMES)+' |',
                '|---|---|---:|---:|---:|---:|---:|',*whole]
    lines+=['','每次比较共用相同评测道，在表和任务内按 37,530 个初态槽共同重抽 5,000 次。'
            '末三点均值包含同一训练过程中的两个开熵检查点和一个关熵检查点。'
            '区间只涵盖给定模型的评测波动，不包含重新训练和选择方法的影响。','',
            '[补测条件](exploreCondition63.json) · [分库和逐项记录](exploreSuite63.json) · [重算](explore_suite.py)']
    return '\n'.join(lines)


if __name__=='__main__':
    print(render(*check(Path(sys.argv[1]))))
