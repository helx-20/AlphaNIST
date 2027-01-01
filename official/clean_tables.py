"""Build one five-bank report per predeclared contrast family. No retraining or ranking by task."""
import json
import sys
from pathlib import Path
import numpy as np
from clean_panel import digest, CERT, TASKS
from clean_more import TYPES, check
from clean_series import verify, LABELS, PAIRS, TIMES, CUTS, DRAWS, SEED, TRIALS, CRIT

SPEC={**TYPES,'series':(LABELS,PAIRS,TIMES,CUTS)}
FOLD={'series':'Series','whole':'Whole','follow':'Follow','f':'WarmF','w':'WarmW'}
NAMES=dict(base='常规',rows='四批重抽',quota='四行配额',risk='配额加关键度',single='整卡配额',double='双倍采集',
           fplain='常规',fprefix='前缀平衡',wplain='常规',wprefix='前缀平衡')
TITLE={'series':'四种选样方法在 8.5 万和 8.6 万轮的五库表现','whole':'把配额从四行扩大到整张卡，增加采集有帮助吗',
       'follow':'继续 500 轮后，四种选样方法的表现','f':'从 9.2 万轮接着训练，前缀平衡与常规抽样的比较',
       'w':'从 11.3 万轮接着训练，前缀平衡与常规抽样的比较'}
DESIGN={
    'series':'四组都从 84,000 轮出发。常规组每行用五次。四批重抽按策略梯度大小抽一遍，重复五遍，可能有行没用到。四行配额在每组四行里分配二十次，至少用每行一次。最后一组在此基础上用微调后的关键度调整开局。',
    'follow':'各组从自己的 86,000 轮模型继续 500 轮。常规组保留原抽法，四批重抽可能漏行，四行配额保证每行至少入选一次，最后一组还按关键度抽开局。这里只检验续段终点，没有把它并入之前两个点的均值。',
    'whole':'四组都从 84,000 轮出发。常规组每行用五次。四行配额组在每四行里分配二十次，整卡配额组在整张卡内分配，均保证每行至少用一次。双倍采集组用四卡，每轮采 524,288 行，前三组用两卡各采 131,072 行。四组每轮都更新二十次，每次合计 65,536 行。双倍采集与整卡配额的差同时含有并行度和采集量变化。',
    'f':'从旧版 92,000 轮高分模型接续。原训练从失败前动态重开，接续时恢复原训练噪声。减半只用于测试。',
    'w':'从旧版 113,000 轮高分模型接续。原训练从失败前动态重开并按优势选片段。接续训练保持原训练噪声，六成噪声只用于测试。'}
DIFF='两组接续时都从筛过的初态开局，常规组按原方法打乱。前缀平衡组在整卡内按梯度大小分配使用次数，先后顺序也受约束。每行在前若干批实际出现的次数与按比例算出的次数相差不到一次。'
NOISE={1:'原噪声',.6:'六成噪声',.5:'五成噪声'}


def slug(kind,scale):
    return 'clean'+FOLD[kind]+{1:'Native',.6:'Six',.5:'Half'}[scale]+'132'


def identity(kind,name,at):
    return name+str(at//1000 if kind=='series' else at)


def check_point(x,change,n):
    pp=change*100/TRIALS
    assert abs(x['pp']-pp)<1e-9
    assert np.isfinite([x['pp'],x['se'],n]).all() and x['se']>=0
    if x['joint'] is None:
        assert x['se']<=1e-12 and x['direction']=='unresolved'
    else:
        lo,hi=x['joint']
        assert x['se']>1e-12 and abs(lo-pp+n*x['se'])<1e-9 and abs(hi-pp-n*x['se'])<1e-9
        assert x['direction']==('positive' if lo>0 else 'negative' if hi<0 else 'unresolved')


def check_cell(c):
    m=np.asarray(c['matrix'])
    assert m.shape==(4,4) and m.dtype.kind in 'iu' and (m>=0).all()
    assert int(m[1:,0].sum())==c['saved'] and int(m[0,1:].sum())==c['lost']
    assert int(m[1:,1:].sum())==c['both'] and (m.sum(0)-m.sum(1)).tolist()==c['change']
    return m


def audit(kind,x):
    labels,edges,ages,cuts=SPEC[kind]
    assert x.get('part','series')==kind and x['matched_initial'] is True
    assert x['distinct']==sum(x['stratum_slots'])==37529 and len(x['stratum_slots'])==25
    assert x['repetitions']==DRAWS==5000 and x['seed']==SEED and x['screen']==CERT
    assert x['levels']==['success','force','other_safety','timeout']
    assert len(x['items'])==len(edges)*len(cuts) and len(x['pairs'])==len(edges)*len(ages)
    assert x['estimable']==sum(v['joint'] is not None for v in x['items'].values())
    assert len(x['files'])==len(labels)*len(ages)
    for row in x['files'].values():
        a=row['counts']
        assert len(a)==4 and all(type(k)==int and k>=0 for k in a) and sum(a)==TRIALS
        assert row['threshold']==(a[0]>=TRIALS-CRIT) and abs(row['fraction']-a[0]/TRIALS)<1e-12
        assert len(row['source'])==5 and not any(s['mismatch'] for s in row['source'])
    for i,j in edges:
        key=labels[i]+'_'+labels[j]+'_'
        delta=[]
        for at,cut in zip(ages,cuts):
            c=x['pairs'][key+cut]
            m=check_cell(c)
            from_tasks=np.stack([check_cell(c['tasks'][t]) for t in TASKS])
            assert (from_tasks.sum((1,2))==TRIALS//5).all() and np.array_equal(from_tasks.sum(0),m)
            assert m.sum(1).tolist()==x['files'][identity(kind,labels[j],at)]['counts']
            assert m.sum(0).tolist()==x['files'][identity(kind,labels[i],at)]['counts']
            delta.append(c['saved']-c['lost'])
        if len(ages)==2:
            a,b=delta
            delta.extend([(a+b)/2,b-a])
        for cut,v in zip(cuts,delta,strict=True):
            check_point(x['items'][key+cut],v,x['critical'])


def load(root,kind,scale):
    base=slug(kind,scale)
    f=root/(base+'Plan.json')
    p=json.loads(f.read_bytes())
    x=json.loads((root/(base+'.json')).read_bytes())
    assert x['plan']==digest(f) and p['scale']==x['scale']==scale and p['models'].keys()==x['files'].keys()
    names,_,ages,_=SPEC[kind]
    for k,name in enumerate(names):
        for at in ages:
            code=identity(kind,name,at)
            pr=p['models'][code]
            s=verify(pr['receipt'],k,at) if kind=='series' else check(kind,name,at,pr)
            assert s==x['files'][code]['checkpoint']
            assert pr['files']==[v['hash'] for v in x['files'][code]['source']]
    audit(kind,x)
    return x


def table(head,lines):
    print('| '+' | '.join(head)+' |')
    print('| '+' | '.join(['---']+['---:']*(len(head)-1))+' |')
    for line in lines:
        assert len(line)==len(head)
        print('| '+' | '.join(map(str,line))+' |')
    print()


def show(kind,records):
    names,edges,ages,cuts=SPEC[kind]
    print('# '+TITLE[kind]+'\n')
    first=records[1]
    print('## 离 99.9% 还有多远\n')
    lines=[]
    for scale,d in records.items():
        assert {k:r['checkpoint'] for k,r in d['files'].items()}=={k:r['checkpoint'] for k,r in first['files'].items()}
        vals=[(d['files'][identity(kind,name,a)]['counts'][0],name,a) for a in ages for name in names]
        top=max(v[0] for v in vals)
        for count,name,a in vals:
            if count==top:
                lines.append([NOISE[scale],NAMES[name],f'{a:,}',f'{count/TRIALS:.4%}',f'{TRIALS-count:,}',max(0,TRIALS-count-CRIT)])
    table(['评测条件','本表最高组','轮次','成功率','失败','至少还要减少'],lines)
    print('每个点测 102,400 局，失败不超过 102 局才算达到 99.9%。最高点按每档噪声单独列，出现并列时全部保留。单点最高不能说明换抽法能稳定提升。\n')
    print(DESIGN[kind]+(DIFF if kind in ('f','w') else '')+'\n')
    if kind in ('series','whole','follow'):
        larger='常规和两种整卡配额' if kind=='whole' else '常规和配额加关键度'
        print(f'{larger}组为求解器预留 512 行约束空间，其余组预留 384 行。跨容量比较不能单独归因于选样。只列通过溢出检查的模型。\n')
    else:
        print('两组都使用 512 行约束空间。无偏性只针对接续训练中的固定参数与原池，不能倒推旧模型的全部学习历史。\n')
    print('每个小批按入选概率补权，标准化使用选样前的整池统计。这里检验成功率。首个小批的抽样方差降低，不能推出二十次实际更新的效果。五库测试仍在每次动作结束时判断超力，时限 375 步。\n')
    for scale,d in records.items():
        print('## '+NOISE[scale]+'的完整结果\n')
        rows=[]
        for at in ages:
            for name in names:
                v=d['files'][identity(kind,name,at)]
                ok,force,other,timed=v['counts']
                rows.append([f'{at:,}',NAMES[name],f'{ok:,}',f'{v["fraction"]:.4%}',force,other,timed])
        table(['轮次','抽样','成功','成功率','超力','其他安全失败','纯超时'],rows)
        print('### 配对成功率差\n')
        print('按表中顺序用前组减后组。正数表示前组成功更多。差值和 95% 同时区间均以百分点表示。'+('变化量等于后一点组间差减前一点组间差。' if len(ages)==2 else '')+'\n')
        rows=[]
        for i,j in edges:
            q=names[i]+'_'+names[j]+'_'
            label=NAMES[names[i]]+' − '+NAMES[names[j]]
            for at,cut in zip([f'{v:,}' for v in ages]+['两点平均','差值变化'],cuts):
                z=d['items'][q+cut]
                bounds=z['joint']
                a='不可估' if bounds is None else f'[{bounds[0]:+.4f}, {bounds[1]:+.4f}]'
                rows.append([label,at,f'{z["pp"]:+.4f}',a])
        table(['比较','轮次或统计量','差值','同时区间'],rows)
        print('### 同一批初态里哪些结果改变了\n')
        print('挽回表示后组失败而前组成功，丢失表示后组成功而前组失败。后面三列是前组失败数减后组失败数，负数表示这种失败变少。\n')
        rows=[]
        for i,j in edges:
            q=names[i]+'_'+names[j]+'_'
            for at,cut in zip(ages,cuts):
                z=d['pairs'][q+cut]
                rows.append([NAMES[names[i]]+' − '+NAMES[names[j]],f'{at:,}',z['saved'],z['lost'],*[f'{v:+d}' for v in z['change'][1:]]])
        table(['比较','轮次','挽回','丢失','超力差','其他安全差','纯超时差'],rows)
        label=slug(kind,scale)
        print(f"在五库和五任务的 25 层内，按 37,529 个初态配对重抽 5,000 次。"
              f"本表 {len(d['items'])} 项中 {d['estimable']} 项可估，临界倍数为 {d['critical']:.5f}。"
              f"同一初态的多次测试一起抽，区间没有覆盖重新训练的随机性，也没有合并其他档位和探索试验。"
              f"[模型及记录摘要]({label}Plan.json) · [逐任务对照]({label}.json)\n")
    code='clean_series' if kind=='series' else 'clean_more'
    print(f'[统计脚本]({code}.py) · [表格复核](clean_tables.py)')


if __name__=='__main__':
    root,kind=sys.argv[1:]
    show(kind,{s:load(Path(root),kind,s) for s in (1,.5 if kind=='f' else .6)})
