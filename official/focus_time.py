"""Training duration of three archived controls and four live fork variants from original logs."""
import json
from pathlib import Path
import sys
import numpy as np
from renew_time import read_log
from focus_train_end import ARMS,verify,digest,job_stem

RUNS=('plain','warnbase','warnloss',*ARMS)
TITLE=('不分裂','A 风险','C 风险加成败差','E 动作','F 动作加成败差','G 动作加线性项','H 风险加线性项')
START='ca3791cc5c99c418b90de1cbdbc31dbf0edd687ebb518340951896cc274bbef0'
STEPS=2*4096*32*4000


def name(tag,s):
    assert s in (74,76) and tag in RUNS
    if tag in ARMS:
        return job_stem(tag,s,4000)
    return ('SearchGrowplain' if tag=='plain' else 'Renew'+tag.capitalize())+f'S{s}U4000'


def load(f):
    return json.loads(f.read_bytes())


def check(root,tag,s,item):
    f=root/(name(tag,s)+'.json')
    r=load(f)
    assert f.stem==item['stem']==r['stem'] and item['proof']==digest(f)
    assert r['log']==item['log'] and item['model']==r['model']
    assert r['parent']==item['parent']
    if tag in ARMS:
        verify(r,tag,s,4000)
    end=76000 if s==74 else 80000
    assert (r['age'],r['entropy_on'],r['entropy_off'],r['solver_faults'])==(end,4000,0,0)
    assert r['total']['steps']==STEPS and [a['seed'] for a in r['ranks']]==[s,s+1]
    p=START if s==74 else load(root/(name(tag,74)+'.json'))['model']['sha']
    assert r['parent']==p
    assert len(item['rows'])==4
    assert [z['end'] for z in item['rows']]==list(range(end-3000,end+1,1000))
    total=0
    for k in ('collect','learn'):
        assert np.isfinite(item[k]) and item[k]>0
        assert abs(sum(t[k] for t in item['rows'])-item[k])<.005
        total+=item[k]
    assert abs(total-item['seconds'])<1.2 and item['seconds']==item['rows'][-1]['cumulative']
    a,b=item['training']
    assert np.isfinite([a,b]).all() and total-4<a<=b


def read(root,s,names=RUNS):
    assert s in (74,76)
    o={}
    for tag in names:
        item=read_log(root,name(tag,s),end=76000 if s==74 else 80000)
        check(root,tag,s,item)
        o[tag]=item
    return dict(first=s,steps=STEPS,code=digest(Path(__file__)),
                parser=digest(Path(__file__).with_name('renew_time.py')),records=o)


def collect(root,s):
    p=root/f'redoHoursS{s}.json'
    x=load(p)
    # The audited S74 receipt predates H's second-stage retry.
    code='dad6fedb1247a6eb9d1837904f3b048ea5358249004924431077093cdb743ba8' if s==74 else digest(root/'focus_time.py')
    assert x['code']==code and x['parser']==digest(root/'renew_time.py')
    assert x['first']==s and x['steps']==STEPS and tuple(x['records'])==RUNS
    for tag,v in x['records'].items():
        check(root,tag,s,v)
    return x['records']


def costs(parts):
    assert len(parts) in (1,2) and tuple(parts[0])==RUNS
    out=[]
    for tag in RUNS:
        runs=[p[tag] for p in parts]
        if len(runs)==2:
            assert runs[0]['model']['sha']==runs[1]['parent']
        w=sum(q['training'][1] for q in runs)
        g=sum(sum(q['training']) for q in runs)
        assert w>0 and w<g<=2*w
        out.append([w/3600.,g/3600.,sum(q['collect'] for q in runs)/3600.,
                    sum(q['learn'] for q in runs)/3600.,len(runs)*STEPS/w])
    return np.asarray(out)


def render(root,seeds):
    m=costs([collect(root,s) for s in seeds])
    print('## 同等步数的训练用时')
    print(f"""
每组 {STEPS*len(seeds):,} 仿真步。每段双进程并行，实训用时按较慢进程报告的 Training time 计算，卡时按两个进程之和计算。采集与学习用时来自主进程逐轮记录，有计时舍入和统计范围差异，不要求两列之和等于实训用时。这里只比较训练日志，未计入准备、短测、等待及五库评测。已有对照和新组的运行时间、机器负载不同，耗时差不能完全归因于算法。

| 组别 | 实训小时 | 卡时 | 采集小时 | 学习小时 | 万步 / 秒 | 相对不分裂用时 |
|---|---:|---:|---:|---:|---:|---:|""")
    for label,row in zip(TITLE,m,strict=True):
        print('| '+label+' | '+' | '.join(f'{v:.3f}' for v in row[:4])+f' | {row[4]/10000:.2f} | {(row[0]/m[0,0]-1)*100:+.2f}% |')
    print()
    print(' · '.join(f'[进程种子 {s}、{s+1}](redoHoursS{s}.json)' for s in seeds)+' · [时间核对](focus_time.py)')


if __name__=='__main__':
    s=int(sys.argv[1])
    print(json.dumps(read(Path('.'),s),indent=2,allow_nan=False))
