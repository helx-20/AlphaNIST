"""Audit refresh lineage and weighted validation records before rendering a progress note."""
import json
from math import isclose, isfinite
from pathlib import Path
import sys

ARMS={'growplain':'不分裂','growtree':'加分裂'}
TASKS=('大齿轮','16 mm 插销','12 mm 插销','8 mm 插杆','RJ45')


def near(x,y):
    assert isclose(x,y,rel_tol=1.e-10,abs_tol=1.e-10)


def read(folder,name):
    return json.loads((folder/name).read_bytes())


def validate(entry,prior,tick,pilot=False,offset=128000):
    f=entry['fit']
    assert f['previous']==prior and f['current']!=prior and f['at']==tick
    assert offset in (128000,320000) and f['seed']==454731+offset+tick
    assert tuple(f[k] for k in ('lr','batch'))==(.0001,2048)
    assert (f['at']-f['stop'],f['stop']-f['hold'],f['hold']-f['first_birth'])==(
        (350,32,96) if pilot else (350,1600,14400))
    assert 0<=entry['tv']<=1 and 0<entry['ess']<=1
    assert len(entry['q'])==5 and min(entry['q'])>0
    near(sum(entry['q']),1.)
    assert [x['rank'] for x in f['sources']]==[0,1]
    paths={}
    for group in ('train','held'):
        for s in f['sources']:
            z=s[group]
            assert sum(z['classes'])==z['paths'] and min(z['mass'])>=0
        paths[group]=sum(s[group]['paths'] for s in f['sources'])
    assert f['steps']==(paths['train']+f['batch']-1)//f['batch']
    held=[z['held'] for z in f['sources']]
    mass=sum(sum(z['mass']) for z in held)
    bad=sum(sum(z['mass'][1:]) for z in held)
    assert mass>bad>0
    baseline=f['before']['initial']['tasks']
    for which in ('before','after'):
        for frame in ('initial','uniform'):
            z=f[which][frame]
            r=z['tasks']
            assert [v['task'] for v in r]==list(range(5))
            for old,new in zip(baseline,r,strict=True):
                near(new['mass'],old['mass'])
                near(new['bad'],old['bad'])
                assert 0<=new['hit']<=min(new['bad'],new['mass'])+1.e-6
            near(sum(v['mass'] for v in r),mass*.01)
            near(sum(v['bad'] for v in r),bad)
            hit=sum(v['hit'] for v in r)
            near(z['coverage'],hit/bad)
            near(z['top_rate'],hit/(.01*mass))
            assert 0<=z['failure_brier']<=1 and isfinite(z['log_loss']) and z['log_loss']>=0
    return paths


def check_against_train(record,seq,offsets,count=3):
    assert record['refresh']==seq
    assert count in (2,3) and len(seq)==len(record['changes'])==count
    assert len(offsets)==2
    for i,(entry,event) in enumerate(zip(seq,record['changes'],strict=True)):
        f=entry['fit']
        assert event['at']==f['at'] and event['network']==f['current']
        assert event['sha']==entry['sha'] and event['offsets']==[v[i] for v in offsets]
        near(event['tv'],entry['tv'])


def base(folder,m):
    d=read(folder,'verifyflow'+m[4:]+'u5000r2.json')
    old=d['models'][-1]
    pilot=read(folder,'Search'+m.capitalize()+'S68U60.json')
    ref=pilot['reference']
    assert d['method']=='flow'+m[4:] and old['fit']['at']==128000
    assert old['sha']==ref['risk'] and old['q']==ref['q'] and old['fit']['current']==ref['model']
    assert old['fit']['reference']==ref['sha']
    near(old['ess'],ref['expected_reset_ess'])
    return pilot,old


def collect(folder,rounds,closed=False):
    assert 1<=rounds<=3 and (not closed or rounds==3)
    rows=[]
    for m in ARMS:
        pilot,old=base(folder,m)
        prior=old['fit']['current']
        prefix=[]
        offsets=[[],[]]
        seen={prior}
        for j in range(1,rounds+1):
            r=read(folder,f'verify{m}u7000r{j}.json')
            assert r['method']==m and r['ends']==[64000*k for k in range(1,j+1)]
            assert r['models'][:-1]==prefix and len(r['models'])==j
            assert [v[:-1] for v in r['offsets']]==offsets
            for v in r['offsets']:
                assert len(v)==j and all(b>a for a,b in zip([4096]+v,v))
            prefix,offsets=r['models'],r['offsets']
            entry=prefix[-1]
            f=entry['fit']
            paths=validate(entry,prior,64000*j)
            assert f['reference']==pilot['reference']['sha'] and f['current'] not in seen
            seen.add(f['current'])
            prior=f['current']
            rows.append((58000+j*2000,m,entry,paths))
        if closed:
            train=read(folder,'Search'+m.capitalize()+'S68U7000.json')
            assert train['parent']==pilot['parent'] and train['method']==m and train['age']==65000
            assert train['first']==pilot['first'] and train['initial']==pilot['initial']
            check_against_train(train,prefix,offsets)
    return sorted(rows)


def pair(f,frame,metric='coverage'):
    def fmt(v):
        return f'{v:.5f}' if metric=='failure_brier' else f'{100*v:.2f}%'
    return ' → '.join(fmt(f[t][frame][metric]) for t in ('before','after'))


def render(folder,rounds,closed=False):
    data=collect(folder,rounds,closed)
    print('# 延长开熵训练期间的风险模型更新\n')
    print('两条训练分别从第 58,000 轮的第二版分类器继续。每次只用最近的训练轨迹，'
          '按开局时间取 450 轮拟合，接下来的 50 轮留出，额外留足 350 步到终局。'
          '同一初态可以多次出现。两卡的每条终止路径贡献首帧和沿途均匀抽的一帧，'
          '两帧都用整条路径的结局，并用开局及分支权重校正。\n')
    print('## 留出路径上的失败覆盖率和预测误差\n')
    print('每个任务内部按总风险取前 1% 的权重，再合并计算它覆盖了多少失败权重。'
          'Brier 分数是总失败概率的加权均方误差，越低越好。每格左侧和右侧分别是同一批路径在更新前后的结果。'
          '训练时五个任务仍在全库一起抽取。这项检查不衡量策略成功率。\n')
    print('| 轮次 | 训练方法 | 拟合路径 | 留出路径 | 首帧覆盖 | 随机帧覆盖 | 首帧 Brier | 随机帧 Brier |')
    print('|---:|---|---:|---:|---:|---:|---:|---:|')
    for t,m,e,v in data:
        cols=[pair(e['fit'],frame,stat) for stat in ('coverage','failure_brier') for frame in ('initial','uniform')]
        print(f"| {t:,} | {ARMS[m]} | {v['train']:,} | {v['held']:,} | "+' | '.join(cols)+' |')
    print('\n## 更新后的全库开局概率\n')
    print('每个初态槽用两张卡的首帧风险均值打分，均匀分布和按风险成比例的分布各占一半。'
          '表中五项是按任务汇总后的开局概率。总变差为与上张表逐槽概率差的绝对值之和的一半。'
          '有效比例取 $1/\\sum_i p_i^2/q_i$，只反映开局权重的集中程度，未计入分支和局长。\n')
    print('| 轮次 | 方法 | '+' | '.join(TASKS)+' | 总变差 | 有效比例 |')
    print('|---:|---|'+'---:|'*7)
    old=[(58000,m,base(folder,m)[1],None) for m in ARMS]
    for t,m,e,_ in old+data:
        tv='起点' if t==58000 else f"{100*e['tv']:.2f}%"
        print(f'| {t:,} | {ARMS[m]} | '+' | '.join(f'{100*a:.2f}%' for a in e['q'])+f" | {tv} | {100*e['ess']:.2f}% |")
    print('\n两卡原始路径都在 CPU 重新拟合，复算模型、全库分数和换表记录。'
          +('终点审计同时核对了每次换表的重置序号。' if closed else '只统计已经核对的更新，终点审计另做。'))
    print('\n[续训设计](GROW_CN.md) · [之前两次更新](GLOBAL_REFRESH_CN.md) · [重训与评分核验](flow_proof.py) · [制表](grow_refresh_note.py)\n')
    print(' · '.join(f'[{t:,} 轮{ARMS[m]}](verify{m}u7000r{(t-58000)//2000}.json)' for t,m,_,_ in data))


if __name__=='__main__':
    assert len(sys.argv)==4 and sys.argv[3] in ('open','closed')
    render(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3]=='closed')
