"""Link the descriptive three-checkpoint mean to the fixed selection endpoint."""
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

from fixed_five import SEEDS,STAMP,TASKS
from global_diversity import NAMES,TITLES
from replica_choice import ORDER,CONTROL,check

FILES={'pool':'globalAverage63.json','catalog':'catalogAverage63.json'}
AGES=(57000,58000,59000)
ALL={**NAMES,'adaptive':'官方续训','adaptive54':'官方起点'}


def verify(folder,group):
    d=json.loads((folder/FILES[group]).read_bytes())
    assert d['group']==group and tuple(d['ages'])==AGES and d['endpoint']==AGES[-1]
    assert d['manifest']==STAMP and d['observations']==102400 and d['distinct']==37530
    assert d['tables']==list(SEEDS) and d['tasks']==list(TASKS)
    names=ORDER[:4] if group=='pool' else (*ORDER,CONTROL)
    assert set(d['totals'])==set(names)|{'adaptive','adaptive54'}
    ref='adaptive' if group=='pool' else CONTROL
    for a,h in zip(AGES,d['sources'],strict=True):
        t=a//1000
        file=f'global{t}both.json' if group=='pool' else f'catalog{t}.json'
        raw=(folder/file).read_bytes()
        assert sha256(raw).hexdigest()==h
        report=json.loads(raw)
        assert report['at']==a and report['manifest']==STAMP
        assert report['closed_endpoint']==(a==59000)
        j=AGES.index(a)
        for m,z in d['totals'].items():
            assert z['success'][j]==report['counts'][m]['clean']
            assert sum(z['succeeded_in'])==102400
            assert sum(i*v for i,v in enumerate(z['succeeded_in']))==sum(z['success'])
            assert math.isclose(z['mean_pct'],sum(z['success'])/3072.)
            assert math.isclose(z['final_pct'],z['success'][-1]/1024.)
        for k,row in d['pairs'].items():
            assert row['clean']['net'][j]==report['pairs'][k]['outcomes']['clean']['net']
            assert sum(row[v]['net'][j] for v in ('clean','safety','timeout'))==0
            if a==59000:
                for key,n in [('last',row['clean']['net'][2]),('mean',sum(row['clean']['net'])/3)]:
                    assert abs(row['clean'][key]['macro']['pp']-n/1024)<1.e-9
    assert d['totals']['adaptive']['success'][-1]==100834
    assert d['totals']['adaptive54']['success']==[100823]*3
    if group=='catalog':
        choice=json.loads((folder/'replicaChoice63.json').read_bytes())
        selected=check(choice)
        assert choice['source']==report['previous']
        assert all(x==d['totals'][k]['success'][2] for k,x in choice['scores'].items())
    else:
        selected=None
    return d,names,ref,selected


def pct(r):
    low,high=r['macro']['interval']
    return f'{r["macro"]["pp"]:+.3f} [{low:+.3f}, {high:+.3f}]'


def render(folder,group):
    d,names,ref,selected=verify(folder,group)
    ordered=sorted([m for m in names if m!=ref],key=lambda m:-d['totals'][m]['success'][2])
    count=lambda k:d['totals'][k]['success'][-1]
    leader=ordered[0]
    if group=='catalog':
        assert leader==selected
        print('# 全库抽样与同预算均匀 PPO 的比较\n')
        print(f'按事先约定的 59,000 轮终点，七种方法中选中了**{ALL[leader]}**。'
              f'该模型成功率 {count(leader)/102400:.3%}，同库均匀 PPO 为 {count(ref)/102400:.3%}，'
              f'相差 {count(leader)-count(ref):+,d} 局。'
              f'相对官方起点和同轮官方续训分别为 {count(leader)-100823:+,d}、{count(leader)-100834:+,d} 局。\n')
        print('七种方法和均匀 PPO 均从官方 54,000 轮出发，使用相同双卡材质和训练种子 66/67，'
              '相同训练库、步数、二值奖励和熵系数日程。均匀组在混合库中逐槽等概率抽样。'
              '旧的官方续训主要用于观察绝对水平，训练库、种子和最后一千轮熵设置均不同。\n')
    else:
        print('# 固定和更新风险分数的四条训练\n')
        print('这四条训练都使用全库风险抽样。这里先列官方起点和同轮官方续训，'
              '与同库、同训练日程均匀 PPO 的比较单独报告。此处不锁定七种方法中的入选者。\n')
    print('每个检查点实测同一批 102,400 局，五个任务各 20,480 局。'
          '终点固定为 59,000 轮，三点均值只检查趋势，不用于选模型。单策略和双策略路由分开计分。\n')
    print('| 训练 | 57,000 | 58,000 | 59,000 | 三点均值 | 终点成功局 |')
    print('|---|---:|---:|---:|---:|---:|')
    anchors=[CONTROL,'adaptive','adaptive54'] if group=='catalog' else ['adaptive','adaptive54']
    for k in [*ordered,*anchors]:
        r=d['totals'][k]
        name=ALL[k]
        rates=' | '.join(f'{n/102400:.3%}' for n in r['success'])
        if k=='adaptive54':
            rates='— | — | —'
        print(f'| {name} | {rates} | {r["mean_pct"]:.3f}% | {count(k):,} |')
    print('\n官方起点为同一份 54,000 轮模型，固定参照只测一次。\n')
    print(f'## 相对{ALL[ref]}的变化\n')
    print('局数均为该方法减对照。安全失败和纯超时减少时为负数。成功率差和括号内的 95% 区间以百分点计。\n')
    print('| 方法 | 终点安全失败 | 终点纯超时 | 终点成功 | 终点差值 | 三点平均差值 |')
    print('|---|---:|---:|---:|---:|---:|')
    flipped=[]
    for k in ordered:
        z=d['pairs'][f'{k}_minus_{ref}']
        a=z['clean']
        if a['net'][2]*sum(a['net'])<0:
            flipped.append(ALL[k])
        print(f'| {ALL[k]} | {z["safety"]["net"][2]:+,d} | {z["timeout"]["net"][2]:+,d} | '
              f'{a["net"][2]:+,d} | {pct(a["last"])} | {pct(a["mean"])} |')
    if flipped:
        print('\n'+'、'.join(flipped)+'的终点与三点平均方向相反，结果依赖于训练时点。')
    print('\n### 终点各任务多成功的局数\n')
    print('| 方法 | '+' | '.join(TITLES)+' |')
    print('|---|---:|---:|---:|---:|---:|')
    for k in ordered:
        by=d['pairs'][f'{k}_minus_{ref}']['clean']['by_task'][2]
        assert sum(by)==count(k)-count(ref)
        print('| '+ALL[k]+' | '+' | '.join(f'{a:+,d}' for a in by)+' |')
    print('\n### 在相同开局规则下改变分裂比例\n')
    print('| 方法 | 对照 | 57,000 局数差 | 58,000 局数差 | 59,000 局数差 | 终点差值 | 三点平均差值 |')
    print('|---|---|---:|---:|---:|---:|---:|')
    pairs=[('poolplain','pooltree'),('flowplain','flowtree')] if group=='pool' else [
        ('histplain','histtree'),('histplain','histlight'),('histtree','histlight')]
    for a,b in pairs:
        z=d['pairs'][f'{b}_minus_{a}']['clean']
        print(f'| {ALL[b]} | {ALL[a]} | '+' | '.join(f'{n:+,d}' for n in z['net'])+
              f' | {pct(z["last"])} | {pct(z["mean"])} |')
    print('\n区间按表和任务分层，对 37,530 个不同初态槽配对重抽 5,000 次。'
          '同一槽在各模型和三个训练时点使用同一重抽次数。每项区间单独计算，未对择优作校正。'
          '五张表重复用于开发，筛选种子上的优势可能高估。区间不能描述换一组训练种子后的波动。\n')
    links=[f'[配对数据]({FILES[group]})','[计算方法](global_average.py)','[选择规则](REPLICATION_CN.md)']
    if selected:
        links+=['[入选记录](replicaChoice63.json)','[前四条方法](MEAN_POOL_CN.md)']
    print(' · '.join(links))


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in FILES
    render(Path(sys.argv[1]),sys.argv[2])
