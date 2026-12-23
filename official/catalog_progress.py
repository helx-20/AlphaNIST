"""Track only the scheduled 54k-59k checkpoints. Read the locked ranking instead of optimizing."""
import json
from pathlib import Path
from hashlib import sha256
import sys
import numpy as np

from fixed_five import verify, STAMP
from global_diversity import NAMES
from global_progress import records, signed, effect
from replica_choice import ORDER, CONTROL, METHODS, check, freeze

AGES=tuple(range(55,60))


def validate(d,age):
    assert d['reference']==CONTROL and d['at']==age*1000
    assert d['closed_endpoint']==(age==59) and d['bootstrap']==5000 and len(d['pairs'])==21
    assert d['order']==[m+str(age) for m in METHODS]
    assert d['counts']['adaptive54']['clean']==100823
    for m in METHODS:
        key=m+str(age)
        a=d['totals'][key]
        b=d['counts'][m]
        assert b['clean']==a['success']==sum(a['by_task'])
        assert b['safety']==sum(a['safety']) and b['timeout']==sum(a['timeout'])
        assert b['clean']+b['safety']+b['timeout']==102400
        assert 0<=b['by100']<=b['by200']<=b['by350']<=b['clean']
        assert [sum(x) for x in zip(a['by_task'],a['safety'],a['timeout'],strict=True)]==[20480]*5
        if m!='adaptive':
            t=d['training'][key]
            assert t['entropy_off']==(1000 if age==59 else 0)
            assert t['entropy_on']==min(4000,(age-54)*1000)
    for contrast,row in d['pairs'].items():
        a,b=row['candidate'],row['reference']
        assert contrast==a+'_minus_'+b
        for field,v in row['outcomes'].items():
            assert v['net']==sum(v['by_task'])==sum(v['by_bank'])==v['won']-v['lost']
            assert v['net']==d['counts'][a][field]-d['counts'][b][field]
            effect(v)
        if b==CONTROL:
            x,y=[d['totals'][m+str(age)] for m in (a,b)]
            assert row['outcomes']['clean']['by_task']==(np.array(x['by_task'])-y['by_task']).tolist()


def timeline(folder):
    choice=json.loads((folder/'replicaChoice63.json').read_bytes())
    selected=check(choice)
    panel={}
    seen=set()
    base=None
    for age,origin,other in records(folder,59):
        d=json.loads((folder/f'catalog{age}.json').read_bytes())
        assert verify(d)==verify(other) and d['manifest']==STAMP and d['parent']==other['parent']
        assert d['previous']==sha256((folder/origin).read_bytes()).hexdigest()
        assert d['official']==sha256((folder/'officialFive.json').read_bytes()).hexdigest()
        validate(d,age)
        for m in other['counts']:
            assert d['counts'][m]==other['counts'][m]
        for key in other['order']:
            assert d['totals'][key]==other['totals'][key] and d['training'][key]==other['training'][key]
        for key in d['order']:
            h=d['training'][key]['sha']
            assert d['totals'][key]['sha']==h and h not in seen
            seen.add(h)
        if base is None:
            base=d['counts']['adaptive54']
        assert d['counts']['adaptive54']==base
        panel[age]=d
    assert tuple(panel)==AGES and len(seen)==45
    assert freeze(panel[59])==choice
    return panel,selected


def table(p):
    values={k:np.array([100823]+[d['counts'][k]['clean'] for d in p.values()]) for k in NAMES}
    delta=np.stack([values[k][1:]-values[CONTROL][1:] for k in ORDER])
    for i,m in enumerate(ORDER):
        for j,d in enumerate(p.values()):
            assert delta[i,j]==d['pairs'][m+'_minus_'+CONTROL]['outcomes']['clean']['net']
    return values,delta


def task_gains(d):
    age=d['at']//1000
    assert age in AGES and d['at']==age*1000
    verify(d)
    baseline=d['totals'][CONTROL+str(age)]
    result={}
    for m in ORDER:
        a=d['totals'][m+str(age)]
        rows=d['pairs'][m+'_minus_'+CONTROL]['outcomes']
        for key,col in [('clean','by_task'),('safety','safety'),('timeout','timeout')]:
            diff=[x-y for x,y in zip(a[col],baseline[col],strict=True)]
            assert rows[key]['by_task']==diff and sum(diff)==rows[key]['net']
        result[m]=rows['clean']['by_task']
    return baseline['by_task'],result


def task_tables(panel):
    print('\n## 各任务的变化\n')
    print('每项任务 20,480 局。先列同一轮均匀组的成功局数作为分母相同的参照，'
          '再列七种方法在终点各自多成功的局数。各行共用同一个对照，差值之间有关联。\n')
    data={t:task_gains(v) for t,v in panel.items()}
    print('| 均匀 PPO | 大齿轮 | 16 mm 插销 | 12 mm 插销 | 8 mm 插杆 | RJ45 |')
    print('|---|---:|---:|---:|---:|---:|')
    for t,(ref,_) in data.items():
        print(f'| {t},000 | '+' | '.join(f'{x:,}' for x in ref)+' |')
    print('\n| 59,000 轮净增 | 大齿轮 | 16 mm 插销 | 12 mm 插销 | 8 mm 插杆 | RJ45 | 合计 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for m,v in data[59][1].items():
        print(f'| {NAMES[m]} | '+' | '.join(signed(x) for x in (*v,sum(v)))+' |')
    print('\n在 57,000 轮观察到 16 mm 插销七项差值全部为负，下面单列这项任务的时间变化。'
          '这是看过中间成绩后追加的描述，不参与方法选择。\n')
    print('| 16 mm 插销净增 | 55,000 | 56,000 | 57,000 | 58,000 | 59,000 |')
    print('|---|---:|---:|---:|---:|---:|')
    for m in ORDER:
        print(f'| {NAMES[m]} | '+' | '.join(signed(v[m][1]) for _,v in data.values())+' |')


def render(folder):
    panel,selected=timeline(folder)
    scores,delta=table(panel)
    c=scores[CONTROL][-1]
    s=scores[selected][-1]
    n=int((delta[:,-1]>0).sum())
    print('# 重采样与同预算均匀 PPO 的五次比较\n')
    print(f'在第 59,000 轮，七种重采样中有 {n} 种的成功局数高于均匀 PPO。按[事先约定](REPLICATION_CN.md)选中'
          f'**{NAMES[selected]}**，成功率 {s/1024:.3f}%，均匀 PPO 为 {c/1024:.3f}%，相差 {signed(s-c)} 局。'
          '每种只训练了一次。能否复现要看新训练种子的配对结果。\n')
    print('![同一组训练种子的五次成绩和各方法相对均匀 PPO 的净增局数](catalogTrend63.png)\n')
    print('## 固定五库的五任务等权成功率\n')
    print('每种方法都从官方 54,000 轮的同一份策略和优化器出发，起点 98.460%。'
          '重采样和均匀 PPO 都在完成第 58,000 轮后关熵，官方续训全程开熵。'
          '仅在评测时将前七维动作限幅系数设为 0.9，八个动作维度均按训练出的标准差采样。\n')
    print('| 方法 | 55,000 | 56,000 | 57,000 | 58,000 | 59,000 | 末段变化，局 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for m,label in {CONTROL:NAMES[CONTROL],**NAMES,'adaptive':'官方续训'}.items():
        v=[d['counts'][m]['clean'] for d in panel.values()]
        print(f'| {label} | '+' | '.join(f'{x/1024:.3f}%' for x in v)+f' | {signed(v[-1]-v[-2])} |')
    print('\n## 同轮次相对均匀 PPO 的差异\n')
    print('下表给出百分点差及各次比较自身的按初态槽配对 95% 区间。'
          '七种方法在五个轮次上的 35 项比较没有联合校正。'
          '只按终点选方法，[终点筛选表](CATALOG_RANK_CN.md)另列七项对均匀组的同时区间及方法间的 21 项同时区间。\n')
    print('| 方法 | 55,000 | 56,000 | 57,000 | 58,000 | 59,000 |')
    print('|---|---:|---:|---:|---:|---:|')
    for k in ORDER:
        print(f'| {NAMES[k]} | '+' | '.join(effect(d['pairs'][k+'_minus_'+CONTROL]['outcomes']['clean']) for d in panel.values())+' |')
    task_tables(panel)
    print('\n## 最后 1,000 轮的成败变化\n')
    print('按第 59,000 轮减第 58,000 轮，失败栏负数代表减少。百步内完成只计成功局。'
          '每行的成功、安全失败和纯超时之和为零。更新风险的两组还在这一段开始前更新了分类器。\n')
    print('| 方法 | 成功 | 安全失败 | 纯超时 | 百步内完成 |')
    print('|---|---:|---:|---:|---:|')
    for m,label in {CONTROL:NAMES[CONTROL],**NAMES,'adaptive':'官方续训'}.items():
        a,b=[panel[t]['counts'][m] for t in (58,59)]
        print(f'| {label} | '+' | '.join(signed(b[k]-a[k]) for k in ('clean','safety','timeout','by100'))+' |')
    print('\n五张表在开发期间反复使用。给定策略的评测区间无法衡量训练种子间差异。路由成绩单列，未参与单策略选择。\n')
    print(' · '.join(f'[{t},000](catalog{t}.json)' for t in panel)+' · [核对和制表](catalog_progress.py) · [曲线](catalog_trend.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
