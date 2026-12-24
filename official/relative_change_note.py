"""Describe the paired change across neighboring checkpoints. The pass criterion remains unchanged."""
import json
from pathlib import Path
import sys
import numpy as np

from fixed_five import STAMP
from global_diversity import NAMES,TITLES
from relative_change import ORDER,CONTROL,AGES,check,digest


def load(folder,r):
    x=json.loads((folder/f'relative63r{r}.json').read_bytes())
    f=folder/'replicaChoice63.json'
    winner=check(json.loads(f.read_bytes()))
    path=folder/(f'replicaStability{r}.json' if r else 'catalogAverage63.json')
    ref=json.loads(path.read_bytes())
    assert digest(f)==x['choice'] and digest(path)==x['report']
    assert x['selected']==winner and x['round']==r and x['reps']==5000 and x['manifest']==STAMP
    assert tuple(x['ages'])==AGES
    names=(winner,) if r else ORDER
    assert tuple(x['rows'])==names and x['comparisons']==2*len(names)
    for k,y in x['rows'].items():
        if r:
            assert y['net']==ref['net'] and x['seeds']==ref['seeds']
        else:
            v=ref['pairs'][k+'_minus_'+CONTROL]
            assert y['average']==v['clean']['net'] and x['seeds']==[66]
        assert np.mean(y['net'],axis=1).tolist()==y['average']
        for i,c in enumerate(y['changes']):
            assert [c['start'],c['end']]==list(AGES[i:i+2])
            net=np.diff(np.array(y['net']),axis=0)[i]
            assert np.array_equal(net,c['net']) and np.mean(net)==c['average']
            assert np.array_equal(np.add(c['fewer_safety'],c['fewer_timeouts']),net)
            assert sum(c['tables'])==sum(c['tasks'])==c['average']
            assert c['average']/1024==c['pp']
            np.testing.assert_allclose(c['simultaneous'],c['pp']+x['radius']*np.array([-1,1]))
    return x


def show_count(x):
    return f'{x:+,.1f}'.removesuffix('.0').replace('-','−')


def span(v):
    return f'[{v[0]:+.3f}, {v[1]:+.3f}]'.replace('-','−')


def show(x):
    r=x['round']
    a=x['selected']
    title=f'换种子复核第 {r} 轮' if r else '初次筛选'
    m=x['rows'][a]
    print(f'## {title}\n')
    if r:
        print('每对各自与均匀 PPO 比较，先按局相减，再对两对训练取平均。区间不含筛选训练。\n')
        for i,s in enumerate(x['seeds']):
            print(f'- {s}/{s+1} 三次净增为 '+'、'.join(show_count(v[i]) for v in m['net'])+' 局。')
        print()
    print('表中第 57、58、59 千轮三列列出相对同轮均匀 PPO 多成功的局数。后两列列出这一差距在相邻检查点之间的变化，'
          f'括号内是覆盖本表全部 {x["comparisons"]} 项变化的同时 95% 区间，单位均为百分点。\n')
    print('| 方法 | 57,000 | 58,000 | 59,000 | 57 → 58 千轮 | 58 → 59 千轮 |')
    print('|---|---:|---:|---:|---:|---:|')
    for k,v in x['rows'].items():
        print(f'| {NAMES[k]} | '+' | '.join(map(show_count,v['average']))+' | '
              +' | '.join(f'{c["pp"]:+.3f} {span(c["simultaneous"])}' for c in v['changes'])+' |')
    print(f'\n### {NAMES[a]}的相对变化\n')
    print('变化按净增成功局数分解。安全失败和纯超时两列分别给出比均匀组额外减少的局数，合计等于成功变化。最后五列是按任务分解的同一总量。\n')
    print('| 区间 | 成功变化 | 安全失败 | 纯超时 | '+' | '.join(TITLES)+' |')
    print('|---|'+'---:|'*8)
    for c in m['changes']:
        counts=[c['average'],np.mean(c['fewer_safety']),np.mean(c['fewer_timeouts']),*c['tasks']]
        print(f'| {c["start"]//1000} → {c["end"]//1000} 千轮 | '+' | '.join(map(show_count,counts))+' |')
    print(f'\n[明细与逐项区间](relative63r{r}.json)\n')


def render(folder,last):
    assert last in (0,1,2)
    series=[load(folder,r) for r in range(last+1)]
    x=series[0]
    y=x['rows'][x['selected']]
    c=y['changes'][1]
    print('# 收尾期间，重采样相对均匀 PPO 的差距怎样变化？\n')
    if last:
        t=series[-1]
        u=t['rows'][t['selected']]
        d=u['changes'][1]
        print(f'第 {last} 轮换种子复核中，更新风险相对均匀 PPO 的成功局数差从第 58,000 轮平均 '
              f'{show_count(u["average"][1])} 局变为第 59,000 轮平均 {show_count(u["average"][2])} 局。'
              f'这段相对变化为 {show_count(d["average"])} 局，其中安全失败减少贡献 '
              f'{show_count(np.mean(d["fewer_safety"]))} 局，纯超时减少贡献 '
              f'{show_count(np.mean(d["fewer_timeouts"]))} 局。'
              '差距的变化和[终点是否通过复核](FRESH_CN.md)是两个问题。\n')
    print(f'筛选训练中，{NAMES[x["selected"]]}的相对成绩从第 58,000 轮的 {show_count(y["average"][1])} 局'
          f'变为第 59,000 轮的 {show_count(y["average"][2])} 局，变化 {show_count(c["average"])} 局。'
          f'逐项 95% 区间为 {span(c["individual"])} 个百分点，同时区间为 {span(c["simultaneous"])} 个百分点。'
          '最后一轮的领先没有贯穿三个检查点。\n')
    print('把每个模型在同一局的成功记为 1，失败记为 0。各方法在每一轮减去同轮均匀 PPO 的结果，'
          '再用晚一千轮的差减去前一千轮的差。正数表示相对表现改善，也可能是原先落后较多、随后赶上。'
          '每项任务、每张表权重相同，五库共 102,400 局。\n')
    for d in reversed(series):
        show(d)
    print('各组都从官方 54,000 轮开始，在 58,000 轮后关闭熵奖励。'
          '更新版也在 58,000 轮后换了分类器和抽样表，策略参数和动作标准差继续变化。'
          '上面的时间差不能单独归因于关熵或更新分类器。\n')
    print('同一张表内按任务和初态槽配对重抽 5,000 次。每次用相同的槽比较所有方法和三个检查点，'
          '同时区间以同次重抽的最大绝对偏差的 95% 分位数作为半宽。'
          '每轮单独计算，只反映固定策略下的评测波动。此项为事后诊断，不更改预先指定的终点和复核标准。')
    print('\n[三点均值](MEAN_CATALOG_CN.md) · [训练中的变化](TIME_CATALOG_CN.md) · [计算](relative_change.py) · [测试](test_relative_change.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]),int(sys.argv[2]))
