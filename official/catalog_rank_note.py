"""Summarize uncertainty in the fixed seven-way ranking. The two comparison families are separate."""
from pathlib import Path
import json
import sys
from hashlib import sha256

import numpy as np

from fixed_five import verify,SEEDS,STAMP
from global_diversity import NAMES
from replica_choice import check,ORDER,CONTROL


def read(folder):
    d=json.loads((folder/'catalogRank63.json').read_bytes())
    def obtain(name,expected):
        data=(folder/name).read_bytes()
        assert sha256(data).hexdigest()==expected
        return json.loads(data)
    lock=obtain('replicaChoice63.json',d['choice'])
    full=obtain('catalog59.json',d['report'])
    verify(full)
    winner=check(lock)
    assert d['selected']==d['order'][0]==winner and d['baseline']==CONTROL
    assert d['manifest']==STAMP and d['slots']==37530 and d['trials']==102400
    assert d['at']==lock['endpoint']==59000 and d['reps']==5000
    assert list(d['methods'])==list(ORDER) and d['omitted_tables']==list(SEEDS)
    assert d['order']==sorted(ORDER,key=lambda k:-lock['scores'][k])
    assert d['lead']==d['pairs'][d['order'][0]+'_minus_'+d['order'][1]]
    assert len(d['pairs'])==21
    for i,m in enumerate(d['order']):
        line=d['methods'][m]
        assert line['rank']==i+1 and sum(line['frequency'])==d['reps'] and line['first']==line['frequency'][0]
        row=full['pairs'][m+'_minus_'+CONTROL]['outcomes']['clean']
        assert line['net']==row['net']==lock['scores'][m]-lock['scores'][CONTROL]
        np.testing.assert_allclose(line['individual'],row['macro']['interval'],rtol=0,atol=1.e-10)
        np.testing.assert_allclose(line['simultaneous'],line['net']/1024+d['baseline_radius']*np.array([-1,1]))
        for b in d['order'][i+1:]:
            p=d['pairs'][m+'_minus_'+b]
            assert p['net']==line['net']-d['methods'][b]['net'] and p['net']>=0
            np.testing.assert_allclose(p['simultaneous'],p['net']/1024+d['pair_radius']*np.array([-1,1]))
    assert np.all(np.sum([v['frequency'] for v in d['methods'].values()],axis=0)==d['reps'])
    for i in range(5):
        order=sorted(ORDER,key=lambda k:-d['methods'][k]['omitted'][i])
        assert [d['methods'][m]['omitted_rank'][i] for m in order]==list(range(1,8))
    return d,lock


def interval(x):
    return f'[{x[0]:+.3f}, {x[1]:+.3f}]'.replace('-','−')


def render(folder):
    d,choice=read(folder)
    best=d['selected']
    a=d['methods'][best]
    p=d['lead']
    wins=a['omitted_rank'].count(1)
    runner=p['right']
    print('# 七种全库抽样方法的排名有多稳？\n')
    print(f'按第 59,000 轮单模型成功率锁定**{NAMES[best]}**，'
          f'与同预算均匀 PPO 的成功局数相差 {a["net"]:+,} 局，'
          f'五任务成功率相差 {a["pp"]:+.3f} 个百分点。'
          f'同时考虑七种方法相对均匀 PPO 的差值，入选方法的 95% 区间为 {interval(a["simultaneous"])} 个百分点。\n')
    print(f'第一名和第二名（{NAMES[runner]}）相差 {p["net"]:,} 局。'
          f'同时考虑七种方法之间全部 21 对差值，两者的差为 {p["pp"]:+.3f} 个百分点，'
          f'95% 区间为 {interval(p["simultaneous"])}。'
          +('区间包含零，现有评测无法分清这两种方法的优劣。' if p['simultaneous'][0]<=0
            else '在这批训练好的模型上，两者的同时区间下限大于零。')+'\n')
    print(f'固定全部模型，改变评测初态的重复次数，入选方法在 5,000 次重抽中有 '
          f'{a["first"]:,} 次排名第一（{a["first"]/5000:.1%}）。每次去掉一张表后，'
          f'它在五种组合中有 {wins} 次仍排第一。两项都只检查排名稳定性，不改变选择。\n')
    print('![五项任务净增局数与七个对均匀 PPO 的同时区间](catalogChart63.png)\n')
    print('## 相对均匀 PPO 的成功率差\n')
    print(f'均匀 PPO 成功 {choice["scores"][CONTROL]:,} / 102,400 局。下表的差值和区间用百分点表示。'
          '逐项区间一次只看一个比较，同时区间覆盖七个对均匀 PPO 的比较。\n')
    print('| 名次 | 抽样方法 | 成功率 | 净增局数 | 差值 | 逐项 95% 区间 | 七项同时 95% 区间 | 重抽第一 |')
    print('|---:|---|---:|---:|---:|---:|---:|---:|')
    for m in d['order']:
        v=d['methods'][m]
        print(f'| {v["rank"]} | {NAMES[m]} | {choice["scores"][m]/102400:.3%} | {v["net"]:+,} | {v["pp"]:+.3f} | '
              f'{interval(v["individual"])} | {interval(v["simultaneous"])} | {v["first"]:,} |')
    print('\n## 每次去掉一张表的名次\n')
    print('| 方法 | '+' | '.join('去掉 '+str(s) for s in SEEDS)+' |')
    print('|---|---:|---:|---:|---:|---:|')
    for m in d['order']:
        v=d['methods'][m]
        print(f'| {NAMES[m]} | '+' | '.join(map(str,v['omitted_rank']))+' |')
    print('\n## 计算口径\n')
    print('固定同一组训练种子 66/67 的八个单模型。先按测试表和任务分层，再对 37,530 个不同初态槽配对重抽。'
          '重复出现的槽连同全部模型上的结局一起抽入，等权汇总五张表和五项任务。每次在七个候选之间排名，同分用预先登记的顺序。'
          '逐项区间使用 2.5% 和 97.5% 分位数。\n')
    print('每次重抽计算七个相对均匀 PPO 的差值，各减去原始差值。'
          f'最大绝对偏差的 95% 分位数为 {d["baseline_radius"]:.4f} 个百分点，用作七项同时区间的半宽。'
          f'七个偏差的极差恰好是 21 对方法之间的最大绝对偏差，其 95% 分位数为 {d["pair_radius"]:.4f} 个百分点。'
          '两组区间分别计算，不保证把两组共 28 项合在一起时仍有 95% 覆盖。\n')
    print('同一套五库已多次用于开发。区间只描述固定模型在这些评测条件下的抽样波动。'
          '重抽第一的频率无法换算为重新训练仍然第一的概率，换种子要看独立复核。\n')
    print('[七项与 21 对明细](catalogRank63.json) · [配对计算](catalog_rank.py) · '
          '[原始汇总](catalog59.json) · [锁定方法](replicaChoice63.json) · [复核规则](REPLICATION_CN.md)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
