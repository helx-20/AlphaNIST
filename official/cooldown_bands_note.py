"""Render changes over the final 1,000 updates without redefining high risk."""
import json
import math
from pathlib import Path
import sys

from cooldown_bands import select, METHODS, BANDS
from fixed_five import STAMP
from state_risk import digest


def count(x):
    t=f'{x:+,.2f}'.rstrip('0').rstrip('.')
    return t.replace('-','−')


def span(ci):
    return f'[{ci[0]:+.1f}, {ci[1]:+.1f}]'.replace('-','−')


def checked(folder,last):
    path=folder/f'tailBands{last}.json'
    data=json.loads(path.read_bytes())
    assert data['manifest']==STAMP and data['last']==last and data['reps']==5000
    assert data['family']==list(data['results'])==[m+str(t) for t in select(last) for m in METHODS]
    assert data['source']==json.loads((folder/'scoreBands63r0.json').read_bytes())['proof']
    for f,h in data['files'].items():
        assert f==Path(f).name and digest(folder/f)==h
    assert len(set(x for pair in data['results'].values() for row in pair['names'] for x in row))==len(select(last))*6
    for k,r in data['results'].items():
        assert k==r['method']+str(r['end'])
        methods=select(last)[r['end']]
        variant=methods[1+METHODS.index(r['method'])]
        expected=[[methods[0]+str(t),variant+str(t)] for t in (r['end']-1,r['end'])]
        assert expected==r['names']
        g=r['groups']
        for stage,(u,m) in zip(('before','after'),expected,strict=True):
            assert g['whole'][stage]['net']==data['totals'][m]-data['totals'][u]
        for band,n in zip((*BANDS,'whole'),(10240,92160,102400),strict=True):
            v=g[band]
            assert v['before']['n']==v['after']['n']==n
            for a in ('net','less_safety','less_timeout','per_10k'):
                assert math.isclose(v['after'][a]-v['before'][a],v['change'][a],abs_tol=1.e-8)
            for j in ('before','after','change'):
                row=v[j]
                assert abs(row['net']-row['less_safety']-row['less_timeout'])<1.e-8
                assert abs(row['net']*10000/n-row['per_10k'])<1.e-8
        diff=g['high']['change']['per_10k']-g['other']['change']['per_10k']
        assert abs(diff-r['gap_10k'])<1.e-8
        assert all(abs(diff+direction*data['radius']-v)<1.e-8
                   for direction,v in zip((-1,1),r['simultaneous'],strict=True))
    return path,data


LABELS={'plain':'不分裂','tree':'加分裂'}


def name(r):
    return f'{r["end"]-1}→{r["end"]} 千轮 | {LABELS[r["method"]]}'


def render(folder,last):
    path,d=checked(folder,last)
    print('# 关熵收尾时，重采样相对均匀 PPO 的变化集中在哪里？\n')
    print('比较每条训练最后 1,000 轮。先计算同轮重采样组比均匀组多成功多少局，然后用收尾后的差减收尾前的差。'
          '正数表示相对表现改善，原先落后的一组追近均匀组也会产生正数。\n')
    print('用训练开始前的同一个分类器，在五库 102,400 局的首帧上混排。风险最高的 10% 固定为 10,240 局，'
          '其余为 92,160 局。边界同分按比例计入。两段的分母相差九倍，下表均换算成每万局。'
          '最后一列是高分段改善减其余部分改善，按同一批初态槽共同重抽计算。\n')
    print('| 收尾 | 训练 | 高分段变化 | 其余变化 | 两段之差及逐项 95% 区间 | 两段之差的同时 95% 区间 |')
    print('|---|---|---:|---:|---:|---:|')
    for row in d['results'].values():
        a,b=[row['groups'][k]['change']['per_10k'] for k in BANDS]
        print(f'| {name(row)} | {a:+.1f} | {b:+.1f} | {row["gap_10k"]:+.1f} {span(row["individual"])} | {span(row["simultaneous"])} |')
    print(f'\n同时区间只覆盖上表 {len(d["family"])} 个“两段之差”。每次按表、任务和初态槽共同重抽后重算两段分母，再算每万局变化。'
          '以 5,000 次重抽中各项绝对偏差的最大值的 95% 分位数作为共同半宽。区间只反映固定策略的评测波动。\n')
    print('## 各段实际多成功的局数\n')
    print('每格写作“收尾前 → 收尾后（变化）”。安全失败和纯超时两列只拆解高分段的变化，正数代表相对均匀组额外少失败的局数。\n')
    print('| 收尾 | 训练 | 全部 | 风险最高 10% | 其余 90% | 高分段安全失败贡献 | 高分段超时贡献 |')
    print('|---|---|---:|---:|---:|---:|---:|')
    for row in d['results'].values():
        a=[]
        for k in ('whole',*BANDS):
            x,y,z=[count(row['groups'][k][stage]['net']) for stage in ('before','after','change')]
            a.append(f'{x} → {y}（{z}）')
        h=row['groups']['high']['change']
        print(f'| {name(row)} | '+' | '.join(a)+f' | {count(h["less_safety"])} | {count(h["less_timeout"])} |')
    print('\n每组均从关熵前的第一个检查点连续训练到第二个检查点，59,000 和 65,000 轮采用各自原先关熵的版本。'
          '各次延长共享先前训练历史，不能算作独立复现。重采样组同时更换了风险模型，策略也在更新，无法把变化只归因于关熵。'
          '高分段使用原始首帧风险，不随训练中的换表而变。')
    print('\n五库反复使用，所有测试都直接执行各自新策略。分组是辅助分析，不改变五任务等权终点、模型或部署方式。')
    print(f'\n[逐项数据]({path.name}) · [原分组](SCORE_BANDS_CN.md) · [计算](cooldown_bands.py) · [测试](test_cooldown_bands.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]),int(sys.argv[2]))
