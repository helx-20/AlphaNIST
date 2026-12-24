"""Joint summary and leave-one-bank sensitivity for the five recorded checkpoints."""
import json
from pathlib import Path
import sys

import numpy as np

from catalog_progress import AGES, timeline
from fixed_five import STAMP, SEEDS
from global_diversity import NAMES
from replica_choice import CONTROL, ORDER
from state_risk import digest


def num(x, places=3):
    return f'{x:+.{places}f}'.replace('-', '−') if abs(x) >= .5 * (10 ** -places) else f'{0:.{places}f}'


def interval(v):
    return '[' + ', '.join(map(num, v)) + ']'


def verify(folder, d, panel, winner):
    assert d['selected'] == winner == 'flowplain' and d['control'] == CONTROL
    assert d['ages'] == list(AGES) and d['reps'] == 5000 and d['manifest'] == STAMP
    assert d['sources'] == [digest(folder / f'catalog{k}.json') for k in AGES]
    assert d['locked'] == digest(folder / 'replicaChoice63.json') and d['prior'] == digest(folder / 'catalogAverage63.json')
    assert set(d['rows']) == set(ORDER) and len(d['pairs']) == 21
    def bind(record, net, family, size):
        z = d['bands'][family]
        assert z['size'] == size and abs(record['net'] - net) < 1.e-9
        assert abs(record['pp'] - net / 1024) < 1.e-9 and z['radius'] > 0
        np.testing.assert_allclose(record['joint'], net / 1024 + np.array([-1, 1]) * z['radius'], atol=1.e-9, rtol=0)
    removed = {}
    for i, m in enumerate(ORDER):
        r = d['rows'][m]
        src = [p['pairs'][m + '_minus_' + CONTROL]['outcomes'] for p in panel.values()]
        v = np.array([z['clean']['by_bank'] for z in src])
        delta = v.sum(1)
        assert v.shape == (5, 5)
        np.testing.assert_allclose(v.mean(0), r['banks'], atol=1.e-9, rtol=0)
        for z, net in zip(r['levels'], delta, strict=True):
            bind(z, net, 'levels', 35)
        for field in ('timeout', 'safety'):
            assert r['average'][field] == np.mean([z[field]['net'] for z in src])
        removed[m] = delta[:, None] - v
        assert np.array_equal(removed[m].sum(1), 4 * delta)
        bind(r['average'], delta.mean(), 'averages', 7)
        for other in ORDER[i+1:]:
            diff = delta.mean() - d['rows'][other]['average']['net']
            bind(d['pairs'][m + '_minus_' + other], diff, 'between', 21)
    return removed


def render(folder):
    d = json.loads((folder / 'catalogBand63.json').read_bytes())
    panel, winner = timeline(folder)
    drop = verify(folder, d, panel, winner)
    rows = d['rows']
    hist = rows['histplain']
    avg = hist['average']
    final = hist['levels'][-1]
    cross = d['pairs']['flowplain_minus_histplain']
    npos = sum(a['joint'][0] > 0 for r in rows.values() for a in r['levels'])
    assert npos == 0 and all(a['net'] > 0 for a in hist['levels']) and avg['joint'][0] > 0
    print('# 从开熵到收尾，哪种方法相对均匀 PPO 的表现较好？')
    print(f"\n逐槽历史、不分裂在五次评测中都高于均匀 PPO。平均每个检查点多成功 **{avg['net']:.1f} 局**，"
          f"差值 {num(avg['pp'])} 个百分点，七种均值的同时 95% 区间为 {interval(avg['joint'])}。"
          f"最后一次只多成功 **{int(final['net'])} 局**。将 35 项单点差值放在一起看，没有一个正差的同时区间完全高于零。")
    print('\n五次评测来自同一条训练，前四次开熵，最后一次关熵。这项比较是在看到曲线后追加的，不能当作五次独立复现。'
          '[第 59,000 轮的筛选结果](CATALOG_RANK_CN.md)和[换种子复核](REPLICATION_CN.md)仍按原定方案。')
    print('\n## 每种方法减去同轮均匀 PPO，再对五个检查点等权平均')
    print('\n成功、安全失败、纯超时均按相差的局数计算，三项之和为零。最后三列单位是百分点。')
    print('\n| 方法 | 成功 | 安全失败 | 纯超时 | 成功差 | 逐项 95% 区间 | 七项同时 95% 区间 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for m in ORDER:
        a = rows[m]['average']
        line = ' | '.join(num(a[k], 1) for k in ('net','safety','timeout'))
        print(f"| {NAMES[m]} | {line} | {num(a['pp'])} | {interval(a['individual'])} | {interval(a['joint'])} |")
    print(f"\n在七种重采样的 21 对五点均值比较中，逐槽历史不分裂减去更新风险不分裂为 {num(-cross['net'], 1)} 局，"
          f"即 {num(-cross['pp'])} 个百分点，同时区间 {interval([-v for v in cross['joint'][::-1]])}。"
          '均值与终点的比较对象相同，但回答的问题不同。')
    print('\n## 同轮次的成功差与 35 项同时 95% 区间')
    print('\n每个检查点五张表共 102,400 局，各任务等权。以下单位为百分点。')
    print('\n| 方法 | ' + ' | '.join(f'{k},000' for k in AGES) + ' |')
    print('|---|' + '---:|' * len(AGES))
    for m in ORDER:
        cells = ' | '.join(num(v['pp']) + ' ' + interval(v['joint']) for v in rows[m]['levels'])
        print(f'| {NAMES[m]} | {cells} |')
    print('\n## 逐槽历史不分裂对单张评测表的敏感性')
    print('\n从原有逐局记录中每次扣掉一整张表，剩下 81,920 局。下表是相对均匀组多成功的局数。')
    print('\n| 扣除的表 | ' + ' | '.join(f'{k},000' for k in AGES) + ' | 五次平均 |')
    print('|---|' + '---:|' * 6)
    a = drop['histplain']
    for seed, v in zip(SEEDS, a.T, strict=True):
        print(f'| {seed} | ' + ' | '.join(num(i, 0) for i in v) + f' | {num(v.mean(), 1)} |')
    print(f'\n25 个差值中有 {int((a > 0).sum())} 个为正。各行共享大部分测试局，不能按五次独立结果解释。')
    print('\n## 统计范围')
    print('\n沿用 37,530 个初态槽，在各表、各任务内按槽配对重抽 5,000 次。同一槽的重复局、各方法、五个检查点都使用相同的抽样次数。'
          '三组同时区间各自取组内最大绝对偏差的 95% 分位数作共同半宽，分别覆盖 7 个对均匀组的五点均值、35 个单点差值、21 个方法间的均值差。'
          '没有把三组合成一个区间，也没有覆盖训练波动、长期复用五库或事后选择观察指标的影响。')
    print('\n[原始曲线](CATALOG_EVAL_CN.md) · [末三次均值](MEAN_CATALOG_CN.md) · [配对重抽](catalog_band.py) · [全部差值和区间](catalogBand63.json)')


if __name__ == '__main__':
    render(Path(sys.argv[1]))
