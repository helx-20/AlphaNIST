"""Rebuild the descriptive tables from the eight public point panels and checked counts."""
import json
import sys
from pathlib import Path
from hashlib import sha256

import numpy as np
from reason_manifest import verify_reasons
from contact_pair import ARMS, AGES, SEED, MEASURES, match, effects
from node128_note import LABEL, value

N = 102400
FILES = ('lateFull105.json', 'nodeResults128.json')
PAIRS = {'dynamic': ('动态重开', 'XA_A'), 'fixed': ('提前八步', 'XR_DR'),
         'difference': ('动态减固定', 'interaction')}


def streams(folder, m, docs):
    """Compare exact bytes only. A different hash need not imply a large action change."""
    from node128_panel import METHOD
    stem = METHOD[m].capitalize() + 'GrowplainS82U'
    runs = []
    for prefix, d in zip(('', 'node128'), docs, strict=True):
        proof = d['training'][m]
        for n in (36, 4000):
            raw = (folder / (prefix + stem + str(n) + '.json')).read_bytes()
            record = json.loads(raw)
            if n == 36:
                assert sha256(raw).hexdigest() == proof['pilot']
            else:
                assert record['model']['sha'] == proof['sha']
            assert record['age'] == 88000 + n and record['parent'] == proof['parent']
            assert record['stem'] == stem + str(n) and record['initial_lr'] == proof['initial_lr']
            assert record['entropy_on'] == n and not record['entropy_off'] and not record['solver_faults']
            assert [a['seed'] for a in record['actions']] == [82,83]
            runs.append(record)
    same = ('method','arm','code','sim','parent','bank','initial','first','initial_lr','start','reference')
    assert all(all(u[k] == runs[0][k] for k in same) for u in runs)
    out = []
    for i,j in ((0,1),(2,3),(1,3)):
        count = 0
        first = []
        for a,b in zip(runs[i]['actions'], runs[j]['actions'], strict=True):
            for k in ('before','after','actions'):
                assert len(a[k]) == len(b[k]) == 32
            assert a['actions'][0] == b['actions'][0]
            count += sum(x == y for k in ('before','after') for x,y in zip(a[k],b[k],strict=True))
            first.append(str(next((s for s,(x,y) in enumerate(zip(a['actions'],b['actions']),1) if x!=y), '相同')))
        out.append(f'{count}/128，'+ '、'.join(first))
    return out


def read(folder):
    q = json.loads((folder / 'contactPair105.json').read_bytes())
    assert q['trials'] == N and q['draws'] == 5000 and q['family'] == len(q['items']) == 10
    assert q['seed'] == SEED and tuple(q['codes']) == ARMS and tuple(q['ages']) == AGES
    assert len(q['files']) == 8
    base = [json.loads((folder / name).read_bytes()) for name in FILES]
    for j, age in enumerate(AGES):
        docs = []
        for h, prefix in enumerate(('late','node')):
            name = f'{prefix}Point{age}.json'
            data = (folder / name).read_bytes()
            assert sha256(data).hexdigest() == q['files'][name] == base[h]['files'][name]
            d = verify_reasons(json.loads(data))
            assert d['at'] == age * 1000 and d['trials'] == N and d['slots'] == 37530
            totals = np.asarray([d['counts'][m] for m in ARMS]).sum(-1)
            assert totals.shape == (4, 6) and np.all(totals.sum(-1) == N)
            expected = np.stack((N - totals[:, 0], totals[:, 1:4].sum(-1)), axis=-1)
            np.testing.assert_array_equal(expected, q['failures_and_force'][h][j])
            docs.append(d)
        match(*docs)
    return q, base, {m:streams(folder, m, docs) for m in ARMS}


def report(q, base, checks=None):
    cells = np.asarray(q['failures_and_force'])
    assert cells.shape == (2, 4, 4, 2) and np.all(cells[...,0] >= cells[...,1])
    rates = 100 * (1. - cells / N)
    items = q['items']
    for k, pp in effects(rates).items():
        np.testing.assert_allclose(pp, items[k]['pp'], atol=1.e-11)
    for col, key in enumerate(('fail','force')):
        x = np.asarray(q[key])
        assert x.shape == (4,4,4) and x.min() >= 0
        np.testing.assert_array_equal(x[..., :3].sum(-1), cells[0,...,col])
        np.testing.assert_array_equal(x[..., [0,1,3]].sum(-1), cells[1,...,col])
    def row(code, met):
        key = 'late_' + met + '_' + PAIRS[code][1]
        a, b = [v['items'][key]['pp'] for v in base]
        ci = items[met+'_'+code]
        np.testing.assert_allclose(b - a, ci['pp'], atol=1.e-11)
        return a, b, ci
    a, b, ci = row('dynamic', 'success')
    verdict = {'positive':'新增机的收益较高。','negative':'新增机的收益较低。',
               'unresolved':'两次收益差的区间包含零，无法确认两机不同。','undefined':'收益差区间无法估计。'}
    print('# 同一批模型换机续训，增加超力练习的收益能否复现')
    print()
    print(f'动态重开时，增加超力练习使每 102,400 次中的平均成功数在原机变化 {a*N/100:+.2f} 次，在新增机变化 {b*N/100:+.2f} 次。'
          f'两次收益之差为 {value(ci)} 个百分点。'+verdict[ci['direction']])
    print()
    print('两台机器各自从四组对应的 88 千轮模型出发。四个方法的起点各不相同，同一方法跨机起点一致。'
          '下面都在同一评测机、同五库、同试次下比较 89–92 千轮原噪声的四点均值。')
    print()
    print('## 同一种重开方式下，超力计三次减各类等权')
    print()
    print('两机各自的列是每 102,400 次平均增加的成功数或减少的超力数。最右列为新增机收益减原机收益，以百分点及同时 95% 区间表示。')
    print()
    print('| 对照 | 看哪一项 | 原机平均次数差 | 新增机平均次数差 | 收益差及区间（百分点） |')
    print('|---|---|---:|---:|---:|')
    for code, (label, _) in PAIRS.items():
        for met, name in zip(MEASURES, ('成功增加', '超力减少'), strict=True):
            a,b,ci = row(code,met)
            print(f'| {label} | {name} | {a*N/100:+.2f} | {b*N/100:+.2f} | {value(ci)} |')
    print()
    print('## 同一种方法换机后的结果')
    print()
    print('| 方法 | 原机成功率 | 新增机成功率 | 新增机减原机（百分点） |')
    print('|---|---:|---:|---:|')
    for i,m in enumerate(ARMS):
        a,b = rates[:,:,i,0].mean(-1)
        ci = items['moved_'+m]
        print(f'| {LABEL[m]} | {a:.4f}% | {b:.4f}% | {value(ci)} |')
    print()
    print('## 哪些失败在两次续训中重复出现')
    print()
    print('四点合计 409,600 次。按初态匹配时，仍要求同库、同任务、同一千轮检查点。'
          '同次重合与同初态错次可配之和，再加各自配不上的部分，等于各自的总次数。超力是全部失败中的一部分。')
    print()
    print('| 方法 | 结局 | 同次重合 | 仅原机该次 | 仅新增机该次 | 同初态错次可配 | 原机配不上 | 新增机配不上 |')
    print('|---|---|---:|---:|---:|---:|---:|---:|')
    for i,m in enumerate(ARMS):
        for key,lab in [('fail','失败'),('force','超力')]:
            e,d,l,r = np.asarray(q[key])[:,i].sum(0)
            print(f'| {LABEL[m]} | {lab} | {e:,} | {l+d:,} | {r+d:,} | {d:,} | {l:,} | {r:,} |')
    print()
    print('仅原机该次、仅新增机该次都含可在同初态其他试次配上的部分。错次配对按两机在同一初态的较少失败次数减去同次重合次数计算。'
          '它只给出可配对的上限，同次都失败也不能证明该初态无解。')
    print()
    if checks is not None:
        print('## 相同随机数能否重现同一批动作')
        print()
        print('每格先列两卡各 32 步抽动作前后随机状态的相符数，再列种子 82、83 的整批动作摘要第一次不同的步号。'
              '整批摘要不同只说明字节不同，不能据此估计动作偏差有多大。首段尚未开始优化器更新。')
        print()
        print('| 方法 | 原机短测与正式 | 新增机短测与正式 | 两机正式 |')
        print('|---|---|---|---|')
        for m in ARMS:
            print('| ' + LABEL[m] + ' | ' + ' | '.join(checks[m]) + ' |')
        print()
    print('只看十项同时区间。按库和任务分层，对 37,530 个初态配对重抽 5,000 次，种子 105128，层内按抽到的试次数归一，25 层等权。'
          '区间只反映评测初态抽样波动。两机训练种子相同，计算环境不同，不能当作两次独立种子试验，也不能直接归因于 CUDA。')
    print()
    print('[复查方案](CONTACT_PAIR_CN.md) · [原机](lateFull105.json) · [新增机](nodeResults128.json) · '
          '[逐点分解](contactPair105.json) · [程序](contact_pair.py)')


if __name__ == '__main__':
    report(*read(Path(sys.argv[1])))
