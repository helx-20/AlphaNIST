"""Render failure discovery at equal simulator steps and at matched counts of root resets."""
from pathlib import Path
from hashlib import sha256
import json
import sys

LABEL=('均匀 PPO','不分裂','加分裂')
ORDER=('flatplain','growplain','growtree')


def render(root):
    f=root/'common65.json'
    d=json.loads(f.read_bytes())
    rate=json.loads((root/'exposure65.json').read_bytes())
    assert rate['source']==sha256(f.read_bytes()).hexdigest()
    assert d['order']==rate['order']==list(ORDER)
    assert all(sha256((root/f'newSlots65{m}u7000.json').read_bytes()).hexdigest()==d['inputs'][m] for m in ORDER)
    total=d['eligible']['total']
    def counts(values):
        return '、'.join(f'{x:,}' for x in values)
    arms=[d['arm'][m] for m in ORDER]
    k='65'
    observed=[a[k]['failed']['total'] for a in arms]
    expected=rate['matched'][k]['joint']
    assert all(a[k]['touched']['total']==total for a in arms)
    lines=['# 同一批此前没有失败记录的初态，延训各找到了多少？','',
           f"在 262,144 个训练初态中，三组从 54,000 轮到 58,000 轮都没记录过失败的有 **{total:,} 个**。从各自的 58,000 轮策略续训到 65,000 轮，三组均抽遍这批初态。",'',
           f"- **相同仿真步数**下，均匀 PPO、不分裂重采样、加分裂重采样发现失败的不同初态依次为 {counts(observed)} 个。均匀组用在这批初态上的开局最多。",
           f"- **相同开局数**下，每组取 {expected['count']:,} 次可完整观察的开局，预计依次能发现 {counts(map(round,expected['expected']))} 个。重采样在这批开局中更集中地找到了容易失败的初态。",'',
           '两种比较回答的问题不同。后者在已有记录中等量抽取，训练路径和策略均已给定。不能用它推断另跑一组训练的成功率，也不能把两条重采样路径的差异全归因于分裂。','',
           '## 固定仿真步数','',
           '两卡每次更新各模拟 4,096 道、32 步。开局按重置计数，包含第一个动作前的初次抽样，分裂副本不另计开局。每个初态在每条训练路径上首次出现自然失败时只记一次，淘汰不计失败。分母只计上述共同集合中的开局。','',
           '| 从 58 千轮到 | 方式 | 开局次数 | 抽到的不同初态 | 发现失败的初态 | 占共同集合 | 每万开局新发现 |',
           '|---:|---|---:|---:|---:|---:|---:|']
    for k in ('64','65'):
        for name,a in zip(LABEL,arms):
            x=a[k]
            n=x['failed']['total']
            assert abs(x['per_10k']-1.e4*n/x['eligible'])<1.e-9
            lines.append(f"| {k} 千轮 | {name} | {x['eligible']:,} | {x['touched']['total']:,} | {n:,} | {100*n/total:.2f}% | {x['per_10k']:.2f} |")
    lines.extend(['','按终止时刻统计。截至 65,000 轮，三组在最后 1,000 轮首次记录到失败的初态依次为 '+
                  counts(a['crossing']['added']['total'] for a in arms)+' 个。其中首次失败只来自 64,000 轮之前开局的有 '+
                  counts(a['crossing']['prior_only']['total'] for a in arms)+' 个，没有新旧开局同时首次失败的情况。','',
                  '## 相同开局数','',
                  '每个截止点都剔除最后 349 个仿真步开始的局，以便每次开局都留足 350 步。按训练千轮和进程分层，在各层从这批开局中不放回地抽取三组最小数。另一次在层内再按任务对齐，检查任务构成变化。两种算法都只对已有记录做离线计算，不改变训练抽样。','',
                  '| 截止千轮 | 方式 | 完整开局数 | 发现失败的初态 | 等开局数 | 预计发现 | 另按任务对齐后的开局数 | 预计发现 |',
                  '|---:|---|---:|---:|---:|---:|---:|---:|'])
    assert all(not a['crossing']['tied']['total'] for a in arms)
    for k in ('64','65'):
        for i,(name,a) in enumerate(zip(LABEL,arms)):
            x=a[k+'_full']
            y=rate['matched'][k]
            assert all(v['all_draws'][i]==x['eligible'] for v in y.values())
            assert all(v['expected'][i]<=x['failed']['total']+1.e-9 for v in y.values())
            lines.append(f"| {k} | {name} | {x['eligible']:,} | {x['failed']['total']:,} | {y['joint']['count']:,} | {y['joint']['expected'][i]:,.1f} | {y['task']['count']:,} | {y['task']['expected'][i]:,.1f} |")
    lines.extend(['','一层共有 N 次开局，抽取 n 次。某初态有 K 次开局至少一条路径失败，则完全漏掉它的概率为 C(N−K,n) / C(N,n)。同一开局有多条失败路径也只占一次。各层独立抽取，将漏掉的概率相乘，再用 1 减去乘积，最后对所有初态求和。这样直接得到期望值。','',
                  '## 三组找到的初态是否相同？','',
                  '下面按相同仿真步数统计，八类互斥。','',
                  '| 截止千轮 | 只有均匀 | 只有不分裂 | 只有分裂 | 仅均匀和不分裂 | 仅均匀和分裂 | 仅两种重采样 | 三组都有 | 三组都无 |',
                  '|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for k in ('64','65'):
        t=d['intersections'][k]
        assert sum(x['total'] for x in t.values())==total
        lines.append('| '+k+' | '+' | '.join(f"{t[c]['total']:,}" for c in ('U','P','T','UP','UT','PT','UPT','none'))+' |')
    lines.extend(['','“从未记录失败”是对已观察历史的描述，不能证明这些初态容易或始终能够成功。各组的 58,000 轮策略、此前经历、观察到的失败与后续训练轨迹均有差异。统计范围只含训练库，不含五张评测表。','',
                  '[原始分母](GROW_SLOTS_CN.md) · [共同集合](common65.json) · [开局数对齐](exposure65.json) · [重建初态](grow_common.py) · [等量抽取](grow_exposure.py)'])
    return '\n'.join(lines)


if __name__=='__main__':
    print(render(Path(sys.argv[1])))
