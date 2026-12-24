"""Separate final performance from the change during cooldown."""
import sys
import json
from pathlib import Path
from hashlib import sha256

NAME=('均匀 PPO','不分裂','加分裂')


def render(root,t):
    file=f'endBands{t}.json'
    d=json.loads((root/file).read_bytes())
    ref=(root/f'tailBands{t}.json').read_bytes()
    assert d['reference']==sha256(ref).hexdigest() and d['manifest']==json.loads(ref)['manifest']
    assert d['last']==t and d['reps']==5000
    def ci(v):
        return f'[{v[0]:+.1f}, {v[1]:+.1f}]'
    def cell(r,k):
        return f"{r[k]['per_10k']:+.1f} {ci(r[k+'_ci'])}"
    lines=['# 在同一批高风险初态上，延长训练改变了什么？','',
           '按首帧初始风险分数在五库混排。最高 10% 有 10,240 局，其余 90% 有 92,160 局。分界同分按比例计入。每一行都比较最后 1,000 轮关熵后的成功率。为便于比较，先列两段的净增局数，再分别换算成每万局。','',
           '这里比较各次收尾的终点。[收尾阶段的变化](COOLDOWN_BANDS_CN.md)还要扣除关熵前就存在的差距，两项含义不同。以下都是原始筛选路径的后续训练，[另两次训练的第 59,000 轮结果](SCORE_BANDS_CN.md)单列。']
    for key,title in (('relative','同一轮次，重采样相对均匀 PPO'),('longer','同一条训练路径，本次终点相对上次终点')):
        rows=[r for r in d['rows'] if r['group']==key]
        lines.extend(['',f'## {title}','','| 千轮 | 方法 | 高分段净增局 | 其余净增局 | 高分段每万局及区间 | 其余每万局及区间 | 高分段减其余 | 差值的同时区间 |',
                      '|---|---|---:|---:|---:|---:|---:|---:|'])
        for r in rows:
            n=r['end']
            assert r['high']['n']==10240 and r['other']['n']==92160
            assert abs(r['high']['net']+r['other']['net']-d['totals'][r['second']]+d['totals'][r['first']])<1.e-8
            age=str(n) if key=='relative' else f"{r['first'][-2:]}→{n}"
            lines.append(f"| {age} | {NAME[r['arm']]} | {r['high']['net']:+,.1f} | {r['other']['net']:+,.1f} | {cell(r,'high')} | {cell(r,'other')} | {r['difference']:+.1f} | {ci(r['joint'])} |")
        lines.extend(['',f'最后一列同时覆盖本表 {len(rows)} 项高低段之差，单位为每万局。正值表示高分段的比较结果更有利。'])
    lines.extend(['','## 如何理解这些数字','',
                  '加分裂组从 59,000 轮延长到 65,000 轮，风险最高的 10% 多成功 79 局，其余 90% 多成功 66 局。按每万局计，高分段进步更多。但在 65,000 轮，加分裂组在高分段仍比同轮均匀 PPO 少成功 5 局。','',
                  '在 65,000 轮，不分裂相对均匀 PPO 的高分段和其余部分分别少成功 18 局和 17 局。这次没有观察到相对收益集中于高分段。两段之差的区间跨零，尚不能断言高分段更差。','',
                  '在每张表和每个任务中，以初态槽为单位同时重抽所有模型，保留各槽的重复局，重新计算两段分母。每段的 95% 区间取 5,000 次结果的分位数。各表分别用每轮重抽中段间差值的最大绝对偏离给出同时 95% 区间。只描述固定模型在这套重复使用的五库上的表现，不覆盖训练波动。','',
                  f'[明细]({file}) · [复算程序](endpoint_bands.py) · [边界测试](test_endpoint_bands.py)'])
    return '\n'.join(lines)


if __name__=='__main__':
    print(render(Path(sys.argv[1]),int(sys.argv[2])))
