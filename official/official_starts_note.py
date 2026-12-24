"""Bound official historical resets separately from simulator use."""
import json
import math
from pathlib import Path
import sys
from fixed_five import TASKS
from official_starts import digest

NAMES=('大齿轮','16 毫米插销','12 毫米插销','8 毫米插杆','RJ45')


def left(a,b,p=3):
    return f'{a*100*10**p//b/10**p:.{p}f}%'


def right(a,b,p=3):
    return f'{-(-a*100*10**p//b)/10**p:.{p}f}%'


def render(root,end):
    file=f'officialStarts{end}.json'
    r=json.loads((root/file).read_bytes())
    assert r['tasks']==list(TASKS)
    for f,v in r['inputs'].items():
        assert digest(root/f)==v
    paths=r['paths']
    limits=[x/sum(p['overall']['done']) for p in paths for bound in ('lower','upper') for x in p['overall'][bound]]
    print(f'# 官方训练中各任务的实际开局份额（54,000 至 {end*1000:,} 轮）')
    print()
    print(f'第 54,000 和 59,000 轮分别重启仿真。按两段各自的全部训练记录，五项任务在每一段的重置份额都落在 **{math.floor(100000*min(limits))/1000:.3f}% 至 {math.ceil(100000*max(limits))/1000:.3f}%**。这是按在跑道数推得的计数边界，与统计置信区间无关。')
    print()
    print('官方采样器按最近成功率分配初态权重，在七类初态和五个任务间做四轮行列归一化。最后按五个任务归一化，每项任务的目标份额为 20%。每次重启的首批 8,192 局单列。各任务用时不同，开局份额和仿真步数份额会有差异。')
    print()
    if end==69:
        parent=json.loads((root/'strideParent69.json').read_bytes())
        assert parent['record']==r['release']
        assert parent['sim']=='2b21af59b17d7dd645db68b61eb457d396cfbf9f'
        assert parent['config']['params/env.yaml']=='df2534f3c0e9cde7c43c1ebe0fd74f29c421593622850eca53cdb291068deccc'
        print('## 同一任务里哪些初态更常被抽到？')
        print()
        print('59,000 到 69,000 轮使用的官方实现，对每个初态取最近最多 50 次记录的成功率 p。'
              '归一化前的权重为 `0.0001 + p^0.66 × (1−p)^0.34`，在 66% 达到最高。最近 50 局都成功或都失败时只剩下限。')
        print()
        print('| 50 次记录中成功 | 成功率 | 原始权重 | 相对最高权重 |')
        print('|---:|---:|---:|---:|')
        weight=lambda p:.0001+p**.66*(1-p)**.34
        for count in (0,1,25,33,45,48,49,50):
            v=weight(count/50)
            print(f'| {count} | {count/50:.0%} | {v:.6f} | {v/weight(.66):.3%} |')
        print()
        print(f'例如同一任务和初态类别内，49 次成功相对 50 次成功的权重约为 {weight(.98)/weight(1):,.0f} 倍，'
              f'48 次成功又比 49 次高 {weight(.96)/weight(.98)-1:.1%}。'
              '这是固定历史下的权重比。不同初态类别的归一化因子可能不同，不能把这个数直接用于跨任务比较。')
        print()
        print('表内是公式举例，未统计训练中各个成功率实际出现的次数。'
              '按[官方训练的配置和源码版本](strideParent69.json)核对了 BalancedVariantScore、BetaSamplingScore 与 SuccessMonitor。')
        print()
    for p in paths:
        s=p['overall']
        total=sum(s['done'])
        print(f"## {s['start']:,} 至 {s['end']:,} 轮")
        print()
        print('| 任务 | 首批开局 | 完成局数 | 后续重置数下限 | 上限 | 重置份额范围 | 仿真步数份额 |')
        print('|---|---:|---:|---:|---:|---:|---:|')
        for i,label in enumerate(NAMES):
            lo=s['lower'][i]
            hi=s['upper'][i]
            print(f"| {label} | {p['first'][i]:,} | {s['done'][i]:,} | {lo:,} | {hi:,} | "
                  f"{left(lo,total)}–{right(hi,total)} | {s['steps'][i]/sum(s['steps']):.2%} |")
        print()
    print('## 逐千轮重置份额范围')
    print()
    print('| 区间（千轮） | '+' | '.join(NAMES)+' |')
    print('|---|---:|---:|---:|---:|---:|')
    for p in paths:
        for s in p['per_thousand']:
            t=sum(s['done'])
            vs=[f'{left(a,t,2)}–{right(b,t,2)}' for a,b in zip(s['lower'],s['upper'])]
            print(f"| {s['start']//1000} → {s['end']//1000} | "+' | '.join(vs)+' |')
    print()
    print('对单个任务，窗口重置数等于该任务完成局数加期末在跑道数，再减期初在跑道数。所有任务的在跑道数合计恒为 8,192，故重置总数等于完成总数。首窗和整段知道期初各项道数，只需对期末取界。其余窗口两端未知，每项以完成数加减 8,192，并约束计数非负、合计等于重置总数。各列界限不能同时达到，表中下限向下取整，上限向上取整。')
    print()
    print(f'[计数与输入摘要]({file}) · [计算](official_starts.py) · [小规模穷举](test_official_starts.py) · [后续精确计数](STRIDE_CN.md)')


if __name__=='__main__':
    render(Path(sys.argv[1]),int(sys.argv[2]))
