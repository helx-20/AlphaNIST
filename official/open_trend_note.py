"""Render open-entropy results at matched ages. No cooldown rows are accepted."""
import json
from math import ceil
from pathlib import Path
import sys
from open_trend import BASE,ARMS,PAIRS,N,identity,window

TITLE={'official':'官方 PPO','plain':'更新风险，不分裂','tree':'更新风险，加分裂'}


def band(c,kind='single'):
    a,b=c[kind]
    return f'[{a:+.3f}, {b:+.3f}]'


def show(d):
    assert d['bootstrap']==5000 and d['trials']==N and d['slots']==37530
    rows=d['points']
    series={m:{r['age']//1000:r for r in d['series'][m]} for m in ARMS}
    last=[max(series[m]) for m in ARMS]
    assert last==d['through']
    c=d['contrasts']
    for m,ix in series.items():
        assert list(ix)==list(range(BASE,max(ix)+1))
        for a,r in ix.items():
            raw=rows[r['i']]
            assert raw['key']==identity(m,a)[1] and raw['success']==r['success']
            assert r['sum_success']==sum(ix[k]['success'] for k in window(a))
            assert r['mean']==r['sum_success']/(r['n']*1024) and r['n']==len(window(a))
    age=min(last)
    print('# 开熵续训的五任务成功率\n')
    print(f'三条训练都测到第 {age*1000:,} 轮。以下所有点均保持熵系数 0.006。')
    print('每千轮在相同的五张测试表上各测 102,400 局，五项任务等权。三条曲线共用 54,000 轮的起点。\n')
    print('## 同轮比较\n')
    print('| 训练 | 单点成功局 | 单点成功率 | 最近四点平均 | 安全失败 | 纯超时 |')
    print('|---|---:|---:|---:|---:|---:|')
    for m in ARMS:
        r=series[m][age]
        x=rows[r['i']]
        print(f"| {TITLE[m]} | {r['success']:,} | {r['success']/1024:.3f}% | {r['mean']:.3f}% | {x['safety']:,} | {x['timeout']:,} |")
    print(f'\n差值均为前者减后者，单位为百分点。平均值取第 {age-3} 至 {age} 千轮。\n')
    print('| 两条训练 | 单点成功差（局） | 单点差 | 单项 95% 区间 | 四点平均差 | 单项 95% 区间 | 四点平均差同时区间 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for x,y in PAIRS:
        a,b=[c[f'{x}-{y}.{age}.{k}'] for k in ('level','mean')]
        print(f"| {TITLE[x]} − {TITLE[y]} | {a['net']:+,} | {a['pp']:+.3f} | {band(a)} | {b['pp']:+.3f} | {band(b)} | {band(b,'simultaneous')} |")
    assert d['tasks'][-1]=='rj45'
    print('\n将四点内多成功的局数按任务拆开。RJ45 共 81,920 局，另外四项合计 327,680 局，同一测试初态在不同检查点重复评测。\n')
    print('| 两条训练 | 四点总差（局） | RJ45（局） | 其余四项（局） |')
    print('|---|---:|---:|---:|')
    for x,y in PAIRS:
        r=c[f'{x}-{y}.{age}.mean']
        assert r['n']==4 and r['net']==sum(r['task'])
        print(f"| {TITLE[x]} − {TITLE[y]} | {r['net']:+,} | {r['task'][-1]:+,} | {sum(r['task'][:-1]):+,} |")
    print('\n## 同轮差距在扩大吗？\n')
    print(f"单点用第 {age} 千轮的组间差减去第 {age-4} 千轮的组间差。四点平均比较 {age-3}–{age} 千轮和 {age-7}–{age-4} 千轮，两个窗口不重叠。正值表示前者相对后者的表现改善，单位为百分点。\n")
    print('| 两条训练 | 单点差变化 | 单项 95% 区间 | 四点平均差变化 | 单项 95% 区间 | 四点变化同时区间 |')
    print('|---|---:|---:|---:|---:|---:|')
    changes=d['changes']
    for x,y in PAIRS:
        level,mean=(changes['table'][f'{x}-{y}.{age}.{s}'] for s in ('level','mean'))
        for r,kind in ((level,'four'),(mean,'blocks')):
            assert r['net']==c[f'{x}.{age}.{kind}']['net']-c[f'{y}.{age}.{kind}']['net']
        print(f"| {TITLE[x]} − {TITLE[y]} | {level['pp']:+.3f} | {band(level)} | {mean['pp']:+.3f} | {band(mean)} | {band(mean,'simultaneous')} |")
    print(f"\n本表的同时区间单独覆盖各对路径从第 61 千轮起，两边均有完整记录的 {changes['count']} 项单点差变化和四点平均差变化。相对改善可能来自另一组回落，各组自身的变化见下文。")
    # If one trajectory lags, keep three-way comparisons anchored to the last common
    # age but display the later pair as well. Never compare unequal endpoints.
    short={'official':'官方 PPO','tree':'分裂组','plain':'不分裂组'}
    for x,y in PAIRS:
        end=min(max(series[x]),max(series[y]))
        if end<=age:
            continue
        print(f'\n## {short[x]}和{short[y]}都测到了第 {end*1000:,} 轮\n')
        print(f'下表按相同轮次相减。差值为{short[x]}减{short[y]}，单位为百分点。'
              '成功、安全失败和纯超时的净变化按各行全部测试局数统计。\n')
        print(f'| 千轮 | {short[x]} | {short[y]} | 成功增减 | 安全失败增减 | 纯超时增减 | 成功率差 | 单项 95% 区间 | 同时 95% 区间 |')
        print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
        for key,lo in [('level',end),('mean',end-3)]:
            r=c[f'{x}-{y}.{end}.{key}']
            n=end-lo+1
            counts={m:sum(series[m][i]['success'] for i in range(lo,end+1)) for m in (x,y)}
            assert r['n']==n and r['net']==counts[x]-counts[y]==-r['safety']-r['timeout']
            assert abs(r['net']/(n*1024)-r['pp'])<1.e-10
            for metric in ('safety','timeout'):
                assert r[metric]==sum(rows[series[x][i]['i']][metric]-rows[series[y][i]['i']][metric] for i in range(lo,end+1))
            span=str(end) if n==1 else f'{lo}–{end}'
            print(f"| {span} | {counts[x]/(n*1024):.3f}% | {counts[y]/(n*1024):.3f}% | {r['net']:+,} | "
                  f"{r['safety']:+,} | {r['timeout']:+,} | {r['pp']:+.3f} | {band(r)} | {band(r,'simultaneous')} |")
        shift=changes['table'][f'{x}-{y}.{end}.mean']
        prev=c[f'{x}-{y}.{end-4}.mean']
        assert shift['net']==r['net']-prev['net']
        print(f"\n与 {end-7}–{end-4} 千轮相比，四点平均差变化 {shift['pp']:+.3f} 个百分点，"
              f"单项 95% 区间 {band(shift)}，组间差变化的同时区间 {band(shift,'simultaneous')}。")
    print('\n## 最近四点比此前四点提高了多少？\n')
    print('各行取该组最新进度，两段没有重叠。三条训练到达的轮次可能不同。\n')
    print('| 训练 | 截至千轮 | 最新单点 | 前四点平均 | 最近四点平均 | 平均差 | 单项 95% 区间 | 同时区间 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for m,a in zip(ARMS,last,strict=True):
        ix=series[m]
        w=c[f'{m}.{a}.blocks']
        assert abs(ix[a]['mean']-ix[a-4]['mean']-w['pp'])<1.e-10
        print(f"| {TITLE[m]} | {a} | {ix[a]['success']/1024:.3f}% | {ix[a-4]['mean']:.3f}% | {ix[a]['mean']:.3f}% | {w['pp']:+.4f} | {band(w)} | {band(w,'simultaneous')} |")
    print('\n同一组相邻两段各测 409,600 局。下表按任务拆开成功局数的增减，正数表示后四点成功更多。\n')
    detail=d['components']
    assert detail['order']==['gear_mesh_large','peg_insert_16mm','peg_insert_12mm','rod_insert_8mm',
                             'rj45','fewer_safety','fewer_timeout']
    print('| 训练 | 后四点（千轮） | 大齿轮 | 16 mm 插销 | 12 mm 插销 | 8 mm 插杆 | RJ45 | 合计 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for m,a in zip(ARMS,last,strict=True):
        key=f'{m}.{a}.blocks'
        w=c[key]
        v=detail['table'][key]['net']
        assert v==w['task']+[-w['safety'],-w['timeout']] and sum(v[:5])==sum(v[5:])==w['net']
        print(f"| {TITLE[m]} | {a-3}–{a} | "+' | '.join(f'{n:+,}' for n in v[:5])+f" | {w['net']:+,} |")
    print('\n也可以按失败类型拆开同一批增减。正数表示该类失败减少，负数表示增加。两列相加得到上表的合计。\n')
    print('| 训练 | 后四点（千轮） | 安全失败减少（局） | 纯超时减少（局） |')
    print('|---|---:|---:|---:|')
    for m,a in zip(ARMS,last,strict=True):
        v=detail['table'][f'{m}.{a}.blocks']['net']
        print(f"| {TITLE[m]} | {a-3}–{a} | {v[5]:+,} | {v[6]:+,} |")
    n1,n2=detail['count']
    r1,r2=detail['radius']
    assert [n1,n2]==[sum(a-60 for a in last)*k for k in [5,2]]
    print(f'\n同时 95% 区间的半宽向上取整后，分任务为 ±{ceil(r1)} 局，分失败类型为 ±{ceil(r2)} 局。两组区间分别覆盖三条路径从第 61 千轮起所有相邻四点窗口的 {n1} 项任务差和 {n2} 项失败类型差。合计的区间见本节首表。')
    split=detail['cross']
    assert split['tasks']==d['tasks']+['other_four'] and split['count']==6*n2
    print('\n<details>\n<summary>按任务查看安全失败与纯超时各减少多少局</summary>\n')
    print('| 训练 | 后四点（千轮） | 失败类型 | 大齿轮 | 16 mm 插销 | 12 mm 插销 | 8 mm 插杆 | RJ45 | 除 RJ45 外四项合计 |')
    print('|---|---:|---|---:|---:|---:|---:|---:|---:|')
    for m,a in zip(ARMS,last,strict=True):
        key=f'{m}.{a}.blocks'
        net=split['table'][key]['net']
        assert [sum(r) for r in net[:5]]==c[key]['task']
        for j,name in enumerate(['安全失败','纯超时']):
            cells=[r[j] for r in net]
            assert cells[-1]==sum(cells[:4]) and sum(cells[:5])==detail['table'][key]['net'][5+j]
            print(f"| {TITLE[m]} | {a-3}–{a} | {name} | "+' | '.join(f'{n:+,}' for n in cells)+' |')
    print(f"\n最后一列汇总前四项，便于和 RJ45 比较。此表的同时 95% 区间单独覆盖三条路径所有相邻四点窗口、六种任务分组和两种失败类型的 {split['count']} 项差值，半宽向上取整为 ±{ceil(split['radius'])} 局。\n\n</details>")
    print('\n## 最近四点与本组此前最高值\n')
    print('只比较从 54,000 轮开始、已测满四点的窗口。每组第一行允许与最近四点部分重叠，第二行将参照限制为最近四点开始之前已结束的窗口。同分取较早者。\n')
    print('| 训练 | 最新窗口（千轮） | 参照 | 参照窗口（千轮） | 共用点数 | 参照均值 | 净增局数 | 平均差（百分点） | 同时 95% 区间 |')
    print('|---|---:|---|---:|---:|---:|---:|---:|---:|')
    peak=d['peaks']
    fmt=lambda r:f"{r['start']//1000}–{r['end']//1000}"
    for m in ARMS:
        x=peak['arms'][m]
        for name,title in [('previous','此前最高'),('distinct','不重叠最高')]:
            r=x['comparisons'][name]
            print(f"| {TITLE[m]} | {fmt(x)} | {title} | {fmt(r)} | {r['overlap']} | {r['mean']:.3f}% | {r['net']:+,} | {r['pp']:+.4f} | {band(r,'simultaneous')} |")
    print(f"\n净增局数按四次测试共 409,600 局计算。共用点在相减时抵消。为计入挑选此前最高值带来的影响，本表的同时区间单独覆盖三条路径各自所有完整四点窗口之间的 {peak['count']} 项比较。不会因为单个点刷新纪录就认定模型还在进步。")
    print('\n## 每千轮记录\n')
    print('每格依次列出当轮成功率和滑动平均。滑动平均含当前点和此前三点，前几个点有多少用多少。横线表示尚未测完五张表。\n')
    print('| 千轮 | 官方 PPO | 更新风险，不分裂 | 更新风险，加分裂 |')
    print('|---:|---:|---:|---:|')
    for a in range(BASE,max(last)+1):
        cells=[]
        for m in ARMS:
            r=series[m].get(a)
            cells.append('—' if r is None else f"{r['success']/1024:.3f}% / {r['mean']:.3f}%")
        print(f"| {a} | "+' | '.join(cells)+' |')
    print('\n## 比较范围\n')
    print('各组均使用二值奖励。官方组采用原来的开局采样，另两组使用 262,144 个初态混合抽样，每两千轮更新风险模型。分裂组额外复制高风险中途状态。训练段之间从仍在开熵的检查点接续，仿真状态及随机数会重置。')
    print('\n测试时每份策略独立随机执行，限幅系数 0.9，时限 15 秒。每次重抽按测试表与任务分层，按 37,530 个不同初态槽整组抽取，所有策略和轮次共用同一次抽样，重算单点与平均差。相邻平均共享三点，不能视作四次独立训练。')
    print(f"\n单项区间取 5,000 次重抽的 2.5% 与 97.5% 分位。除此前最高值、同轮差距变化、任务及失败类型分解单列的区间外，同时区间取每次重抽中最大绝对偏差的 95% 分位，覆盖当前 {d['comparisons']} 项对比，包括每条路径与四千轮前的单点及两段四点平均差、每对路径同轮的单点及平均差。它们不包含训练随机性，也不覆盖今后持续查看新结果的选择。")
    print('\n[统计数据](openTrend.json) · [逐局配对](open_trend.py) · [训练方案](REACH_CN.md) · [官方检查点](SPAN_EVAL_CN.md)')


if __name__=='__main__':
    show(json.loads((Path(sys.argv[1])/'openTrend.json').read_bytes()))
