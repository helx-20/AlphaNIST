"""Render raw policy comparisons separately from the trailing four-point display."""
import json
from pathlib import Path
import sys
from fixed_five import STAMP,TASKS,verify
from stride_report import check_schedule,route,earlier,official,key,risk_key,digest
from stride_parent import validate

TASK=('大齿轮','16 毫米插销','12 毫米插销','8 毫米插杆','RJ45')


def check(root,k,mode,a):
    file=f'stride{k+4}{mode}{a}.json'
    d=json.loads((root/file).read_bytes())
    verify(d)
    assert d['group']==mode and d['start']==k and d['at']==a*1000
    assert d['tasks']==list(TASKS) and d['manifest']==STAMP and d['bootstrap']==5000
    names,rules=route(k,mode,a)
    assert names==d['order'] and check_schedule(k,mode,a,d['training'])==rules
    expected={earlier(n) for n in names if mode!='ppo' or n!=key(k,a)}
    assert d['inputs']=={f:digest(root/f) for f in expected}
    for name in names:
        q=d['counts'][name]
        assert q['clean']==d['totals'][name]['success']==102400-q['safety']-q['timeout']
        assert d['training'][name]['sha']==d['totals'][name]['sha']
    for metric,recs in d['pairs'].items():
        assert set(recs)==set(rules)
        for label,row in recs.items():
            assert row['coefficients']==rules[label]
            assert row['net']==sum(c*d['counts'][name][metric] for name,c in rules[label].items())
            assert row['net']==sum(row['by_bank'])==sum(row['by_task'])
    return d,file


def counts(r):
    return f"{r['clean']:,} | {r['clean']/102400:.3%} | {r['safety']:,} | {r['timeout']:,}"


def delta(d,label):
    z=d['pairs']['clean'][label]
    lo,hi=z['macro']['interval']
    return f"{z['net']:+,} | {z['macro']['pp']:+.3f} | [{lo:+.3f}, {hi:+.3f}]"


def page(root,k,last,cross):
    ppo={}
    links=[f'[上一段恢复记录](strideParent{k}.json)']
    parent=json.loads((root/f'strideParent{k}.json').read_bytes())
    assert validate(parent)['age']==k*1000
    base=official(k,k)
    for a in range(k+1,last+1):
        d,file=check(root,k,'ppo',a)
        assert d['training'][base]['sha']==parent['model']['sha']
        ppo[a]=d
        links.append(f'[官方 {a}k]({file})')
    d=ppo[last]
    latest=d['counts'][key(k,last)]
    print(f'# 官方自适应 PPO 从 {k*1000:,} 轮到 {last*1000:,} 轮')
    print()
    print(f"官方在第 {last*1000:,} 轮成功 **{latest['clean']:,} / 102,400** 局，五任务平均成功率 **{latest['clean']/102400:.3%}**，"
          f"相对第 {k*1000:,} 轮的成功局数变化为 {d['pairs']['clean']['ppo_start']['net']:+,} 局。全程熵系数 0.006，测试用同一套五库。")
    print()
    print('## 逐千轮五库实测')
    print()
    print('| 训练轮次 | 成功局数 | 平均成功率 | 安全失败 | 纯超时 | 与本段起点的成功局数差 | 差值（百分点） | 配对 95% 区间 |')
    print('|---:|---:|---:|---:|---:|---:|---:|---:|')
    print(f"| {k*1000:,} | {counts(d['counts'][base])} | — | — | — |")
    for a,r in ppo.items():
        print(f"| {a*1000:,} | {counts(r['counts'][key(k,a)])} | {delta(r,'ppo_start')} |")
    print()
    print('## 各任务实际开局数')
    print()
    print('重启时首批开局单列。每千轮用各任务完成数加期末在跑道数、减期初在跑道数，得到这段时间实际重置的次数。表内为训练数据。')
    print()
    print('| 区间（千轮） | '+' | '.join(TASK)+' | 合计 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    def display(label,n):
        assert len(n)==5 and min(n)>=0
        print('| '+label+' | '+' | '.join(f'{v:,}' for v in [*n,sum(n)])+' |')
    start=d['training'][key(k,last)]['occupancy']['first']
    display('首批',start)
    before=[0]*5
    for a,r in ppo.items():
        item=r['training'][key(k,a)]
        assert item['occupancy']['first']==start
        cur=item['occupancy']['resets']
        assert sum(cur)==item['total']['done']
        display(f'{a-1} → {a}',[x-y for x,y in zip(cur,before,strict=True)])
        before=cur
    print()
    print('官方在七类初态和五项任务上反复做行、列归一化，最后按任务列归一。每项任务的目标抽样份额是 20%。实际开局数会有波动，各任务的平均局长不同，消耗的仿真步数也会不同。')
    assert cross in (0,k+3,k+4) and cross<=last
    for a in range(k+3,cross+1):
        r,file=check(root,k,'cross',a)
        links.append(f'[三条路径 {a}k]({file})')
        new=a==k+4
        print()
        title='官方持续开熵，两条风险路径最后一千轮关熵' if new else '三条路径都开熵'
        print(f'## {a*1000:,} 轮，{title}')
        print()
        print('| 路径 | 成功局数 | 成功率 | 安全失败 | 纯超时 | 相对官方的成功局数差 | 差值（百分点） | 配对 95% 区间 |')
        print('|---|---:|---:|---:|---:|---:|---:|---:|')
        print(f"| 官方 | {counts(r['counts'][key(k,a)])} | — | — | — |")
        methods={'plain':'不分裂','tree':'加分裂'}
        for m,label in methods.items():
            print(f"| {label} | {counts(r['counts'][risk_key(k-1,m,a)])} | {delta(r,m+'_level')} |")
        print()
        print(f"本轮两项相对官方的成功率差同时计算 95% 区间，半宽均为 {r['simultaneous']['level']['radius']:.3f} 个百分点。")
        print()
        t=a-1 if new else k-1
        print(f"下表比较 {t*1000:,} 至 {a*1000:,} 轮的成功局数变化。相对增量是重采样组的变化减去同期官方组的变化。")
        print()
        print('| 路径或对比 | 成功局数变化 | 变化（百分点） | 配对 95% 区间 |')
        print('|---|---:|---:|---:|')
        print(f"| 官方 | {delta(r,'ppo_adjacent' if new else 'ppo_open')} |")
        for m,label in methods.items():
            print(f"| {label} | {delta(r,m+('_cool' if new else '_gain'))} |")
            print(f"| {label}相对增量 | {delta(r,m+'_change')} |")
    print()
    print('每项任务 20,480 局，按库和任务分层，按相同初态槽配对重抽 5,000 次。表格给出各项单独的区间，仅反映当前模型在这些测试场景上的波动。测试库反复使用。官方和两条风险路径的初态库、重启时点和开局抽样都不同，不能把差值全部归因于重采样。[三组开熵比较](OPEN_TREND_CN.md)单列各组增量和组间差的变化。')
    print()
    print(' · '.join([*links,'[比较设计](STRIDE_CN.md)','[逐局核对](stride_report.py)']))


if __name__=='__main__':
    page(Path(sys.argv[1]),*map(int,sys.argv[2:]))
