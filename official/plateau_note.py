"""Render the precommitted GP84 open to GP85 finish comparison and display historical context."""
from hashlib import sha256
import json
from pathlib import Path
import sys

TASKS=('gear_mesh_large','peg_insert_16mm','peg_insert_12mm','rod_insert_8mm','rj45')
NAMES=('大齿轮','16 mm 插销','12 mm 插销','8 mm 插杆','RJ45')
FIELDS=('clean','safety','timeout','by100')
LABELS=('无故障成功','安全失败','纯超时','100 步内成功')


def interval(d):
    low,high=d['interval']
    return f"[{low:+.3f}, {high:+.3f}]"


def pct(s,n=102400):
    return f"{100*s/n:.3f}%"


def print_main(z):
    a,b=z['order']
    assert z['trials']==102400 and z['slots']==37530 and z['bootstrap']==5000
    assert tuple(z['tasks'])==TASKS
    values=z['counts']
    end,old=values[a],values[b]
    for name in (a,b):
        r=values[name]
        t=z['totals'][name]
        assert r['clean']+r['safety']+r['timeout']==102400 and r['clean']==t['success']
        assert all(t['by_task'][i]+t['safety'][i]+t['timeout'][i]==20480 for i in range(5))
        assert z['training'][name]['sha']==t['sha']
    d={k:z['pairs'][k]['finish'] for k in FIELDS}
    for k,row in d.items():
        assert row['coefficients']=={a:1,b:-1}
        assert sum(row['by_bank'])==sum(row['by_task'])==row['net']==end[k]-old[k]
        assert abs(row['macro']['pp']-row['net']/1024)<1.e-10
    q=d['clean']
    assert q['won']-q['lost']==q['net']
    print('# 不分裂重采样在第 85,000 轮的关熵收尾')
    print()
    print(f"五任务平均成功率从第 84,000 轮的 **{pct(old['clean'])}** 到第 85,000 轮的 **{pct(end['clean'])}**（{end['clean']:,} / 102,400）。同一批测试位置上，由失败转为成功 {q['won']:,} 局，由成功转为失败 {q['lost']:,} 局，净变化 **{q['net']:+,} 局**，即 {q['macro']['pp']:+.3f} 个百分点，配对 95% 区间为 {interval(q['macro'])}。")
    print()
    print('[收尾计划](PLATEAU_CN.md) 只指定这一个终点。以下各区间均按固定五库的 37,530 个初态槽配对重抽 5,000 次。重复出现的槽一起抽取，任务各占 20%。只训过一次，区间不含重训波动，分项区间没有同时校正。')
    print()
    print('## 同一套五库的变化')
    print()
    print('|指标|84,000 轮|85,000 轮|局数变化|百分点变化|95% 区间（百分点）|')
    print('|---|---:|---:|---:|---:|---:|')
    for k,n in zip(FIELDS,LABELS):
        h=d[k]
        print(f"|{n}|{old[k]:,}|{end[k]:,}|{h['net']:+,}|{h['macro']['pp']:+.3f}|{interval(h['macro'])}|")
    print()
    print('每项任务 20,480 局。最后两列为失败数的变化，负数表示减少。')
    print()
    print('|任务|84,000 轮|85,000 轮|成功局变化|成功率变化（百分点）|95% 区间|安全失败|纯超时|')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for i,(k,n) in enumerate(zip(TASKS,NAMES)):
        u,v=[z['totals'][m]['by_task'][i] for m in (b,a)]
        assert v-u==q['by_task'][i] and abs(q[k]['pp']-(v-u)/204.8)<1.e-10
        print(f"|{n}|{pct(u,20480)}|{pct(v,20480)}|{v-u:+d}|{q[k]['pp']:+.3f}|{interval(q[k])}|{d['safety']['by_task'][i]:+d}|{d['timeout']['by_task'][i]:+d}|")
    print()
    print("五张表按 8741、2454000、2454100、2454200、2454300 排列，成功数依次变化 "+'、'.join(f'{x:+d}' for x in q['by_bank'])+' 局。')


def show(folder):
    def load(name):
        return json.loads((folder/name).read_bytes())
    def digest(name):
        return sha256((folder/name).read_bytes()).hexdigest()
    z=load('plateau85.json')
    a,b=z['order']
    assert (a,b)==('close85','s84plain84') and z['at']==85000
    train=z['training'][a]
    assert train['entropy_off']==1000 and train['entropy_on']==0
    assert z['inputs']=={'steady84plain84.json':digest('steady84plain84.json')}
    old=load('SearchGrowplainS78U4000.json')
    close=load('SearchGrowplainS80U1000.json')
    assert train['audit']==digest('SearchGrowplainS80U1000.json')
    assert close['start']==old['model']['sha']==train['parent']==z['totals'][b]['sha']
    assert close['model']['sha']==z['totals'][a]['sha']
    assert close['model']['optimizer_steps']==old['model']['optimizer_steps']+20000
    assert close['model']['observations']==old['model']['observations']+262144000
    assert close['table']==load('reachgrowplain84.json')['table']
    assert close['entropy']==0 and close['solver_faults']==0
    print_main(z)
    past=load('durationplain69.json')
    assert past['manifest']==z['manifest'] and past['tasks']==z['tasks']
    print()
    print('## 同一主线在其他轮次的收尾')
    print()
    print('每次都从对应的开熵检查点单独收尾 1,000 轮。开熵训练沿开熵分支继续，各个关熵终点互不衔接。这里只作历史描述，未从中选择本次收尾模型。')
    print()
    print('|轮次|开熵端成功率|收尾成功率|变化（局）|变化（百分点）|配对 95% 区间|')
    print('|---|---:|---:|---:|---:|---:|')
    for age in (59,65,69,85):
        if age==85:
            x,y=[z['counts'][m]['clean'] for m in (b,a)]
            d=z['pairs']['clean']['finish']['macro']
        else:
            d=past['comparisons'][f'plain_cool_{age}']
            m,n=[next(k for k,v in d['terms'].items() if v==coef) for coef in (-1,1)]
            x,y=[sum(past['by_task'][k]['clean']) for k in (m,n)]
        assert abs((y-x)/1024-d['pp'])<1.e-9
        print(f"|{age-1},000 → {age},000|{pct(x)}|{pct(y)}|{y-x:+d}|{d['pp']:+.3f}|{interval(d)}|")
    print()
    print('## 收尾前的开熵走势')
    print()
    seg=load('openSegments84p76o.json')
    assert seg['ends']=={'plain':84,'official':76} and seg['manifest']==z['manifest']
    rows={t['kind']:t for t in seg['results'] if t['method']=='plain' and t['end']==84}
    span=rows['delta_mean']
    shift=rows['phase']
    slope=rows['ols']
    assert abs(shift['value']*16*1024-59)<1.e-6
    low,high=span['joint']
    lo,hi=slope['joint']
    print(f"第 77,000–84,000 轮的八点均值比第 69,000–76,000 轮高 {span['value']:.3f} 个百分点，95% 同时区间 [{low:+.3f}, {high:+.3f}]。增量主要在两段交界附近。最近四点相对前四点只高 {shift['value']*4:.3f} 个百分点，八点拟合斜率为每千轮 {slope['value']:+.4f} 个百分点，同时区间 [{lo:+.4f}, {hi:+.4f}]。")
    print()
    print('这次暂停开熵主线是为了把算力优先用于分裂实验。短期增幅变小，仍有继续提升的可能。区间沿用[收尾时已完成的时段](openSegments84p76o.json)，共覆盖 16 项。')
    print()
    print('## 如何解释')
    print()
    u,v=[d['model'] for d in (old,close)]
    print(f"收尾段沿用第 84,000 轮的策略、价值网络、优化器、归一化和初态风险表。两卡重新初始化仿真，共增加 262,144,000 步和 20,000 次优化器更新。随机动作测试保持 15 秒时限和 0.9 限幅。七个关节的动作标准差均值从 {u['arm_std']:.4f} 到 {v['arm_std']:.4f}，夹爪从 {u['gripper_std']:.4f} 到 {v['gripper_std']:.4f}。")
    print()
    print('随时间发生的变化包含关熵、额外训练及模拟器重启。本次没有同起点、同增量的开熵对照，不能把差值全部归于熵项，也不能据此推断继续开熵的上限。该点不进入[开熵滑动平均](TRAINING_HISTORY_CN.md)。')
    print()
    print('[训练核对](SearchGrowplainS80U1000.json) · [配对汇总](plateau85.json) · [历史收尾](durationplain69.json) · [复算代码](plateau_report.py)')


if __name__=='__main__':
    show(Path(sys.argv[1]))
