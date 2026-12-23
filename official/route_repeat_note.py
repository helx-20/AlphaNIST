"""Render a same-card diagnostic in a separate file, without reopening threshold selection."""
import json
from pathlib import Path
import sys

from replica_choice import check
from route_report import interval, NAMES
from state_risk import digest


def render(folder,name):
    choice=folder/'replicaChoice63.json'
    assert check(json.loads(choice.read_bytes()))+'59'==name
    f=folder/('routeRepeat64-'+name+'.json')
    lock=folder/('routeLock64-'+name+'.json')
    origin=json.loads(lock.read_bytes())
    data=json.loads(f.read_bytes())
    assert data['name']==name and data['choice']==digest(choice) and data['lock']==digest(lock)
    assert data['level']==origin['interior']['step']['level']
    assert data['panels'][:2]==[origin['confirm'][x] for x in ('old','step')]
    comp=data['comparison']
    assert comp['order']==['old','step','repeat_old','repeat_step'] and comp['reps']==5000
    assert abs(comp['first']['pp']+comp['second']['pp']-2*comp['average']['pp'])<1.e-9
    print(f'# 同卡重复验证 · {NAMES[name]}\n')
    print(f"逐步阈值固定为 {data['level']:.9g}。只在后两张复核表上各重复一次全旧和逐步路由，"
          '两次使用相同初态、卡号和随机种子。复测只评估波动，不修改入选方法、阈值或五库结果。\n')
    print('| 执行 | 全旧成功 / 有效局 | 逐步成功 / 有效局 | 全旧成功率 | 逐步成功率 | 逐步相对全旧，百分点 | 配对 95% 区间 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    def count(a):
        return f"{a['success']:,} / {a['total']:,}"
    for k,label,idx in [('first','原始',0),('second','重复',2)]:
        a,b=data['panels'][idx:idx+2]
        d=comp[k]
        print(f"| {label} | {count(a)} | {count(b)} | {a['macro']:.3%} | {b['macro']:.3%} | "
              f"{d['pp']:+.3f} | {interval(d['interval'])} |")
    d=comp['average']
    print(f"\n两次等权平均后，逐步相对全旧为 {d['pp']:+.3f} 个百分点，95% 区间 {interval(d['interval'])}。"
          f"按验证表、任务和初态槽配对重抽 5,000 次，共 {comp['slots']:,} 个槽。"
          '同一槽的重复执行一起抽取。该区间以训练好的模型为条件，无法衡量训练波动。\n')
    print('## 同一策略重跑时，哪些局改变了结局\n')
    print('| 规则 | 对齐局 | 失败转成功 | 成功转失败 | 结局类别变化 | 长度变化 |')
    print('|---|---:|---:|---:|---:|---:|')
    rows=data['records']
    for k,label in [('old','全旧'),('step','逐步')]:
        changes=[sum(r[k][q] for r in rows) for q in ('common','gain','loss','category','length')]
        assert changes[1]+changes[2]<=changes[3]<=changes[0]
        print('| '+label+' | '+' | '.join(f'{x:,}' for x in changes)+' |')
    traces=[t for r in rows for t in r['early']]
    assert len(rows)==2 and len(traces)==16
    def total(key,t):
        return sum(z['frames'][t][key] for z in traces)
    print('\n结局类别分为成功、安全失败和纯超时。后两类互换会改变类别，但不会改变成败。\n')
    print('## 重复执行时首两步的差异\n')
    print(f"在重复的全旧与逐步路由之间，共检查 {sum(z['actions'] for z in traces):,} 次整批动作采样，"
          f"其中 {sum(z['rng_equal'] for z in traces):,} 次采样前后的 CUDA 随机数状态分别一致。"
          f"首步中，两边都使用旧策略且观测逐位相同的 {total('stable',0):,} 局里，"
          f"动作完全相同的有 {total('stable_action',0):,} 局。")
    print(f"\n首步输入相同、都用旧策略、动作相同、第二步都仍在执行的 {total('old_identical_first',1):,} 局里，"
          f"第二步有 {total('after_same_first_diff_input',1):,} 局输入出现逐位差异。"
          f"策略观测变化 {total('after_same_first_diff_policy',1):,} 局，"
          f"点云变化 {total('after_same_first_diff_perception',1):,} 局，两类可以重叠。"
          '逐位差异本身不衡量误差大小，也不能把所有分化归因于切换。')
    print(f"\n[复测记录]({f.name}) · [逐步核验](route_repeat.py) · [入选规则]({lock.name})")


if __name__=='__main__':
    render(Path(sys.argv[1]),sys.argv[2])
