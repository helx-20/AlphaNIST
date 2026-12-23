"""Match the nominal check frequency to the actual branching counts on saved runs."""
import json
from pathlib import Path

from light_split import banner,schedule
from search_training import pair
from state_risk import digest


METHODS=('pulse','broad','mean','sparse','narrow')


def counters(t,lines):
    m=t['name']
    assert m in METHODS and t['arm']=='tree' and t['updates']==1000 and t['entropy']==0
    assert t['total']['steps']==262144000 and t['solver_faults']==0
    period,quota=schedule(m)
    assert [r['seed'] for r in t['ranks']]==[66,67]
    assert sorted(s for s in lines if s.startswith('LIGHT_TREE '))==[
        f'LIGHT_TREE {seed} {banner(period,quota)} {820000+seed}' for seed in (66,67)]
    rows=[r['forks'] for r in t['ranks']]
    copies=[r['copies'] for r in rows]
    cuts=[r['cuts'] for r in rows]
    assert [s for s in lines if s.startswith('JOINT_COUNTS ')]==[f'JOINT_COUNTS 32000 {copies} {cuts}']
    assert [s for s in lines if s.startswith('SPLIT_FINAL ')]==[f'SPLIT_FINAL 32000 {sum(copies)} {copies}']
    assert sum(z['prefix_copies'] for z in t['trace'])==sum(cuts)
    for r in rows:
        assert r['copies']==r['events']+2*r['four']==sum(r['drop_positions'])
        assert 0<r['repeated']<=r['events']-r['four']
        assert r['events']*quota<=r['eligible'] and 4*r['four']*quota<=r['eligible']
        if 'by_task' in r:
            parts=r['by_task']
            assert len(parts)==5
            for key in ('eligible','four','repeated','copies'):
                assert sum(q[key] for q in parts)==r[key]
            assert all(q['checks']==32000//period-1 for q in parts)
            assert sum(q['two']+q['four'] for q in parts)==r['events']
    keys=('eligible','events','four','repeated','copies','cuts')
    v={k:sum(row[k] for row in rows) for k in keys}
    return dict(**v,period=period,quota=quota,first=v['events']-v['repeated'],
                log=t['log'],model=t['model']['sha'])


def actual(root):
    folder=root/'transport50'/'review'
    def get(name):
        key='Search'+name.capitalize()+'S66U1000'
        p=folder/(key+'.json')
        v=json.loads(p.read_bytes())
        assert v['name']==name and v['stem']==key and v['log']==digest(p.with_suffix('.log'))
        return v,p
    base,_=get('ordinary')
    out={}
    for m in METHODS:
        v,p=get(m)
        pair(base,v)
        z=counters(v,p.with_suffix('.log').read_text().splitlines())
        out[m]=dict(**z,record=digest(p))
    assert len(set(v['model'] for v in out.values()))==5
    return out


def table(rows):
    out=['每个策略的训练预算为 262,144,000 个环境步。二分增加一份副本，四分增加三份。'
         '原路径首次入选后，其后代可能再次入选。','',
         '| 方法 | 间隔（步） | 每次名额 | 首次入选开局 | 后代再分裂 | 四分事件 | 新增副本 |',
         '|---|---:|---:|---:|---:|---:|---:|']
    for m in METHODS:
        v=rows[m]
        assert v['first']+v['repeated']+2*v['four']==v['copies']
        out.append(f"| {m} | {v['period']} | {100/v['quota']:g}% | {v['first']:,} | "
                   f"{v['repeated']:,} | {v['four']:,} | {v['copies']:,} |")
    out.append('')
    for a,b in (('pulse','broad'),('sparse','narrow')):
        x,y=rows[a],rows[b]
        assert x['period']*x['quota']==y['period']*y['quota']
        net=x['copies']-y['copies']
        out.append(f"{a} 和 {b} 的名义选择频率相同。{a} 实际{'多' if net>0 else '少'}产生 {abs(net):,} 份副本"
                   f"（{abs(net)/y['copies']:.2%}）。")
    out+=['分任务取整、符合条件的路径数及四分机会均会改变实际副本量，表中差异反映整套方案的变化。','']
    return out
