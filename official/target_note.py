"""Render a separate, pre-specified comparison of the action teacher with the reference policy."""
from pathlib import Path
import json,sys
import numpy as np
from fixed_five import TASKS,STAMP,SEEDS
from target_panel import LOCK,WRAP,PINS,HISTORY,BASE,digest,GOAL,previous
from target_stats import ORDER,PAIRS,NAMES,AMPS,SEED

LABEL=('原策略','旧两倍','直接目标')
TASK=('大齿轮','16 毫米方销','12 毫米方销','8 毫米圆杆','RJ45')


def check(root,r):
    assert r['protocol']==digest(root/'AIM_TARGET_CN.md')==LOCK
    assert r['wrapper']==WRAP and r['operator']==PINS and r['previous_wrapper']==previous.WRAP
    assert r['age']==72000 and r['actor']==BASE and r['trials']==102400
    assert r['manifest']==STAMP and r['slots']==37530 and tuple(r['tasks'])==TASKS
    assert r['amplitudes']==AMPS and r['episode_bound']=={ORDER[1]:1.,GOAL:None}
    assert r['previous_file']==HISTORY==digest(root/'steerFive90.json')
    assert all(digest(root/k)==v for k,v in {**PINS,**r['files']}.items())
    old=json.loads((root/'steerFive90.json').read_bytes())
    previous.verify(old)
    assert old['native_sd']==r['native_sd'] and old['charges'][ORDER[1]]==r['charges'][ORDER[1]]
    assert tuple(r['order'])==ORDER and set(r['totals'])==set(ORDER)
    assert tuple(x['seed'] for x in r['records'])==SEEDS
    for ref,rec in zip(old['records'],r['records'],strict=True):
        for k in ('seed','bank','slots','initial'):
            assert ref[k]==rec[k]
        for k in ORDER[:2]:
            assert old['totals'][k]==r['totals'][k]
            assert rec['models'][k]==ref['models'][k] and rec['logs'][k]==ref['logs'][k]
        assert rec['logs'][GOAL]['gpu']==rec['logs'][ORDER[1]]['gpu']
        for k in ORDER:
            t=rec['models'][k]
            assert t['sha']==BASE and sum(t['by_task'])==t['success']
            assert np.all(np.sum([t[v] for v in ('by_task','safety','timeout')],0)==4096)
    for k in ORDER:
        t=r['totals'][k]
        assert t['success']==sum(t['by_task']) and abs(t['macro']-t['success']/102400)<1.e-12
        for v in ('by_task','safety','timeout'):
            assert t[v]==np.sum([q['models'][k][v] for q in r['records']],0).tolist()
    d=r['stats']
    assert tuple(d['order'])==ORDER and d['seed']==SEED and d['family']==2 and d['draws']==5000
    assert tuple(d['items'])==NAMES and d['primary']==NAMES[0]
    assert d['passed']==(d['items']['goal_base']['direction']=='positive')
    assert d['better_than_budget']==(d['items']['goal_two']['direction']=='positive')
    for k,(a,b) in zip(NAMES,PAIRS,strict=True):
        x=d['items'][k]
        assert x['net']==x['gained']-x['lost']==-x['safety']-x['timeout']
        assert np.isclose(x['net']/1024.,x['pp'])
        table=np.asarray(x['reference_to_variant'])
        assert table.shape==(5,3,3) and (table>=0).all()
        for i,j in enumerate(('by_task','safety','timeout')):
            assert table[:,i,:].sum(1).tolist()==r['totals'][ORDER[b]][j]
            assert table[:,:,i].sum(1).tolist()==r['totals'][ORDER[a]][j]
        if x['joint'] is not None:
            np.testing.assert_allclose(x['joint'],x['pp']+np.array([-1,1])*d['critical']*x['se'])
            assert x['direction']==('positive' if x['joint'][0]>0 else 'negative' if x['joint'][1]<0 else 'unresolved')
        else:
            assert x['direction']=='undefined'
    h=d['items']['goal_two']
    groups=r['groups']
    assert [g['steps'] for g in groups]==[[0,0],[1,32],[33,64],[65,128],[129,350]]
    assert sum(g['n'] for g in groups)==102400 and len(r['by_batch'])==40
    np.testing.assert_array_equal(np.sum([g['table'] for g in groups],0),np.sum(h['reference_to_variant'],0))
    for g in groups:
        m=np.asarray(g['table'])
        assert m.sum()==g['n'] and m[1:,0].sum()==g['gained'] and m[0,1:].sum()==g['lost']
        assert g['net']==g['gained']-g['lost'] and np.isclose(g['net']/1024.,g['pp'])
    a=r['charges'][GOAL]
    assert sum(t['saturated'] for t in r['by_batch'])==a['saturated']
    assert sum(t['old'] for t in r['by_batch'])==r['charges'][ORDER[1]]['saturated']
    assert sum(t['shortened'] for t in r['by_batch'])==a['shortened']==102400-groups[0]['n']


def run(root):
    r=json.loads((root/'targetFive93.json').read_bytes())
    check(root,r)
    d=r['stats']
    items=d['items']
    base,m=[items[k] for k in NAMES]
    total=[r['totals'][k] for k in ORDER]
    p,q=total[1:]
    def rate(x):
        return f"{x['macro']:.4%}"
    def ci(x):
        return '[{:+.4f}, {:+.4f}]'.format(*x['joint']) if x['joint'] is not None else '不可估'
    def verdict(x):
        return {'positive':'领先','negative':'落后','unresolved':'差别未分清','undefined':'区间不可估'}[x['direction']]
    print('# 直接执行全维反馈目标，能否提高五库成功率？')
    print()
    print(f"**相对原策略，直接目标{verdict(base)}。** 维持 72,000 轮原噪声，成功率从 {rate(total[0])} 到 {rate(q)}，多出的成功局数为 {base['net']:+,}，差 {base['pp']:+.4f} 个百分点，两项同时 95% 区间 {ci(base)}。")
    print()
    print(f"相对[旧两倍](STEER_RESULT_CN.md)，直接目标{verdict(m)}，净差 {m['net']:+,} 局，区间 {ci(m)} 个百分点。两者同方向、同幅度，只在整局额度不足时处理不同。")
    print()
    print('## 同一测试条件下的结果')
    print()
    print('每种策略 102,400 局，五库各 20,480 局，每任务也各 20,480 局。安全异常优先。只比较限时内的干净成功，不奖励提早完成。')
    print()
    print('| 均值修正 | 成功率 | 成功 | 安全失败 | 纯超时 |')
    print('|---|---:|---:|---:|---:|')
    for k,v in zip(LABEL,total,strict=True):
        print(f"| {k} | {rate(v)} | {v['success']:,} | {sum(v['safety']):,} | {sum(v['timeout']):,} |")
    print()
    print('| 比较 | 转为成功 | 丢失成功 | 净增局数 | 差，百分点 | 同时 95% 区间 |')
    print('|---|---:|---:|---:|---:|---:|')
    for key,(left,right) in zip(NAMES,PAIRS,strict=True):
        x=items[key]
        assert (x['left'],x['right'])==(ORDER[left],ORDER[right])
        assert total[left]['success']-total[right]['success']==x['net']==sum(x['by_task'])==sum(x['by_bank'])
        print(f"| {LABEL[left]}减{LABEL[right]} | {x['gained']} | {x['lost']} | {x['net']:+d} | {x['pp']:+.4f} | {ci(x)} |")
    print()
    print('## 直接目标相对原策略的逐任务变化')
    print()
    print('| 任务 | 原策略 | 直接目标 | 成功净增 | 安全失败变化 | 纯超时变化 |')
    print('|---|---:|---:|---:|---:|---:|')
    for j,k in enumerate(TASK):
        u,v=[x['by_task'][j]/20480 for x in (total[0],q)]
        delta=[q[n][j]-total[0][n][j] for n in ('by_task','safety','timeout')]
        assert sum(delta)==0 and delta[0]==base['by_task'][j]
        print(f"| {k} | {u:.3%} | {v:.3%} | {delta[0]:+d} | {delta[1]:+d} | {delta[2]:+d} |")
    print()
    print('直接目标相对原策略的五库成功局数变化依次为 '+'、'.join(f'{v:+d}' for v in base['by_bank'])+'。')
    print()
    print('## 从旧两倍到直接目标的逐局变化')
    print()
    print('| 任务 | 旧两倍 | 直接目标 | 成功净增 | 安全失败变化 | 纯超时变化 |')
    print('|---|---:|---:|---:|---:|---:|')
    for j,k in enumerate(TASK):
        u,v=[x['by_task'][j]/20480 for x in (p,q)]
        change=[q[n][j]-p[n][j] for n in ('by_task','safety','timeout')]
        assert sum(change)==0 and change[0]==m['by_task'][j]
        print(f"| {k} | {u:.3%} | {v:.3%} | {change[0]:+d} | {change[1]:+d} | {change[2]:+d} |")
    print()
    print('## 旧额度在何时开始限制建议？')
    print()
    a=r['charges'][GOAL]
    paired=sum(u['old']==u['saturated'] for u in r['by_batch'])
    old=r['charges'][ORDER[1]]
    print(f"旧两倍有 {old['saturated']:,} 局达到整局上限。沿直接目标的轨迹，有 {a['saturated']:,} 局达到相同额度，其中 {a['shortened']:,} 局会因旧额度不足而缩短一次或更多建议。40 批中有 {paired} 批两边触顶数相同。恰好用完额度并不一定会缩短建议。")
    print()
    print('| 新轨迹上首次需缩短的步号 | 局数 | 转为成功 | 丢失成功 | 净差 | 占全体，百分点 |')
    print('|---|---:|---:|---:|---:|---:|')
    for g in r['groups']:
        when='从未' if g['steps']==[0,0] else '–'.join(map(str,g['steps']))
        print(f"| {when} | {g['n']:,} | {g['gained']} | {g['lost']} | {g['net']:+d} | {g['pp']:+.4f} |")
    print()
    print('各行都以全部 102,400 局为分母，能加回直接目标减旧两倍。首次缩短的步号沿新轨迹计算。旧记录没有每局触顶时间，相同模型、初态和随机流下，数值误差、并行仿真和其他道的重置仍可能引起轨迹分歧。因此不能把某一行的净差直接归因于额度。')
    print()
    print(f"直接目标每步的最大位移为 {a['peak']**.5:.4f}，整局位移平方和平均 {4*a['mean']:.4f}，最高 {4*a['limit']:.4f}。单位为原标准差。两组在第 350 步后都停止修正。")
    print()
    print('## 解释范围')
    print()
    print(f"两项比较按五库五任务分 25 层，同层内按开局槽配对重抽 5,000 次，种子 {SEED}，临界倍数 {d['critical']:.6f}。区间只含测试开局的抽样波动。已知两份参照成绩，重复使用五库。")
    print()
    print('本次用额外的冻结网络逐步修正均值，直接试验全维正目标在起点噪声下的效果。实际训练同时受 PPO 更新、投影与噪声变化影响。推理结果不能代替训练成绩，也不能给出训练表现上限。')
    print()
    print('[预设比较](AIM_TARGET_CN.md) · [数据](targetFive93.json) · [逐局核对](target_panel.py) · [训练设计](AIM_TRAIN_CN.md)')


if __name__=='__main__':
    run(Path(sys.argv[1]))
