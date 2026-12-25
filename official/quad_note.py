"""Render the GP72 doubled-sample comparison and recheck the registered metrics."""
from pathlib import Path
import sys,json
import numpy as np
from quad_report import ARMS,AGES,STAT,LINEAR,label,check_sources,same,verify,STAMP,quad

TITLE={'plain':'双卡','quad':'四卡'}
TASKS=('大齿轮','16 毫米插销','12 毫米插销','8 毫米插杆','RJ45')
PAIR='quad_minus_plain'


def load(root,file):
    return json.loads((root/file).read_bytes())


def verify_one(root,d,ages):
    verify(d)
    assert d['ages']==list(ages) and d['arms']==list(ARMS)
    assert d['manifest']==STAMP and d['slots']==37530 and d['trials']==102400
    check_sources(d['training'],ARMS,ages)
    for a in ages:
        f=f'steady76plain{a}.json'
        same(d,load(root,f),[label('plain',a)])
        assert d['control_reports'][f]==quad.digest(root/f)
        p,q=[d['totals'][label(m,a)] for m in ARMS]
        for m,r in zip(ARMS,(p,q),strict=True):
            assert r['sha']==d['training'][label(m,a)]['sha']
            assert r['success']==sum(r['by_task'])==102400-sum(r['safety'])-sum(r['timeout'])
        pair=d['pairs'][PAIR][str(a)]
        for k in ('clean','safety','timeout','by100'):
            v=pair[k]
            assert v['net']==v['increases']-v['decreases']==sum(v['by_bank'])==sum(v['by_task'])
            if k=='by100':
                def fast(m):
                    z=label(m,a)
                    return np.stack([r['models'][z]['completed_by']['100'] for r in d['records']])
                early=fast('plain')
                assert early.sum()==load(root,f)['counts'][label('plain',a)]['by100']
                change=fast('quad')-early
                assert v['by_task']==change.sum(0).tolist() and v['by_bank']==change.sum(1).tolist()
            else:
                field='by_task' if k=='clean' else k
                assert np.subtract(q[field],p[field]).tolist()==v['by_task']
        assert sum(pair[k]['net'] for k in ('clean','safety','timeout'))==0


def joint(root,points):
    d=load(root,'quadJoint76.json')
    verify_one(root,d,AGES)
    for a in AGES:
        f=f'renewquad{a}.json'
        assert d['point_reports'][f]==quad.digest(root/f)
        same(d,points[a],[label(m,a) for m in ARMS])
        for m in ARMS:
            k=label(m,a)
            assert d['training'][k]==points[a]['training'][k]
        assert d['pairs'][PAIR][str(a)]==points[a]['pairs'][PAIR][str(a)]
    z=d['simultaneous']
    assert z['labels']==list(STAT) and z['replicates']==5000 and z['family']==7 and z['multiplier']>0
    s=z['stats']
    task=np.array([d['pairs'][PAIR][str(a)]['clean']['by_task'] for a in AGES])/204.8
    expected=LINEAR@task
    for i,k in enumerate(STAT):
        r=s[k]
        np.testing.assert_allclose(r['by_task'],expected[i],atol=2e-10,rtol=0)
        np.testing.assert_allclose(r['pp'],expected[i].mean(),atol=2e-10,rtol=0)
        assert r['se']>0 and r['single'][0]<=r['single'][1]
        np.testing.assert_allclose(r['joint'],r['pp']+np.array([-1,1])*r['se']*z['multiplier'],atol=2e-10,rtol=0)
    for k in ('pp','single','joint','se','by_task'):
        np.testing.assert_allclose(s['endpoint_per_thousand'][k],np.asarray(s['76'][k])/4)
    assert z['positive_all']==all(s[k]['joint'][0]>0 for k in STAT[-3:])
    assert z['positive_average']==(s['average']['single'][0]>0)
    return z


def fmt(x):
    return f'[{x[0]:+.4f}, {x[1]:+.4f}]'


def result(z):
    s=z['stats']
    p=s['average']
    print(f"四点平均差为 **{p['pp']:+.4f} 个百分点**，单项 95% 区间 {fmt(p['single'])}。")
    if z['positive_all']:
        print('平均差、过起点斜率差和后半段的扩大幅度都通过了同时区间，这一次训练有加速迹象。')
    elif z['positive_average']:
        print('四卡在这次训练的四点平均上领先，尚未同时满足三个加速条件。')
    elif p['single'][1]<0:
        print('这次训练四卡的四点均值更低。')
    else:
        print('四点平均差的区间包含零。没有检出这段训练平均领先或加速。')
    print('\n| 四卡减双卡 | 估计 | 单项 95% 区间 | 同时 95% 区间 |')
    print('|---|---:|---:|---:|')
    labels=[f'{a},000 轮' for a in AGES]+['四点平均','过共同起点的斜率','后两点减前两点','终点差除以四']
    for title,k in zip(labels,(*STAT,'endpoint_per_thousand'),strict=True):
        q=s[k]
        print(f"| {title} | {q['pp']:+.4f} | {fmt(q['single'])} | {fmt(q['joint'])} |")
    print('\n单点和均值差用百分点表示，斜率和终点差除以四用百分点每千轮表示。共同起点的斜率差为 ∑jΔⱼ/30，恒定的正差也能使该值为正。最后一行由第 76,000 轮差值线性换算。')
    print('\n四点沿用同一批测试位置，按表、任务分层，配对重抽 37,530 个初态槽 5,000 次。七项同时区间按各项重抽标准误缩放后，取绝对偏差最大值的 95% 分位数。平均领先使用预设的单项区间，加速还要求均值差、斜率差及后半段扩大量的同时区间下界都为正。')

def timing(root,d):
    runs=load(root,'quadRates4000.json')
    print('\n## 用时和学习率\n')
    print('采样与学习按各轮日志相加，总用时取各进程中的最大值，单位为分钟。学习率使用每轮完成第 20 次优化后的值。')
    print('\n| 组别 | 仿真步数 | 采样 | 学习与刷新 | 总用时 | 卡时 | 完成局数 | 原始失败 | 每万步失败数 | 轮末学习率均值 | 接近下限的轮数 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for j,m in enumerate(ARMS):
        r=runs[m]
        clock,t,e=r['clock'],r['total'],r['end_rates']['all']
        assert r['workers']==2*(j+1) and r['updates']==e['n']==4000 and r['proof']==clock['proof']
        assert r['model']['sha']==clock['model']['sha']==d['totals'][label(m,76)]['sha']
        assert t['steps']==r['workers']*4096*32*4000
        assert len(clock['training'])==r['workers']
        print(f"| {TITLE[m]} | {t['steps']:,} | {clock['collect']/60:.2f} | {clock['learn']/60:.2f} | {max(clock['training'])/60:.2f} | {sum(clock['training'])/3600:.2f} | {t['completed']:,} | {t['failed']:,} | {t['failed']*10000/t['steps']:.3f} | {e['mean']:.5g} | {e['near_floor']:,} |")
    assert runs['plain']['clock']==load(root,'renewTime76.json')['plain']
    base,more=runs['plain'],runs['quad']
    wall=max(more['clock']['training'])/max(base['clock']['training'])-1
    cost=sum(more['clock']['training'])/sum(base['clock']['training'])
    lr=more['end_rates']['all']['mean']/base['end_rates']['all']['mean']-1
    print(f'\n卡时为各进程训练秒数相加后折合的小时数。四卡总用时相对双卡变化 {wall:+.1%}，卡时为双卡的 {cost:.2f} 倍。轮末学习率均值变化 {lr:+.1%}，该比例无法代表累计更新幅度。')
    q=runs['quad']['trace']
    assert q==d['training'][label('quad',76)]['quad'] and q['inner']==80000
    print('\n学习率不高于 1.0001×10⁻⁵ 计为接近下限。双卡仅保留每轮末值，不能从末值还原轮内 KL 或学习率。两次训练在同一机器的不同时段运行。')
    print(f"\n四卡 80,000 次小批次优化中，合并后的 KL 中位数为 {q['kl_quantiles'][1]:.5g}，超过 0.02 的有 {q['above']:,} 次，在 0 和 0.005 之间的有 {q['low']:,} 次。学习率实际调高 {q['raised']:,} 次，调低 {q['lowered']:,} 次。")
    print('\n[学习率和用时](quadRates4000.json) · [计时复算](quad_cost.py) · [整段训练记录摘要](QuadGrowplainS74U4000.json)')


def render(root,last):
    assert last in AGES
    points={}
    for a in range(73,last+1):
        d=load(root,f'renewquad{a}.json')
        verify_one(root,d,(a,))
        points[a]=d
    start=load(root,'steady76plain73.json')
    r=start['training']['r73plain72']
    assert r['sha']=='ca3791cc5c99c418b90de1cbdbc31dbf0edd687ebb518340951896cc274bbef0'
    val=start['counts']['r73plain72']['clean']
    print('# 每轮增加一倍样本对续训的影响\n')
    print(f"从同一个 72,000 轮模型出发，起点成功率 {val/1024:.3f}%。两组均按风险重采样开局，不分裂，保持原二值奖励和熵系数 0.006。每轮同样做 20 次优化，四卡的全局小批次从 65,536 个样本增加到 131,072 个。**四卡每轮消耗双倍仿真步数**，只用于检验增加数据的影响。\n")
    if last==76:
        result(joint(root,points))
        timing(root,points[76])
    else:
        print(f'两组均已测到第 {last},000 轮，待四个点齐全后计算平均差与斜率。')
    print('\n## 同样训练轮数下的测试成绩\n')
    print('每点在固定五库测试 102,400 局，五任务等权。两组按相同卡序评测，逐表为 0、0、1、0、1。各自采样动作，评测限幅 0.9，时限 15 秒。')
    print('\n| 轮次 | 组别 | 成功 | 平均成功率 | 安全失败 | 纯超时 |')
    print('|---:|---|---:|---:|---:|---:|')
    for a,d in points.items():
        for m in ARMS:
            r=d['totals'][label(m,a)]
            print(f"| {a},000 | [{TITLE[m]}](renewquad{a}.json) | {r['success']:,} | {r['success']/1024:.3f}% | {sum(r['safety']):,} | {sum(r['timeout']):,} |")
    print('\n## 四卡减双卡的局数\n')
    print('| 轮次 | 总成功差 | '+' | '.join(TASKS)+' | 安全失败 | 纯超时 | 百步内完成 |')
    print('|---:|'+'---:|'*9)
    for a,d in points.items():
        v=d['pairs'][PAIR][str(a)]
        ns=[v['clean']['net'],*v['clean']['by_task'],*[v[k]['net'] for k in ('safety','timeout','by100')]]
        print(f'| {a},000 | '+' | '.join(f'{n:+,}' for n in ns)+' |')
    print('\n训练期间每 2,000 轮都只用前两个进程的轨迹更新初态风险。四卡增加了策略和价值学习样本，也影响了观测归一化、学习率及后续开局。每组只训了一次，区间只反映测试初态差异。此对照无法单独确认梯度方差的作用。')
    print('\n模型按写入时的更新次数计。为排除跨检查点的求解器错误，训练日志要等在跑回合结束后才封存。例如 73,000 轮模型完成了 1,000 次策略更新，验证日志包括其后 10 次更新。两种范围在[读取程序](quad_source.py)中分别复核。')
    links='[预定方案](QUAD_DESIGN_CN.md) · [配对计算](quad_report.py) · [复算测试](test_quad_report.py)'
    if last==76:
        links+=' · [联合区间](quadJoint76.json)'
    print('\n'+links)


if __name__=='__main__':
    render(Path(sys.argv[1]),int(sys.argv[2]))
