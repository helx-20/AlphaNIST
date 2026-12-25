"""Render the planned training comparison. Point reports never trigger early stopping."""
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import numpy as np

from fixed_five import verify
from sprint_gate import choice,decision
from sprint_panel import AGES,ARMS,label,points,validate,reference,PRIOR
from sprint_stats import FULL,design,labels
from sprint_noise_report import BASE,ID,NATIVE,MULT,PRIOR as NOISE_BASE

NAMES={'plain':'不分裂','price':'旧净分','sprint':'新版','head':'学习比值','duration':'时长校正'}
HEADS=['大齿轮','16 mm 销','12 mm 销','8 mm 杆','RJ45']
CORE='sprint_plain'


def read(folder,name,expected=None):
    assert Path(name).name==name
    raw=(folder/name).read_bytes()
    if expected:
        assert sha256(raw).hexdigest()==expected
    return json.loads(raw)


def match(row,x,y):
    assert set(row)=={'clean','safety','timeout','by100'}
    for col,r in row.items():
        assert r['increases']-r['decreases']==r['net']==sum(r['by_task'])==sum(r['by_bank'])
        assert len(r['by_task'])==len(r['by_bank'])==5
        assert min(r['increases'],r['decreases'])>=0 and r['increases']+r['decreases']<=102400
        if col=='by100':
            continue
        key='by_task' if col=='clean' else col
        assert r['by_task']==[a-b for a,b in zip(x[key],y[key],strict=True)]
        assert r['increases']<=min(sum(x[key]),102400-sum(y[key]))
        assert r['decreases']<=min(sum(y[key]),102400-sum(x[key]))
    for part in ('net','by_task','by_bank'):
        assert not np.any(sum(np.asarray(row[n][part]) for n in ('clean','safety','timeout')))


def check_grid(pair,first,last,u,v):
    # Marginals determine every net count. Paired wins require lane-level data;
    # reject any values outside the Frechet bounds for these 25 cells.
    def matrix(records,name,key):
        models=[row['models'][name] for row in records]
        if key=='by100':
            x=np.asarray([r['completed_by']['100'] for r in models])
            assert (x<=np.asarray([r['by_task'] for r in models])).all()
        else:
            x=np.asarray([r[key] for r in models])
        assert x.shape==(5,5) and x.dtype.kind in 'iu' and x.min()>=0 and x.max()<=4096
        return x.astype(np.int64)
    assert [x['seed'] for x in first]==[x['seed'] for x in last]
    for col,c in [('clean','by_task'),('safety','safety'),('timeout','timeout'),('by100','by100')]:
        x,y=matrix(first,u,c),matrix(last,v,c)
        r=pair[col]
        assert r['by_bank']==(x-y).sum(1).tolist()
        assert r['by_task']==(x-y).sum(0).tolist()
        assert np.maximum(x-y,0).sum()<=r['increases']<=np.minimum(x,4096-y).sum()
        assert np.maximum(y-x,0).sum()<=r['decreases']<=np.minimum(y,4096-x).sum()


def check_estimate(r,pp,z,key):
    assert abs(r['pp']-pp)<1.e-9 and math.isfinite(r['se']) and r['se']>=0.
    if r['se']<=1.e-11:
        assert r[key] is None
        return None
    assert z>0 and math.isfinite(z)
    np.testing.assert_allclose(r[key],[pp-z*r['se'],pp+z*r['se']],atol=1.e-9,rtol=0)
    return r[key][0]>0


def check_stats(stats,pairs):
    assert (stats['family'],stats['seed'],stats['draws'])==(47,7341,5000)
    done=[]
    for left,right,m in FULL:
        code=left+'_'+right
        nums=[pairs[code][str(a)]['clean']['net']/1024 for a in AGES[:m]]
        est=design(m)@np.asarray(nums)
        flags={}
        for name,v in zip(labels(m),est,strict=True):
            key=code+'_'+name
            done.append(key)
            positive=check_estimate(stats['items'][key],v,stats['critical'],'simultaneous')
            if not name.isdigit():
                flags[name]=positive
        flags['accelerating']=all(flags.values()) if None not in flags.values() else None
        assert flags==stats['decisions'][code]
    assert set(done)==set(stats['items']) and len(done)==47
    assert set(stats['undefined'])=={k for k in done if stats['items'][k]['simultaneous'] is None}


def check_panel(folder,r,ages,cfg,gate):
    verify(r)
    assert r['ages']==list(ages) and r['start']==72000 and r['machine']=='original'
    assert r['gate']==gate and r['settings']==cfg and r['files']['sprintPrecision76.json']==PRIOR
    assert r['order']==[label(m,a) for m,a in points(ages)]
    validate(r['training'],ages,cfg,gate,r['parents'])
    for m,a in points(ages):
        k=label(m,a)
        assert r['totals'][k]['sha']==r['training'][k]['sha']
        assert [item['logs'][k]['gpu'] for item in r['records']]==[0,0,1,0,1]
        if m=='sprint' and len(ages)==1:
            continue
        name=reference(m,a).name
        past=read(folder,name,r['files'][name])
        assert r['totals'][k]==past['totals'][k]
        for x,y in zip(r['records'],past['records'],strict=True):
            assert all(x[u][k]==y[u][k] for u in ('models','logs'))
    for left,right,n in FULL:
        if len(ages)==1 and left not in ARMS:
            continue
        key=left+'_'+right
        for a in ages:
            if a<=72+n:
                p=r['pairs'][key][str(a)]
                u,v=[label(m,a) for m in (left,right)]
                match(p,r['totals'][u],r['totals'][v])
                check_grid(p,r['records'],r['records'],u,v)
    if ages==AGES:
        check_stats(r['stats'],r['pairs'])
    else:
        assert 'stats' not in r


def check_noise(folder,s,point,gate):
    verify(s)
    assert s['gate']==gate and s['multiplier']==MULT==.6 and s['order']==[NATIVE,ID]
    assert s['totals'][NATIVE]==point['totals'][NATIVE]
    f='sprintPoint80.json'
    assert read(folder,f,s['files'][f])==point
    assert s['files']['doseResult76.json']==NOISE_BASE
    dose=read(folder,'doseResult76.json',NOISE_BASE)
    assert verify(dose)==verify(s)
    scale=read(folder,'sprintScale80.json',s['files']['sprintScale80.json'])
    assert scale['sha']==s['totals'][ID]['sha'] and scale['source']==s['totals'][NATIVE]['sha']
    z=s['stats']
    assert (z['family'],z['draws'],z['seed'])==(2,5000,7341)
    for k,m in zip(BASE,('plain','price'),strict=True):
        r=z['rows'][m]
        assert s['comparison'][k]==dose['totals'][k]
        match(r['counts'],s['totals'][ID],s['comparison'][k])
        check_grid(r['counts'],s['records'],dose['records'],ID,k)
        check_estimate(r,r['counts']['clean']['net']/1024,z['critical'],'joint')


def load(folder,last,mode):
    assert last in AGES and mode in ('points','full','scale') and (mode=='points' or last==80)
    cfg=decision(folder)
    assert cfg['train'] and all(cfg[k]==v for k,v in choice(cfg['source'],cfg['frozen']).items())
    f=folder/'sprintGate76.json'
    assert read(folder,f.name)==cfg
    gate=sha256(f.read_bytes()).hexdigest()
    rows={}
    for a in range(73,last+1):
        r=read(folder,reference('sprint',a).name)
        check_panel(folder,r,(a,),cfg,gate)
        if a>76:
            assert r['parents']=={m:rows[76]['totals'][label(m,76)]['sha'] for m in ARMS}
        rows[a]=r
    full=scale=None
    if mode!='points':
        full=read(folder,'sprintFull80.json')
        check_panel(folder,full,AGES,cfg,gate)
        for a,t in rows.items():
            for k,p in t['pairs'].items():
                assert p[str(a)]==full['pairs'][k][str(a)]
    if mode=='scale':
        scale=read(folder,'sprintNoise80.json')
        check_noise(folder,scale,rows[80],gate)
    return cfg,rows,full,scale


def fmt(r,key='simultaneous'):
    t=r[key]
    gap='未判定' if t is None else f'[{t[0]:+.4f}, {t[1]:+.4f}]'
    return f"{r['pp']:+.4f} {gap}"


def describe(z):
    if z['accelerating'] is None:
        return '有退化项，暂不判定'
    if z['accelerating']:
        return '达到本次加速条件'
    if z['mean']:
        return '平均领先，未达到加速条件'
    return '未达到平均领先或加速条件'


def report(cfg,rows,full,scale):
    status='主评测完成' if full else f'已测 {len(rows)}/8 个点，暂不判定提速'
    if full:
        status=describe(full['stats']['decisions'][CORE])
    lines=['# 重训分裂头后，策略成功率是否涨得更快','',f'**新版相对不分裂，{status}。**','']
    if full:
        z=full['stats']['items']
        lines.extend([f"八点平均差为 {z[CORE+'_mean']['pp']:+.4f} 个百分点，斜率差为每千轮 {z[CORE+'_slope']['pp']:+.4f} 个百分点。后四点的差距相对前四点变化 {z[CORE+'_shift']['pp']:+.4f} 个百分点。",''])
    if full:
        lines.extend(['![三组逐千轮成功率及新版相对不分裂的同时区间](sprintCurve80.png)','','[两种插销与 RJ45](SPRINT_TASKS_CN.md) · [实际副本与用时](SPRINT_LEDGER_CN.md) · [失败开局](SPRINT_FAILURES_CN.md) · [时间换算](SPRINT_CLOCK_CN.md) · [早晚完成](SPRINT_TIMING_CN.md) · [作图程序](sprint_curve.py)',''])
    lines.extend([f"按[事前方案](SPRINT_CN.md)和[唯一一次选择](sprintGate76.json)，新版从第 {cfg['age']} 步起每 8 步检查一次，每卡每次最多借 {cfg['limit']} 道。旧净分从第 32 步起，每次最多 20 道。两者用相同的收益减步数成本公式。各自不超过当时可重置道数的一半，每局至多二分一次。三组都按风险重采开局。",'',
        '三组从第 72,000 轮同一策略、优化器和风险表出发，每 2,000 轮刷新开局风险，第 76,000 轮后从各自的检查点重启。原始二值奖励、熵系数 0.006。每千轮各用 262,144,000 个仿真步，含所有副本。每点用固定五库 102,400 局，五任务等权，15 秒，0.9 限幅。主表保留各模型训练出的动作标准差。','',
        '## 同轮成功率','',
        '| 千轮 | 不分裂 | 旧净分 | 新版 | 新版成功局 | 比不分裂 | 比旧净分 |',
        '|---:|---:|---:|---:|---:|---:|---:|'])
    for a,t in rows.items():
        rates=' | '.join(f"{t['totals'][label(m,a)]['macro']:.3%}" for m in ARMS)
        n=t['totals'][label('sprint',a)]['success']
        gaps=[t['pairs']['sprint_'+c][str(a)]['clean']['net'] for c in ('plain','price')]
        lines.append(f'| [{a}](sprintPoint{a}.json) | {rates} | {n:,} | {gaps[0]:+,} | {gaps[1]:+,} |')
    lines.extend(['','## 新版减不分裂，按局核对','',
        '赢指仅新版成功，输指仅不分裂成功。成功、安全失败、纯超时的净差相加为零。最后一列单独看 100 步内完成的局数。','',
        '| 千轮 | 赢 | 输 | 成功差 | 安全失败差 | 纯超时差 | 100 步内成功差 |','|---:|---:|---:|---:|---:|---:|---:|'])
    for a,t in rows.items():
        p=t['pairs'][CORE][str(a)]
        c=p['clean']
        net=' | '.join(f"{p[k]['net']:+,}" for k in ('clean','safety','timeout','by100'))
        lines.append(f"| {a} | {c['increases']:,} | {c['decreases']:,} | {net} |")
    lines.extend(['','分任务成功净差，每项 20,480 局。','','| 千轮 | '+' | '.join(HEADS)+' |','|---:|---:|---:|---:|---:|---:|'])
    for a,t in rows.items():
        v=t['pairs'][CORE][str(a)]['clean']['by_task']
        lines.append(f'| {a} | '+' | '.join(f'{i:+,}' for i in v)+' |')
    if full:
        stats=full['stats']
        lines.extend(['','## 同时比较五组差值','',
            '下表给出点估计和 47 项同时 95% 区间，单位为百分点，斜率按每千轮计。主比较在第一行。斜率含截距，排除共同起点。分段差是后半平均差减前半平均差。只有平均差、斜率差、分段差三个下界都大于零，才判为出现加速迹象。','',
            '| 左减右 | 点数 | 平均差 | 斜率差 | 分段差 | 判断 |','|---|---:|---|---|---|---|'])
        for x,y,n in FULL:
            key=x+'_'+y
            cells=' | '.join(fmt(stats['items'][key+'_'+m]) for m in ('mean','slope','shift'))
            lines.append(f"| {NAMES[x]}减{NAMES[y]} | {n} | {cells} | {describe(stats['decisions'][key])} |")
        lines.extend(['',f"按 37,530 个初态槽在任务内配对重抽 5,000 次，同槽所有局和所有轮次共用抽样。临界倍数 {stats['critical']:.5f}。[完整汇总](sprintFull80.json)保留每轮区间和复算所需的计数。",''])
    else:
        lines.extend(['','八个点测齐后统一计算同时区间。中间数据只作描述，保持原定预算。',''])
    if scale:
        totals={ID:scale['totals'][ID],**scale['comparison']}
        lines.extend(['## 第 80,000 轮，统一用六成推理噪声','',
            '仅把各模型八维动作标准差分别乘 0.6，保留均值网络和归一化。下表两项差值使用独立于主表的同时 95% 区间，正值表示新版领先。','',
            '| 模型 | 成功局 | 成功率 | 安全失败 | 纯超时 | 新版成功净差 | 差值与区间，百分点 |','|---|---:|---:|---:|---:|---:|---|'])
        for k,m in zip((ID,*BASE),('sprint','plain','price'),strict=True):
            r=totals[k]
            s=scale['stats']['rows'].get(m)
            value='— | —' if s is None else f"{s['counts']['clean']['net']:+,} | {fmt(s,'joint')}"
            lines.append(f"| {NAMES[m]} | {r['success']:,} | {r['macro']:.3%} | {sum(r['safety']):,} | {sum(r['timeout']):,} | {value} |")
        lines.extend(['','[降噪复核](sprintNoise80.json)只作诊断，不参与主判定。',''])
    lines.extend(['每组只训练一次。重复使用固定测试库，区间反映槽间波动，不涵盖重新训练的波动或先前按结果选择方法的影响。'])
    return '\n'.join(lines)


if __name__=='__main__':
    print(report(*load(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])))
