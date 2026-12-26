"""Reconcile all 48 cells before reporting the predeclared acceleration tests."""
from pathlib import Path
import sys,json
import numpy as np
from fixed_five import verify
from state_risk import digest
from opposed_full import PIN,KEY
from opposed_panel import LOCK,GATE,PRIOR,label,reference
from opposed_scale import metadata,STAGES
from opposed_stats import LEVELS,NEW,REF,AGES,METHODS,ORDER,RESULTS,contrast,NAMES,decisions
from probe_panel import KEY as OLD,FILES

TEXT={'sprint':'独立分裂','plain':'不分裂','opposed':'反向配对','native':'原噪声','scaled':'六成噪声'}


def check(a):
    assert tuple(map(tuple,a['order']))==ORDER and tuple(a['outcomes'])==RESULTS
    assert (a['draws'],a['seed'],a['strata'],a['checked'])==(5000,7341,25,22)
    c=np.asarray(a['counts'])
    assert c.shape==(3,5,48) and c.dtype.kind in 'iu'
    assert (c>=0).all() and (c.sum(0)==20480).all()
    points,_=contrast(c[0].sum(0)/1024.)
    rows=a['items']
    assert set(rows)==set(NAMES) and len(rows)==a['family']==44
    q=a['critical']
    assert (q is not None)==any(v['se']>1.e-11 for v in rows.values())
    assert q is None or (np.isfinite(q) and q>0)
    for k,v in rows.items():
        se,x=v['se'],v['pp']
        assert np.isfinite(se) and se>=0 and np.isfinite(x)
        np.testing.assert_allclose(x,points[k],atol=1.e-10,rtol=0)
        if se<=1.e-11:
            assert v['joint'] is None and v['direction']=='undefined'
        else:
            lo,hi=x-se*q,x+se*q
            np.testing.assert_allclose(v['joint'],[lo,hi],atol=1.e-10,rtol=0)
            assert v['direction']==('positive' if lo>0 else 'negative' if hi<0 else 'unresolved')
    assert a['decisions']==decisions(rows)
    return c


def load(root):
    d=json.loads((root/'opposedFull80.json').read_bytes())
    def read(name):
        p=root/name
        assert digest(p)==d['files'][name]
        return json.loads(p.read_bytes())
    ids=verify(d)
    assert d['files'][PRIOR]==FILES[PRIOR] and d['files']['probeScale76.json']==PIN
    assert len(d['files'])==18 and d['seal']==LOCK and d['gate']==GATE and d['multiplier']==.6
    old=read('probeScale76.json')
    base=read(PRIOR)
    assert verify(old)==verify(base)==ids and base['gate']==old['gate']==GATE
    a=d['stats']
    c=check(a)
    actors=set()
    for t in AGES:
        p=read(reference(t).name)
        assert p['gate']==GATE and p['seal']==LOCK and p['ages']==[t] and verify(p)==ids
        assert p['order']==[label(m,t) for m in METHODS]
        meta=read(metadata(str(t)).name)
        g,=STAGES[str(t)]
        n=label(NEW,t)
        assert meta['gate']==GATE and meta['original']=={reference(t).name:d['files'][reference(t).name]}
        assert meta['n']==9600 and meta['models'][g]['multiplier']==.6
        assert meta['models'][g]['source']==p['training'][n]['sha']==p['totals'][n]['sha']
        assert meta['models'][g]['sha']==d['totals'][g]['sha'] and KEY[NEW,t]==g
        for level in LEVELS:
            for m in METHODS:
                idx=ORDER.index((level,m,t))
                if level=='native':
                    key=label(m,t)
                    row=p['totals'][key]
                    if m!=NEW:
                        assert row==base['totals'][key]
                else:
                    row=d['totals'][g] if m==NEW else old['totals'][OLD[m,t]]
                actors.add(row['sha'])
                for j,col in enumerate(('by_task','safety','timeout')):
                    assert c[j,:,idx].tolist()==row[col]
            for m in REF:
                i=ORDER.index((level,NEW,t))
                j=ORDER.index((level,m,t))
                parts=p['pairs'][m] if level=='native' else d['pairs'][str(t)][m]
                for v,k in enumerate(RESULTS):
                    u=c[v,:,i]-c[v,:,j]
                    assert parts[k]['by_task']==u.tolist() and parts[k]['net']==int(u.sum())
                    assert sum(parts[k]['by_bank'])==int(u.sum())
    assert len(actors)==48
    return a


def counts(a):
    return np.asarray(a['counts']).reshape(3,5,2,3,8)


def cell(z,places=4):
    x=z['pp']
    v=z['joint']
    b='区间退化' if v is None else f'[{v[0]:+.{places}f}, {v[1]:+.{places}f}]'
    return f'{x:+.{places}f} {b}'


def conclusion(a,m):
    v=a['decisions'][m]
    gap=a['items'][f'native_{m}_mean']
    if v['accelerating']:
        s='本次平均更高，且达到预先约定的加速条件'
    elif v['average']:
        s='本次平均更高，尚未检出加速'
    elif gap['direction']=='negative':
        s='本次平均更低，未达加速条件'
    else:
        s='尚未分出平均高低，也未检出加速'
    return f'相对{TEXT[m]}，{s}。'


def render(a):
    c=counts(a)
    totals=c[0].sum(0)
    y=a['items']
    s=y['native_sprint_mean']['pp']
    rate=y['native_sprint_slope']['pp']
    lines=['# 反向配对能否加快分裂训练','',
        f'**原噪声下，反向配对相对独立分裂的八点平均成功率差为 {s:+.4f} 个百分点，'
        f'斜率差为每千轮 {rate:+.4f} 个百分点。** '+''.join(conclusion(a,m) for m in REF),'',
        '三组从同一份 72,000 轮模型开熵续训到 80,000 轮，使用动态风险重采样。'
        '独立分裂和反向配对都从第 8 步开始选，每卡每次最多分 40 份。'
        '配对时从同一状态出发的两路各按自己的观测计算均值和标准差，标准高斯扰动互为相反数，任一路结束即解开。'
        '各组每千轮均使用 262,144,000 个仿真步，含副本。','',
        '![两档噪声的三条成功率曲线和两组相对差值](opposedFull80.png)','',
        '## 先看成功率和提升速度','',
        '差值均为反向配对减对应对照，单位为百分点，斜率按每千轮计算。方括号为 44 项同时 95% 区间。'
        '六成噪声是每个模型将自己八维动作标准差分别乘 0.6，只用于推理。','',
        '| 推理 | 对照 | 八点平均差 | 斜率差 | 后四点平均差减前四点 |',
        '|---|---|---:|---:|---:|']
    for l in LEVELS:
        for m in REF:
            cols=[cell(y[f'{l}_{m}_{k}']) for k in ('mean','slope','shift')]
            lines.append('| '+' | '.join([TEXT[l],TEXT[m],*cols])+' |')
    lines+=['','按[登记方案](MIRROR_TRAIN_CN.md)，对原噪声下的每个对照分别判断。'
            '只有平均差下界为正才称本次平均更高。还要斜率差与后四点相对前四点变化的下界都为正才称有加速证据。'
            '共同起点不参与拟合。每组只有一条训练曲线，两个对照的成绩在本次试验前已经看过。','']
    for i,l in enumerate(LEVELS):
        lines+=['## '+TEXT[l]+'逐点成绩','',
              '| 千轮 | 反向配对 | 独立分裂 | 不分裂 | 减独立，局 | 减独立，百分点 | 减不分裂，局 | 减不分裂，百分点 |',
              '|---:|---:|---:|---:|---:|---:|---:|---:|']
        for j,t in enumerate(AGES):
            s,b,o=map(int,totals[i,:,j])
            values=[str(t),*[f'{x/1024:.3f}%' for x in (o,s,b)],f'{o-s:+,}',cell(y[f'{l}_sprint_{t}'],3),
                    f'{o-b:+,}',cell(y[f'{l}_plain_{t}'],3)]
            lines.append('| '+' | '.join(values)+' |')
        lines.append('')
    lines+=['## 任务与失败类型','',
        '这里把八个点的逐局数相加，负的失败数差表示少失败。每个任务每组每档共 163,840 局。'
        '以下拆分用于解释，未作为加速判据。','',
        '| 推理 | 对照 | 大齿轮 | 16 毫米销 | 12 毫米销 | 8 毫米杆 | RJ45 | 总成功差 | 安全失败差 | 纯超时差 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for i,l in enumerate(LEVELS):
        for j,m in enumerate(REF):
            v=(c[:,:,i,2]-c[:,:,i,j]).sum(-1)
            assert not v.sum(0).any()
            values=[*v[0],*v.sum(-1)]
            lines.append('| '+' | '.join([TEXT[l],TEXT[m],*[f'{int(n):+,}' for n in values]])+' |')
    lines+=['','每点用同样五库、五任务共 102,400 局，15 秒，动作限幅 0.9。'
        '五库各五任务共 25 层，在层内按初态槽配对重抽 5,000 次，每个槽的全部道、所有轮次、三组模型和两档噪声一起抽。'
        '共 37,530 个不同初态槽，种子 7341。区间只反映初态抽样误差，未覆盖重训、仿真重跑和探索筛选波动。','',
        '[训练占用与配对时长](MIRROR_LEDGER_CN.md) · [冻结模型实验](FORK_MIRROR_RESULT_CN.md) · '
        '[逐局核验汇总](opposedFull80.json) · [统计程序](opposed_stats.py) · [复用的两条曲线](SPRINT_PROBE_RESULT_CN.md)']
    return '\n'.join(lines)


if __name__=='__main__':
    print(render(load(Path(sys.argv[1]))))
