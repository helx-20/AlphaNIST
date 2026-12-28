"""Reconstruct the 38 joint intervals from published pair sums. No fitting on the test blocks."""
from pathlib import Path
import sys
import json
from hashlib import sha256
import numpy as np
from trace_mix import analyze,ARMS,WINDOWS,SEED,fit as refit
from variance_note import SCALE,read,match
from whole_adam import POLICY,DIM

ARMS_CN={'trace':'只混回溯','axis':'分方向混合'}


def verify(x,fit,g,hash_fit,hash_gae,pilot,reps=10000):
    assert x['policy']==fit['policy']==pilot['policy']==g['policy']==POLICY
    assert x['fit']==hash_fit and x['reference']==hash_gae and x['mode']==g['mode']=='formal'
    assert x['trace_code']==fit['trace_code']==g['code']==pilot['trace_code']
    assert x['code']==fit['code']==pilot['code']
    assert x['source']==fit['source']==g['reference']
    assert x['simulation']==fit['simulation']==g['version']
    assert pilot['mode']=='pilot' and pilot['fit'] is None and pilot['stats'] is None
    assert g['lam']==[.9,.5,0.] and len(g['blocks'])==288
    assert len(set(x['names']))==len(x['shapes'])==23
    assert x['names']==fit['names']==pilot['names'] and x['shapes']==fit['shapes']==pilot['shapes']
    assert sum(int(np.prod(s)) for s in x['shapes'])==DIM
    assert len(fit['train'])==96 and len(x['test'])==192
    for idx,((i,s,f),b) in enumerate(zip(fit['train']+x['test'],g['blocks'],strict=True)):
        assert b['index']==i==52100+idx and b['vector']==f
        assert sha256(json.dumps(b,sort_keys=True,indent=1,allow_nan=False).encode()).hexdigest()==s
    match(x['counts'],[r[:2] for r in g['rows']])
    data=fit['model']
    assert data['blocks']==96
    law=refit(data['moments'],data['blocks'])
    match(data['law'],law)
    match(x['law'],law)
    match(pilot['law'],dict(trace=dict(coeff=[.2,.7,.1]),axis=dict(coeff=[1.,0.,0.,.25,.75,0.])))
    pairs=np.asarray(x['pairs'])
    np.testing.assert_allclose(2*pairs[:,:,0].T,np.asarray(g['pairs'])[:,:,0],rtol=1.e-10,atol=1.e-8)
    stats=analyze(pairs,reps)
    match(x['stats'],stats)
    return stats


def number(r):
    return f"{r['value']:.4f} [{r['lower']:.4f}, {r['upper']:.4f}]"


def yes(flag):
    return '通过' if flag else '未通过'


def format_report(x,fit,links):
    stats=x['stats']
    total,steps=map(int,np.sum(x['counts'],axis=0))
    assert stats['family']==38 and stats['seed']==SEED and WINDOWS==8
    last=stats['decision']
    passed=[SCALE[m]+'下的'+ARMS_CN[t] for m in SCALE for t in ARMS if last[m][t]['all_pass']]
    verdict='、'.join(passed)+'通过固定系数与同投影两套减半检验。' if passed else '没有一组同时通过固定系数与同投影两套减半检验。'
    lines=['# 长短回溯的组合能否把误差减半？','',
           f'**{verdict}** 在 72 千轮冻结策略上，同一组轨迹用三种回溯长度计算梯度。混合会改变期望，不能据此认定训练提速或保留无偏性。','',
           '## 实际锁定的组合','',
           '前 96 批按原始尺度固定系数。分方向时，按起点 Adam 动量逐行分成平行和正交两部分，一维和零方向均放入平行部分。系数允许为负，不能把它们解释为一个新 λ。','',
           '| 组合 | 分量 | λ = 0.9 | λ = 0.5 | λ = 0 |',
           '|---|---|---:|---:|---:|']
    for t,name in ARMS_CN.items():
        entry=fit['model']['law'][t]
        for part,coeff in zip(('全部',) if t=='trace' else ('平行','正交'),np.reshape(entry['coeff'],(-1,3)),strict=True):
            lines.append(f'| {name} | {part} | '+' | '.join(f'{v:+.5f}' for v in coeff)+' |')
    lines+=['','## 留出批结果','',
            '原估计的方差记为 1。偏移项为平均梯度相对原期望的距离平方，以原估计的方差为单位。它用异批乘积估计，负的估计值也保留。均方误差比为前两项之和。','',
            '| 尺度 | 组合 | 方差比 | 偏移项 | 均方误差比 | 方差和均方误差均减半 |',
            '|---|---|---:|---:|---:|---|']
    for m,s in SCALE.items():
        z=stats['scales'][m]
        for t,name in ARMS_CN.items():
            lines.append(f"| {s} | {name} | {number(z[t+'_R'])} | {number(z[t+'_p'])} | {number(z[t+'_mse'])} | {yes(last[m][t]['fixed_both'])} |")
    lines+=['','## 原方向还保留多少？','',
            '原方向强度为平均向量在原平均方向上的投影，原值为 1。同投影两列只描述把这个强度调回 1 的理论换算，未在留出批修正实际系数。平均信号或投影下界不为正时留空。判定采用 D 和 D＋aQ 的同时上界。','',
            '| 尺度 | 组合 | 原方向强度 | 同投影方差比 | 同投影均方误差比 | 同投影两项均减半 |',
            '|---|---|---:|---:|---:|---|']
    for m,s in SCALE.items():
        for t,name in ARMS_CN.items():
            r=last[m][t]
            vals=' | '.join(f"{r[k]:.4f}" for k in ('alignment','matched_R','matched_mse')) if r['identified'] else '— | — | —'
            lines.append(f"| {s} | {name} | {vals} | {yes(r['matched_both'])} |")
    lines+=['','## 口径与检查','',
            f'锁定方向与系数后，使用后两段 192 批的 {total:,} 个完整原开局，实际 {steps:,} 步。每批只取同一 32,768 道步窗口开始的参照开局，按八个独立窗口折算到一次 262,144 步更新的采样量，保留开局数的波动。这里的方差以窗口总和为单位，不能与逐局方差降幅相加。','',
            f'按[事前方案](HERMITE_MIX_CN.md)分段配对重抽 {stats["reps"]:,} 次。38 项同时 95% 区间的临界倍数为 {stats["critical"]:.6f}。每项用不同批次的内积估计信号，重抽时剔除同一原批的自乘。完整点值、标准误和区间见下方数据文件。','',
            '未新增仿真。方向及系数按已存在的 96 批给定，跨策略使用、历史估计成本和实际优化器的多步更新没有计入。各列在同一批次上相关，实测先混合完整向量再计算方差，保留全部交叉项。','']
    lines+=[' · '.join(f'[{f}]({f})（{s[:8]}）' for f,s in links)]
    return '\n'.join(lines)


def main(root):
    files=['traceMix95formal.json','traceMixFit95.json','gae95formal.json','traceMix95pilot.json']
    (a,x),(b,fit),(c,g),(d,p)=map(lambda f:read(root/f),files)
    verify(x,fit,g,b,c,p)
    return format_report(x,fit,list(zip(files,[a,b,c,d],strict=True)))


if __name__=='__main__':
    print(main(Path(sys.argv[1])))
