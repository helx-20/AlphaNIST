"""Reconstruct the 38 joint intervals from published pair sums. No fitting on the test blocks."""
from pathlib import Path
import sys
import json
from hashlib import sha256
import numpy as np
from hist_axis import factor
from hist_stats import analyze,ARMS,WINDOWS,SEED
from variance_note import SCALE,read,match
from whole_adam import POLICY,DIM

ARMS_CN={'moment':'已有动量','history':'冻结参照'}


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
    law=fit['law']
    assert np.shape(law['folds'])==(4,3)
    sums=list(map(sum,zip(*law['folds'],strict=True)))
    for i,t in enumerate(ARMS):
        match(law[t],factor(sums[0],sums[i+1]))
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
    verdict='、'.join(passed)+'通过固定倍率与同投影两套减半检验。' if passed else '没有一组同时通过固定倍率与同投影两套减半检验。'
    lines=['# 按历史方向压缩梯度，方差和平均信号各剩多少？','',
           f'**{verdict}** 这是对 72 千轮冻结策略的离线计算。压缩可能改变平均梯度，不代表无偏降噪或训练提速。','',
           '检查点自带的 Adam 一阶矩给出“已有动量”方向。“冻结参照”方向用同策略的前 96 批估计。每个权重矩阵逐行保留平行分量，垂直分量只留四分之一。一维参数和零方向行原样保留。最后对整个向量乘首段校准的倍率。','',
           '## 实际锁定的倍率','',
           '按原估计的方差为 1。均方误差还计入与原平均向量的偏离。同一列小于 0.5 表示点估计降过半，判定要求同时区间上端也小于 0.5。','',
           '| 尺度 | 方向 | 倍率 | 方差比 | 均方误差比 | 两项均减半 |',
           '|---|---|---:|---:|---:|---|']
    for m,s in SCALE.items():
        z=stats['scales'][m]
        for t,name in ARMS_CN.items():
            law=fit['law'][t]
            label='（回退）' if law['fallback'] else ''
            lines.append(f"| {s} | {name} | {law['alpha']:.4f}{label} | {number(z[t+'_R'])} | {number(z[t+'_mse'])} | {yes(last[m][t]['fixed_both'])} |")
    lines+=['','## 原方向还保留多少？','',
            '原方向强度为平均向量在原平均方向上的投影，原值为 1。同投影两列只描述把这个强度调回 1 的理论换算，未在留出批修正实际倍率。平均信号或投影下界不为正时留空。判定采用 D 和 D＋aQ 的同时上界。','',
            '| 尺度 | 方向 | 原方向强度 | 同投影方差比 | 同投影均方误差比 | 同投影两项均减半 |',
            '|---|---|---:|---:|---:|---|']
    for m,s in SCALE.items():
        for t,name in ARMS_CN.items():
            r=last[m][t]
            vals=' | '.join(f"{r[k]:.4f}" for k in ('alignment','matched_R','matched_mse')) if r['identified'] else '— | — | —'
            lines.append(f"| {s} | {name} | {vals} | {yes(r['matched_both'])} |")
    lines+=['','## 口径与检查','',
            f'锁定方向与倍率后，使用后两段 192 批的 {total:,} 个完整原开局，实际 {steps:,} 步。每批只取同一 32,768 道步窗口开始的参照开局，按八个独立窗口折算到一次 262,144 步更新的采样量，保留开局数的波动。这里的方差以窗口总和为单位，不能与逐局方差降幅相加。','',
            f'按[事前方案](HERMITE_AXIS_CN.md)分段配对重抽 {stats["reps"]:,} 次。38 项同时 95% 区间的临界倍数为 {stats["critical"]:.6f}。每项用不同批次的内积估计信号，重抽时剔除同一原批的自乘。完整点值、标准误和区间见下方数据文件。','',
            '未新增仿真。方向及倍率按已存在的 96 批给定，跨策略使用、历史估计成本和实际优化器的多步更新没有计入。尤其不能把冻结参照的效果当成新策略每轮都能直接取得的收益。','']
    lines+=[' · '.join(f'[{f}]({f})（{s[:8]}）' for f,s in links)]
    return '\n'.join(lines)


def main(root):
    files=['hist95formal.json','histFit95.json','gae95formal.json','hist95pilot.json']
    (a,x),(b,fit),(c,g),(d,p)=map(lambda f:read(root/f),files)
    verify(x,fit,g,b,c,p)
    return format_report(x,fit,list(zip(files,[a,b,c,d],strict=True)))


if __name__=='__main__':
    print(main(Path(sys.argv[1])))
