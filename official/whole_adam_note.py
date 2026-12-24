"""Render an independent 135-statistic family without changing the original study."""
import json
import math
from pathlib import Path
import sys
from freeze_report import sha
from whole_stats import ARMS,PAIRS,STAT
from whole_note import NAME,WHAT,check,table,val
from whole_adam import POLICY,TRANSFORMS,STEP,LR

TITLE={'clipped':'整批裁剪后算 Adam 增量','linear':'裁剪后固定分母','unclipped':'跳过裁剪'}


def verify(root):
    prior=check(root)
    data=json.loads((root/'adam76formal.json').read_bytes())
    assert data['mode']=='formal' and data['origin']==sha(root/'whole76formal.json')
    assert data['policy']==POLICY and data['source']==prior['source']
    assert (data['lr'],data['t'],data['betas'],data['eps'])==(LR,STEP+1,[.9,.999],1.e-8)
    v=data['study']
    assert (v['seed'],v['replicates'],v['family'])==(765813,10000,135)
    assert len(data['comparisons'])==2
    for e in data['comparisons'].values():
        assert len(e)==23 and 0<=max(e.values())<1.e-12
    assert len(data['clipping'])==10
    for z in data['clipping'].values():
        assert z['n']==128 and 0<=z['count']<=z['n'] and 0<z['lo']<=z['median']<=z['hi']
    rows=v['transforms']
    if all(r['count']==0 for r in data['clipping'].values()):
        assert rows['clipped']==rows['unclipped']
    def same(a,b):
        return math.isclose(a,b,abs_tol=1.e-12,rel_tol=1.e-10)
    for t in TRANSFORMS:
        for k in ARMS:
            for a,b in PAIRS:
                q=rows[t][k][a+'_minus_'+b]
                y=q['metrics']
                assert q['control']>0 and same(y['variance']['value'],q['candidate']/q['control']-1)
                assert same(y['shift']['value'],q['norm2']/q['control'])
                assert same(y['error']['value'],y['variance']['value']+y['shift']['value'])
                for m in STAT:
                    r=y[m]
                    for lim,s in zip(r['joint'],[-1,1],strict=True):
                        assert same(lim,r['value']+s*v['multiplier']*r['se'])
    return prior,data


def render(root):
    prior,r=verify(root)
    v=r['study']
    rows=v['transforms']
    main=rows['clipped']
    label='updated_minus_original'
    print('# 首步互减对一次 Adam 更新的影响\n')
    benefit=[NAME[k] for k in ARMS if main[k][label]['metrics']['error']['joint'][1]<0.]
    if benefit:
        print('按整批裁剪后，'+'、'.join(benefit)+'的首步互减降低了这一次更新的相对误差，同时区间上端小于零。')
    else:
        print('按整批裁剪后，三种选源都未能确认首步互减使一次更新的相对误差降低。')
    print('\n从同一份 72,000 轮 Adam 状态分别计算整批梯度和显式零梯度的单步改变量，取两者之差。每种选源用同一批轨迹比较首步互减与原版。下表为互减后重新标准化减原版的误差变化，分别除以各自参照的方差。负数表示下降。不同列的分母和参数方向权重不同。')
    print('\n| 选源 | 原策略梯度 | 单步 Adam | 固定二阶矩分母 | 不裁剪的 Adam |')
    print('|---|---:|---:|---:|---:|')
    for k in ARMS:
        old=prior['study']['arms'][k]['pairs'][label]['metrics']['error']
        y=[rows[t][k][label]['metrics']['error'] for t in TRANSFORMS]
        print('| '+NAME[k]+' | '+' | '.join(val(a) for a in [old,*y])+' |')
    print('\n原策略梯度列沿用[整批检验](WHOLE_RESULT_CN.md)的 45 项同时区间。其余三列使用[单步诊断](ADAM_DESIGN_CN.md)独立登记的 135 项同时区间。各自按卡组配对重抽 10,000 次，均为近似 95% 区间。未对跨列的变化量给出置信区间。')
    print('\n## 整批裁剪后的分解\n')
    print('每行从左侧版本减去右侧参照。误差变化由方差变化和均值偏移平方相加得到。三项都以参照的方差为分母，偏移平方的样本估计保留负值。')
    table({k:dict(pairs=main[k]) for k in ARMS},PAIRS)
    print('\n## 梯度范数与裁剪\n')
    print('| 选源 | 版本 | 触发批次 | 最小 | 中位 | 最大 |')
    print('|---|---|---:|---:|---:|---:|')
    for k,x in r['clipping'].items():
        m,h=k.split('_',1) if '_' in k else ('control','control')
        print(f"| {NAME[m]} | {WHAT[h]} | {x['count']}/128 | {x['lo']:.5f} | {x['median']:.5f} | {x['hi']:.5f} |")
    delta=max(max(a.values()) for a in r['comparisons'].values())
    print(f"\n两张卡的策略梯度先平均，再按上限 1 裁剪。读取 23 组策略参数的两个矩，学习率 {r['lr']:.8g}，下一步编号 {r['t']:,}。取第一批不分裂的真实梯度，与 PyTorch 双精度 Adam 逐层对照，裁剪和未裁剪两种情况下最大绝对误差为 {delta:.3g}。")
    print('\n实际训练每轮更新 20 次并调整学习率。这里每批独立还原同一份状态，只假设一步，不会更新训练模型。结果仅反映当前位置对整批梯度的敏感度。全部数值见[单步结果](adam76formal.json)。')


if __name__=='__main__':
    render(Path(sys.argv[1]))
