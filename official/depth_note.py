"""Render the three registered scorer comparisons. No model selection on random witnesses."""
import json
from pathlib import Path
import sys
from hashlib import sha256
from depth_stats import CONTRASTS, MODELS
from depth_fit import select

TITLE={'linear':'线性','residual':'加隐藏层','adapt':'再微调'}
PHASES={'early':'早期','late':'晚期'}


def validate(root):
    def read(k):
        return json.loads((root/f'depth{k}76.json').read_bytes())
    a,b,c=read('Width'),read('Fit'),read('Result')
    assert a['training']==b['meta']==c['training'] and a['cache']==b['cache']==c['cache']
    assert a['cards']==c['cards']==512 and a['pairs']==c['pairs']==12288
    assert a['model_file'] is None and c['model_file']==b['weights']
    assert b['meta']['partial']==b['base']==json.loads((root/'refitHold76.json').read_bytes())['partial']
    assert sha256((root/'refitHold76.json').read_bytes()).hexdigest()==b['meta']['report']
    assert b['meta']['n']==117509==b['meta']['inner']+b['meta']['stop']
    assert b['meta']['inner']==88116 and b['seed']==76251225
    t=[b['run'][m] for m in MODELS[1:]]
    assert t[0]['tuning']['linear']==t[1]['tuning']['linear']!=b['base']
    for group in t:
        s=group['tuning']
        assert len(s['curve'])==21 and s['selected']==select(s['curve'])
        assert len(group['final']['curve'])==s['selected']+1
        for name in ('tuning','final'):
            assert max(group[name]['initial'])<.002
            assert group[name]['start']==t[0][name]['start']
    for k in PHASES:
        assert a['summary'][k]['all']['linear']==c['summary'][k]['all']['linear']
        assert len(a['summary'][k]['by_age'])==len(c['summary'][k]['by_age'])==4
        for age,row in a['summary'][k]['by_age'].items():
            assert row['linear']==c['summary'][k]['by_age'][age]['linear']
        for metric in ('net','step'):
            for i,j in CONTRASTS:
                x,y=MODELS[i],MODELS[j]
                r=c['summary'][k]['all']
                diff=r[x]['0.1'][metric]-r[y]['0.1'][metric]
                item=c['intervals'][metric]['items'][k+'_'+x+'_minus_'+y]
                assert abs(diff-item['value'])<1.e-8 and item['low']<0<item['high']
    return a,b,c


def main(root):
    a,b,c=validate(root)
    print('# 加深分裂打分器的留出对照')
    print()
    print('**还分不出哪种打分器更好。** 新增隐藏层后，内部验证损失下降。换到独立随机抽到的双路轨迹，早期高分段每名额净收益的点估计上升，晚期下降。再微调一层的改变量更小。六项差值的同时区间都跨零，每步节省量也是如此。维持[原续训规则](SPRINT_CN.md)。')
    print()
    print('## 先用线性头估计可分辨的差距')
    print()
    print('早期和晚期各有 256 个卡批，每卡批取随机的 24 个来源。对每张卡的全部候选排序，按名次确定前 10%，边界按比例计。下表区间只比较两个时期各自的线性头估计，配对差值另算。')
    print()
    print('| 数据 | 候选数 | 随机命中份额 | 零命中卡批 | 每名额净收益及同时 95% 区间 |')
    print('|---|---:|---:|---:|---:|')
    for k,name in PHASES.items():
        z=a['summary'][k]['all']['linear']['0.1']
        u=a['intervals']['net']['items'][k+'_linear']
        print(f"| {name} | {z['n']:,.0f} | {z['hits']:.1f} | {z['empty']:.0f} | {u['value']:,.0f} [{u['low']:,.0f}, {u['high']:,.0f}] |")
    print()
    print('## 内部选轮及最终拟合')
    print()
    print('旧策略及初态风险网络均不变。两种新模型都先用 88,116 对重估标准化、线性系数及两项损失的尺度，只用同一来源后四分之一的 29,393 对选轮次。随后在全部 117,509 对上从头拟合。用扰动内部验证标签的合成反例核过初始参数和首轮优化不受影响。')
    print()
    print('| 模型 | 选中轮次 | 梯度节省损失，初始 → 选中 | 时长损失，初始 → 选中 |')
    print('|---|---:|---:|---:|')
    for m in MODELS[1:]:
        t=b['run'][m]['tuning']
        u=t['selected']
        loss=t['curve']
        pairs=[f"{loss[0]['validation'][i]:.5f} → {loss[u]['validation'][i]:.5f}" for i in range(2)]
        print(f"| {TITLE[m]} | {u} | {pairs[0]} | {pairs[1]} |")
    print()
    print('## 随机留出集的前 10%')
    print()
    print('实测节省量计入开局权重平方和同段共享前缀的影响。每名额净收益从节省量中扣除每步 89.6405 的成本，用已知的前 10% 人数作分母。每步节省为两个加权总量的比，未扣成本。高分段只用于检验排序，包含净分非正的状态。')
    print()
    print('| 数据 | 模型 | 每名额净收益 | 每步节省 | 随机命中份额 | 零命中卡批 |')
    print('|---|---|---:|---:|---:|---:|')
    for k,name in PHASES.items():
        for m in MODELS:
            z=c['summary'][k]['all'][m]['0.1']
            print(f"| {name} | {TITLE[m]} | {z['net']:,.0f} | {z['step']:.1f} | {z['hits']:.1f} | {z['empty']:.0f} |")
    print()
    print('| 数据 | 模型差 | 每名额净收益差 | 每步节省差 |')
    print('|---|---|---:|---:|')
    for k,name in PHASES.items():
        for i,j in CONTRASTS:
            x,y=MODELS[i],MODELS[j]
            cells=[]
            for field,digits in [('net',0),('step',1)]:
                t=c['intervals'][field]['items'][k+'_'+x+'_minus_'+y]
                cells.append(f"{t['value']:+,.{digits}f} [{t['low']:+,.{digits}f}, {t['high']:+,.{digits}f}]")
            print(f'| {name} | {TITLE[x]} − {TITLE[y]} | {cells[0]} | {cells[1]} |')
    print()
    print('每列六项为一组同时 95% 区间。双卡批配对，按存档来源和局龄分 12 层，重抽 10,000 次。随机名单只有 24 个来源，区间宽。结果只覆盖这个冻结策略及这些局龄，无法排除实质差异，也不直接推断前几十名的实测收益或成功率增速。')
    print()
    print('## 各局龄与另外两档')
    print()
    print('下表列每名额净收益，作描述。两组 32 步来自不同样本。')
    print()
    print('| 数据 | 取样范围 | 线性 | 加隐藏层 | 再微调 |')
    print('|---|---|---:|---:|---:|')
    for k,name in PHASES.items():
        r=c['summary'][k]
        rows=[(f'{age} 步前 10%',r['by_age'][age],'0.1') for age in sorted(r['by_age'],key=int)]
        rows+=[('合并前 5%',r['all'],'0.05'),('合并前 20%',r['all'],'0.2')]
        for label,row,frac in rows:
            print('| '+name+' | '+label+' | '+' | '.join(f"{row[m][frac]['net']:,.0f}" for m in MODELS)+' |')
    print()
    print('[登记](FORK_DEPTH_CN.md) · [拟合](depth_fit.py) · [选轮曲线](depthFit76.json) · [线性头精度](depthWidth76.json) · [对照汇总](depthResult76.json) · [配对重抽](depth_stats.py) · [反例](test_depth.py)')


if __name__=='__main__':
    main(Path(sys.argv[1]))
