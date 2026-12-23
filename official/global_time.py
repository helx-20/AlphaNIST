"""Describe checkpoint-to-checkpoint changes on the same starts. No inference about the cause."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from catalog_suite import source
from fixed_five import SEEDS,STAMP,TASKS
from global_average import AGES,BASE,FIELDS,load_panel
from global_diversity import NAMES
from light_report import checkpoint
from long_panel import indicators
from search_scoring import contrasts


def scale(path,age):
    d=checkpoint(path,age-53000,.006)
    agent=(path.parent/'params'/'agent.yaml').read_text().splitlines()
    assert agent.count('    std_type: scalar')==1
    ix=agent.index('    std_range: !!python/tuple')
    low,high=[float(s.split()[-1]) for s in agent[ix+1:ix+3]]
    x=np.array(d['std'])
    assert x.shape==(8,) and (x>low).all() and (x<high).all()
    return dict(**d,entropy_nats=float(np.log(x).sum()+4*np.log(2*np.pi*np.e)))


def shifts(panel,slots,reps=5000):
    assert len(panel)==len(AGES)
    assert all(set(t)==set(panel[0]) for t in panel)
    report={}
    cols={}
    for m in panel[0]:
        if m==BASE:
            assert all(np.array_equal(panel[0][m],v[m]) for v in panel)
            continue
        values=[indicators(*q[m]) for q in panel]
        counts={k:[int(v[k].sum()) for v in values] for k in FIELDS}
        intervals=[]
        for i in (0,1):
            old,new=panel[i][m][0],panel[i+1][m][0]
            assert old.shape==new.shape==slots.shape
            trans=np.bincount((old*3+new).ravel().astype(np.int64),minlength=9).reshape(3,3)
            assert np.array_equal(trans.sum(0),[counts[k][i+1] for k in FIELDS[:3]])
            assert np.array_equal(trans.sum(1),[counts[k][i] for k in FIELDS[:3]])
            diff={}
            for k in FIELDS:
                z=values[i+1][k].astype(np.int8)-values[i][k].astype(np.int8)
                diff[k]=dict(net=int(z.sum()),tasks=z.sum((0,2)).tolist(),banks=z.sum((1,2)).tolist())
                if k=='clean':
                    cols[m+str(i)]=z
            assert sum(diff[k]['net'] for k in FIELDS[:3])==0
            intervals.append(dict(begin=AGES[i],end=AGES[i+1],transition=trans.tolist(),change=diff))
        report[m]=dict(counts=counts,intervals=intervals)
    paired=contrasts(np.stack(list(cols.values()),axis=-1),slots,list(cols),reps=reps)
    for m,d in report.items():
        for i,r in enumerate(d['intervals']):
            change=r['change']['clean']
            change['contrast']=paired[m+str(i)]
            assert abs(change['contrast']['macro']['pp']-100*change['net']/slots.size)<1.e-9
    return report


def run(root,group):
    inputs=[load_panel(root,t,group) for t in AGES]
    raw,slots,proof,stored=zip(*inputs,strict=True)
    assert all(np.array_equal(slots[0],s) for s in slots)
    assert slots[0].shape==(5,5,4096)
    models=shifts(raw,slots[0])
    for m,d in models.items():
        d['policies']=[]
        for j,t in enumerate(AGES):
            key=m+str(t//1000)
            path,record=source(root,key)
            scale_info=scale(path,t)
            assert record==stored[j]['training'][key]
            assert scale_info['sha']==record['sha']==stored[j]['totals'][key]['sha']
            assert d['counts']['clean'][j]==stored[j]['totals'][key]['success']
            if m!='adaptive':
                assert record['entropy_off']==max(0,t-58000)
            d['policies'].append(scale_info)
    return dict(group=group,manifest=STAMP,ages=list(AGES),tasks=list(TASKS),banks=list(SEEDS),
                trials=slots[0].size,source=list(proof),reps=5000,models=models)


def render(data):
    assert data['manifest']==STAMP and data['trials']==102400 and data['ages']==list(AGES)
    names={'adaptive':'官方续训',**NAMES}
    print('# 最后两段训练的速度、失败类型和动作噪声\n')
    print('同一条训练比较相邻检查点。全库各组最后一千轮将熵奖励系数从 0.006 降到零，'
          '官方续训一直保持 0.006。每个检查点都在固定五库上实际仿真 102,400 局。'
          '100 步内成功局数包含所有开局作为分母。下表列较晚检查点减较早检查点的局数，'
          '以及按初态槽配对重抽 5,000 次的成功率差值及 95% 区间。')
    for i,caption in [(1,'58,000 → 59,000'),(0,'57,000 → 58,000')]:
        print('\n## '+caption+'\n')
        print('| 训练 | 100 步内成功 | 安全失败 | 纯超时 | 成功 | 成功率差，百分点 |')
        print('|---|---:|---:|---:|---:|---:|')
        for key,name in names.items():
            if key not in data['models']:
                continue
            x=data['models'][key]['intervals'][i]['change']
            p=x['clean']['contrast']['macro']
            lo,hi=p['interval']
            print('| '+name+' | '+' | '.join(f'{x[k]["net"]:+,d}' for k in ['by100','safety','timeout','clean'])
                  +f' | {p["pp"]:+.3f} [{lo:+.3f}, {hi:+.3f}] |')
    print('\n## 动作采样标准差\n')
    print('从冻结的策略读出动作分布的八个标准差参数，核对均在有效范围内。下表从左到右为 57、58、59 千轮。'
          '机械臂列取前七维标准差的算术平均。微分熵按八维独立高斯在动作限幅前计算，单位为 nat。'
          '关闭熵奖励后仍会按学到的分布随机采样。\n')
    print('| 训练 | 机械臂 | 第七关节 | 夹爪 | 八维微分熵 |')
    print('|---|---:|---:|---:|---:|')
    for key,name in names.items():
        if key not in data['models']:
            continue
        rows=data['models'][key]['policies']
        nums=[(a['arm_std'],a['std'][6],a['gripper_std'],a['entropy_nats']) for a in rows]
        print('| '+name+' | '+' | '.join(' → '.join(f'{v:.3f}' for v in col) for col in zip(*nums))+' |')
    print('\n官方续训与全库组还存在开局库、训练种子及训练实现差异。'
          '更新分类器的两组在 58,000 轮同时更换风险表，历史组仍在更新逐槽统计。'
          '同一策略中，网络、归一化和标准差也一起变化。各阶段的变化只作描述，无法单独归因于熵系数。')
    print('\n[逐局汇总、转移计数和标准差](time63'+data['group']+'.json) · [核验与制表](global_time.py)')


if __name__=='__main__':
    torch.set_num_threads(2)
    folder=Path(sys.argv[1])
    group=sys.argv[2]
    assert group in ('pool','catalog')
    if len(sys.argv)==3:
        print(json.dumps(run(folder,group),allow_nan=False,indent=2))
    else:
        assert sys.argv[3:] == ['render']
        data=json.loads((folder/('time63'+group+'.json')).read_bytes())
        assert data['group']==group
        render(data)
