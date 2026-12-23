"""Check the development pattern on the original, sealed group-8 comparison."""
import json
from pathlib import Path
import sys

import numpy as np

from memory_cells import expose
from start_groups import TASKS,TAGS,training
from state_risk import digest
from tag_contribution import run as effects

LOCK='0072d61640fe3ab8d87555f7a21007bd9eecfad42576ffbd45bba0341c099df9'
DEV='1876e793c567a2c84d5b5343b0b9bfb5c937d16c2cd6bf024928cf2413ecadb7'
KEY='confirmPrior53'
HERE=Path(__file__).parent
SETS={'near':list(range(30,35)), 'other':list(range(30)),
      'gear':[30], 'rj45':[34]}
N=2*4*20480


def allocation(a,ids):
    """Count issued draws, including the final outstanding draw in each lane."""
    v=[a['cells'][i] for i in ids]
    den=a['all']
    out={k:sum(x[k] for x in v) for k in ('issued','steps','done','failed','mass','square')}
    out['draw_share']=out['issued']/den['issued']
    out['step_share']=out['steps']/den['steps']
    out['ess']=out['mass']**2/out['square'] if out['square'] else 0.
    assert 0<=out['ess']<=out['failed']+1.e-6
    return out


def old(dev):
    assert dev['tasks']==list(TASKS) and dev['tags']==list(TAGS)
    c,m=(dev['validation'][k]['cells'] for k in ['ordinary','cellvar'])
    assert [x['done'] for x in c]==[x['done'] for x in m]
    result={}
    for key,ids in SETS.items():
        n=sum(c[i]['done'] for i in ids)
        delta=sum(c[i]['failed']-m[i]['failed'] for i in ids)
        result[key]=dict(trials=n,net=delta,pp=100*delta/20480,
                         training={a:allocation(dev['training'][a],ids)
                                   for a in ['ordinary','cellvar']})
    assert [r['net'] for r in result.values()]==[44,14,19,20]
    return result


def validation(names,cell,tag,types,detail):
    """Record additive contributions, including slots with no changes."""
    n=0
    net=np.zeros(2,dtype=np.int64)
    changes=np.zeros((2,4),dtype=np.int64)
    for i in names:
        x=cell['cells'][i]
        n+=2*x['trials']
        net+=x['net']
        changes+=x['change_in_failures']
    assert np.array_equal(-changes.sum(1),net)
    label=types['by_type'][6]
    if tag=='near':
        p=label['contribution']
    elif tag=='other':
        p=label['rest']
    else:
        assert len(names)==1
        p=detail['rows'][names[0]]['contribution']
    assert n>0 and p['interval'][0]<=p['interval'][1]
    np.testing.assert_allclose(100.*net.sum()/N,p['pp'],atol=1.e-10,rtol=0.)
    return dict(trials=n,net=net.tolist(),changes=changes.tolist(),
                within_group_pp=100.*int(net.sum())/n,overall=p)


def run(root):
    assert sorted(SETS['near']+SETS['other'])==list(range(35))
    assert TAGS[6]=='start_near_grasped' and TASKS[0]=='gear_mesh_large' and TASKS[4]=='rj45'
    d=json.loads(Path(KEY+'.json').read_bytes())
    assert d['lock']==LOCK and digest(HERE/'choiceWave8.json')==LOCK
    assert d['plan']['method']=='cellvar' and d['plan']['first_seeds']==[98,100]
    ref=HERE/'priorTypes.json'
    assert digest(ref)==DEV
    dev=old(json.loads(ref.read_bytes()))
    cell=json.loads(Path(KEY+'Cells.json').read_bytes())
    types=effects(root,KEY)
    detail=effects(root,KEY,by_cell=True)
    assert types['source']==detail['source']==cell['source']
    assert types['cells']==detail['cells'] and types['method']==detail['method']=='cellvar'
    assert cell['cause_order']==['first_action_safety','safety_2_to_5','later_safety','timeout']
    train={}
    for arm,t in d['training'].items():
        assert arm in ('c1','c2','m1','m2') and t['arm']=='control'
        assert t['name']==('cellvar' if arm.startswith('m') else 'ordinary')
        assert t['solver_faults']==0 and t['updates']==1000
        v=training(root/'transport50/review/priorSlots53/target20',t)
        expose(v)
        train[arm]=v
    groups={}
    for tag,ids in SETS.items():
        x=validation(ids,cell,tag,types,detail)
        groups[tag]=dict(**x,training={k:allocation(a,ids) for k,a in train.items()})
    a,b=groups['near'],groups['other']
    assert a['trials']+b['trials']==N
    np.testing.assert_array_equal(np.add(a['net'],b['net']),d['result']['net_success'])
    for k in train:
        for field in ['draw_share','step_share']:
            assert abs(a['training'][k][field]+b['training'][k][field]-1)<1.e-12
    return dict(development=dev,source=types['source'],dev_source=DEV,
                cells=types['cells'],lock=LOCK,diagnostic_only=True,groups=groups,
                full=types['full'],trials=N,cause_order=cell['cause_order'])


def render(d):
    assert d['trials']==N and d['dev_source']==DEV and d['lock']==LOCK
    label={'near':'接近抓取','other':'其余六类','gear':'其中大齿轮','rj45':'其中 RJ45'}
    near=d['groups']['near']['net']
    other=d['groups']['other']['net']
    total=sum(near)+sum(other)
    lines=['## 换训练种子后，接近抓取这类开局表现如何','',
           f'四个新库上，接近抓取类两对合计净增 {sum(near):+d} 局，'
           f'其余六类合计 {sum(other):+d} 局。全部 163,840 局合计 {total:+d} 局。'
           '大齿轮和 RJ45 两行是接近抓取的子集。开发库只训一对，测试规模为这里的八分之一。','',
           '| 初态 | 开发库净增 | 新库局数 | 98/99 净增 | 100/101 净增 | 组内变化（百分点） | 对总分贡献及 95% 区间（百分点） |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for k in ('near','other','gear','rj45'):
        group=d['groups'][k]
        x=group['overall']
        a,b=x['interval']
        v,w=group['net']
        lines.append(f"| {label[k]} | {d['development'][k]['net']:+d} | {group['trials']:,} | "
                     f"{v:+d} | {w:+d} | {group['within_group_pp']:+.3f} | "
                     f"{x['pp']:+.3f} [{a:+.3f}, {b:+.3f}] |")
    lines+=['','对总分贡献用两对合计净增除以 163,840，组内变化用对应行的局数作分母。'
            '每个库、每项任务内按初态配对重抽 5,000 次。区间逐项计算，只覆盖给定四个模型在测试初态上的抽样波动。','',
            '### 对应的训练记录','',
            '每格依次列普通 PPO 和本方法。开局份额按发出的编号计，包括末尾仍在运行的回合。'
            '失败系数是每轮 PPO 损失中失败终止步的归一化系数之和。有效量按开局合并系数后计算。','',
            '| 初态 | 训练种子 | 开局份额 | 步数份额 | 采集失败 | 失败系数 | 失败有效量 |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for k in ('near','other','gear','rj45'):
        t=d['groups'][k]['training']
        for j,s in enumerate(['98/99','100/101'],1):
            arms=[t[a+str(j)] for a in ('c','m')]
            values=[' / '.join(format(x[key],fmt) for x in arms)
                    for key,fmt in [('draw_share','.2%'),('step_share','.2%'),('failed',',d'),
                                    ('mass',',.1f'),('ess',',.1f')]]
            lines.append('| '+' | '.join([label[k],s,*values])+' |')
    lines+=['','这些细分项根据开发库的结果选定，只用于检查收益分布。'
            '训练样本量无法单独解释成功率差异。最终判断仍按五项任务平均成功率。','',
            '[独立复核](confirmPrior53.json) · [逐格结果](confirmPrior53Cells.json) · '
            '[拆分明细](priorFollow53.json) · [复算脚本](prior_follow.py)']
    return '\n'.join(lines)


if __name__=='__main__':
    assert len(sys.argv)==2
    if sys.argv[1]=='--table':
        data=json.loads((HERE/'priorFollow53.json').read_bytes())
        assert data['source']==digest(HERE/(KEY+'.json'))
        assert data['cells']==digest(HERE/(KEY+'Cells.json'))
        print(render(data))
    else:
        print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=2))
