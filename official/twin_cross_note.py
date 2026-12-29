"""Reconcile parent-relative counts and the registered 2-by-2 contrasts before displaying results."""
import sys
from pathlib import Path
import numpy as np
from dense_stage_note import read,N,ci,heading,row,TASKS
from clock_note import values
from twin_compare import AGES,SEED,ORDER,NAMES,ARMS,CODES,label,BASE,M,MR,effects
from fixed_five import verify

HISTORY={'start':BASE,'M':M,'MR':MR}
DESCR={'start':'共同起点','M':'前段从头走','MR':'前段有重开','P':'原库从头走',
       '00':'两段从头走','01':'后段才启用','10':'后段停用','11':'两段都启用'}
COMPARE=['停用后保留的差异','后段都重开时的起点差异','从头走四千轮后启用','重开四千轮后继续',
         '继续与晚启的增益之差','两段从头走与原库比','晚启与原库比','停用与原库比','持续启用与原库比']
PARENT={'00':'M','01':'M','10':'MR','11':'MR'}


def collect(root,small):
    rec={}
    if small:
        d=read(root/'twinScaled97.json')
        data=read(root/d['source'],d['sha'])
        verify(data)
        assert data['scale']==.6 and data['order']==list(d['keys'].values())
        assert tuple(d['keys'])==(*HISTORY,*CODES)
        for k,n in d['keys'].items():
            v=rec[k,92]=values(data['totals'][n])
            assert v[0].sum()==d['successes'][k]
    else:
        d=read(root/'twinFull92.json')
        z=np.asarray(d['counts'])
        assert d['groups']==[list(t) for t in ORDER] and z.shape==(3,5,20)
        for j,a in enumerate(AGES):
            f=f'twinPoint{a}.json'
            data=read(root/f,d['inputs'][f])
            verify(data)
            assert data['at']==a*1000 and data['order']==[*HISTORY.values(),*(label(m,a) for m in ARMS)]
            for k,n in HISTORY.items():
                v=rec[k,a]=values(data['totals'][n])
                assert np.array_equal(v,rec[k,89])
            for i,(k,m) in enumerate(zip(CODES,ARMS,strict=True)):
                v=rec[k,a]=values(data['totals'][label(m,a)])
                assert np.array_equal(v,z[:,:,i*4+j])
    assert rec['start',92][0].sum()==(101793 if small else 101378)
    assert d['seed']==SEED and d['slots']==37530 and d['trials']==N and d['draws']==5000
    return d,rec


def check(d,rec,small):
    ages=(92,) if small else AGES
    assert d['family']==len(d['items'])==(9 if small else 45)
    x=np.array([[rec[m,a][0].sum() for m in CODES] for a in ages])
    gain=effects(x)
    for k,v in gain.items():
        for a,u in zip(ages,v,strict=True):
            assert abs(u*100/N-d['items'][k if small else f'{k}_{a}']['pp'])<1e-10
        if not small:
            assert abs(v.mean()*100/N-d['items'][k+'_mean']['pp'])<1e-10
    for k,t in d['items'].items():
        if t['joint'] is not None:
            lo,hi=t['joint']
            assert lo<=t['pp']<=hi
            assert t['direction']==('positive' if lo>0 else 'negative' if hi<0 else 'unresolved')
    return gain


def omit_round(diff,rec):
    """Descriptive only. Each omission leaves three equally weighted rounds."""
    assert tuple(AGES)==(89,90,91,92)
    left={}
    for name in NAMES:
        gain=np.asarray(diff[name])
        assert gain.shape==(4,)
        a=(gain.sum()-gain)/3
        for i,age in enumerate(AGES):
            np.testing.assert_allclose(a[i],np.delete(gain,i).mean(),atol=1e-10)
        np.testing.assert_allclose(a.mean(),gain.mean(),atol=1e-10)
        left[name]=a
    raw={}
    for label in ('01_00','11_10'):
        x,y=label.split('_')
        a=np.stack([rec[x,i]-rec[y,i] for i in AGES])
        assert a.shape==(4,3,5) and not a.sum(1).any()
        np.testing.assert_array_equal(a[:,0].sum(1),diff[label])
        raw[label]=a
    np.testing.assert_allclose(left['11_10']-left['01_00'],left['interaction'],atol=1e-10)
    return left,raw


def extra(diff,rec):
    left,raw=omit_round(diff,rec)
    print('\n### 单点对平均差的影响\n')
    print('观察到 91 千轮的波动后补做。每列去掉一个检查点，对另三点的净增成功局数取平均。各列共用数据，仅用来检查均值对单点有多敏感。预先登记的四点平均和区间判据保持不变。\n')
    heading(['比较','原四点均值',*[f'去掉 {a} 千' for a in AGES]])
    for name in NAMES:
        row([name.replace('_','−') if name!='interaction' else '交互项',f'{diff[name].mean():+.2f}',
             *[f'{v:+.2f}' for v in left[name]]])
    print('\n后段使用重开的两项同父模型比较。失败列为新增数，负数表示失败减少。\n')
    heading(['比较','千轮','净增成功','安全失败变化','纯超时变化','其中 RJ45 净增成功','其余四项净增成功'])
    for name,a in raw.items():
        for age,delta in zip(AGES,a,strict=True):
            row([name.replace('_','−'),age,*[f'{v:+d}' for v in delta.sum(1)],
                 f'{delta[0,-1]:+d}',f'{delta[0,:-1].sum():+d}'])


def report(root,small):
    d,rec=collect(root,small)
    diff=check(d,rec,small)
    ages=(92,) if small else AGES
    def hits(k,a):
        return int(rec[k,a][0].sum())
    def item(k):
        return d['items'][k if small else k+'_mean']
    met=[f'{m} 第 {a},000 轮' for m in CODES for a in ages if N-hits(m,a)<=102]
    print('# '+('第 92,000 轮重开对照，六成推理噪声' if small else '从两个 88,000 轮模型各续训四千轮，检查失败前重开的作用'))
    print('\n'+('八维推理标准差各乘 0.6，只看末点，单独解释。' if small else '主比较用各检查点原始动作噪声，按四个检查点平均。')+
          ('、'.join(met)+'的失败数不超过 102 局，需用独立初态确认。' if met else '各组失败数均超过 102 局。'))
    print('\n[预先登记的对照](RETURN_CROSS_CN.md)沿用加一倍历史成败混合初态的训练表。编号两位分别表示第 84–88 千轮和第 88–92 千轮的开局方式。0 从头走，1 在同槽有存档时以一半概率从安全失败前八个动作重开。后段存档池均从空开始，另外保留原库对照 P。')
    print('\n## 四种重开路径和原库对照\n')
    print('最后两列按相同噪声档计成功局数之差。前一段的检查点只计一次。\n')
    heading(['路径','千轮','成功率','安全失败','纯超时','失败合计','相对 84 千轮','相对自己的 88 千轮'])
    for m in (*HISTORY,*CODES):
        for a in ((92,) if m in HISTORY else ages):
            n,s,t=map(int,rec[m,a].sum(1))
            u=(84 if m=='start' else 88) if m in HISTORY else a
            row([m+' '+DESCR[m],u,f'{100*n/N:.4f}%',s,t,s+t,f"{n-hits('start',a):+d}",
                 f'{n-hits(PARENT[m],a):+d}' if m in PARENT else '—'])
    print('\n## 配对比较\n')
    print(f"每个检查点五库合计 {N:,} 局。五库五任务内按 37,530 个初态槽配对重抽 5,000 次。方括号为 {d['family']} 项共同校正的 95% 同时区间，单位为百分点。区间仅覆盖评测误差，未计入训练重复和先筛选父模型的误差。\n")
    heading(['比较','含义','净增局数' if small else '每点平均净增局数','成功率差','判断'])
    for k,desc in zip(NAMES,COMPARE,strict=True):
        stat=item(k)
        name=k.replace('_','−') if k!='interaction' else '(11−10)−(01−00)'
        state={'positive':'正向','negative':'负向','unresolved':'未分出','undefined':'无法估计'}
        row([name,desc,f'{diff[k].mean():+.2f}',ci(stat),state[stat['direction']]])
    print('\n只有交互项的区间不含零，才有证据表明后段启用重开的收益随前一段的开局方式变化。两份父模型的优化器、学习率和风险预测也可能不同，前段差异包含这些因素。')
    if not small:
        print('\n### 逐点配对区间\n')
        heading(['比较',*[f'{a},000' for a in AGES]])
        for k in NAMES:
            row([k.replace('_','−') if k!='interaction' else '交互项',*[ci(d['items'][f'{k}_{a}']) for a in ages]])
        extra(diff,rec)
    print('\n## 分任务结果\n')
    print('每格依次给出成功、安全失败、纯超时局数。每个任务共 20,480 局。\n')
    heading(['组别','千轮',*TASKS])
    for m in (*HISTORY,*CODES):
        for a in ((92,) if m in HISTORY else ages):
            u=(84 if m=='start' else 88) if m in HISTORY else a
            row([m,u,*[' / '.join(map(str,x)) for x in rec[m,a].T]])
    f='twinScaled97.json' if small else 'twinFull92.json'
    print(f'\n[逐项结果]({f}) · [汇总程序](twin_cross_note.py)')


if __name__=='__main__':
    assert sys.argv[2] in ('full','cool')
    report(Path(sys.argv[1]),sys.argv[2]=='cool')
