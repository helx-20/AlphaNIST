"""Descriptive matched transitions. They never enter the registered acceleration criterion."""
import json,sys
import numpy as np
from pathlib import Path
from fixed_five import verify
from sprint_panel import ARMS,label,AGES
from sprint_timing import margins,digest
from sprint_note import HEADS,NAMES


def validate(d,x):
    a=x['age']
    assert a in AGES and d['ages']==[a]
    assert list(x['data'])==list(ARMS)
    assert set(x['transitions'])==set(d['pairs'])=={'sprint_plain','price_plain','sprint_price'}
    for m in ARMS:
        t=x['data'][m]
        sig=np.asarray(t['sigma'])
        assert sig.shape==(8,) and np.isfinite(sig).all() and (sig>0.).all()
        assert t['model']==d['totals'][label(m,a)]['sha']
    known={}
    for key,z in x['transitions'].items():
        l,r=key.split('_')
        old=d['pairs'][key][str(a)]
        p=np.asarray(z['matrix'])
        assert p.dtype.kind in 'iu'
        u=margins(p)
        assert u=={k:v for k,v in z.items() if k!='matrix'}
        for m,v in ((l,p.sum(2)),(r,p.sum(1))):
            total=d['totals'][label(m,a)]
            assert total['by_task']==v[:,:2].sum(1).tolist() and total['safety']==v[:,2].tolist()
            assert total['timeout']==v[:,3].tolist()
            assert known.setdefault(m,v.tolist())==v.tolist()
        for j,k in enumerate(('by100','clean','safety','timeout')):
            s=([0],[0,1],[2],[3])[j]
            groups=p[:,s,:].sum(1)
            better=groups.sum(1)-groups[:,s].sum(1)
            worse=p[:,:,s].sum((1,2))-groups[:,s].sum(1)
            assert int(better.sum())==old[k]['increases'] and int(worse.sum())==old[k]['decreases']
            assert (better-worse).tolist()==old[k]['by_task'] and (better-worse).sum()==old[k]['net']
    return x


def read(n,folder=Path(__file__).resolve().parent):
    assert n in AGES
    out=[]
    for a in range(73,n+1):
        p=folder/f'sprintPoint{a}.json'
        x=json.loads((folder/f'sprintTiming{a}.json').read_bytes())
        assert digest(p)==x['point'] and x['age']==a
        d=json.loads(p.read_bytes())
        verify(d)
        out.append(validate(d,x))
    return out


def table(p):
    assert p.ndim==3 and p.shape[1:]==(4,4)
    early=p[:,0].sum(1)-p[:,:,0].sum(1)
    switch=p[:,0,1:]-p[:,1:,0]
    final=p[:,:2].sum((1,2))-p[:,:,:2].sum((1,2))
    assert np.array_equal(early,switch.sum(1))
    return np.column_stack((early,switch,final))


def line(z):
    return '|'.join(f'{x:+,}' for x in z)


def render(items):
    end=items[-1]['age']
    out=['# 分裂训练后，100 步内完成的局数怎样变化','']
    add=out.append
    add('这项分析是在看到第 73–75 千轮结果后增加的。每千轮用同一批 102,400 局。每条曲线仅训练一次，跨轮合计重复使用了测试初态。')
    add('不据此选择模型或改动[八点平均与斜率的判据](SPRINT_CN.md)。')
    add('')
    add('## 早完成的差来自哪里')
    add('')
    add('两版分别减去同轮不分裂。早成指不超过 100 步成功，晚成指之后至 15 秒内成功。中间三项是从右侧状态转为早成的局数减去反向转换的局数，合计等于早成差。末列是整个时限内的成功差。')
    add('')
    add('|千轮|分裂方案|早成差|与晚成互转|与安全失败互转|与纯超时互转|最终成功差|')
    add('|---:|---|---:|---:|---:|---:|---:|')
    changes={}
    for rec in items:
        k=rec['age']
        for m in ('price','sprint'):
            z=np.array(rec['transitions'][m+'_plain']['matrix'])
            t=table(z)
            changes[k,m]=t
            add(f'|[{k}](sprintTiming{k}.json)|{NAMES[m]}|{line(t.sum(0))}|')
    add('')
    add('## 分任务合计')
    add('')
    add('|任务|分裂方案|早成差|与晚成互转|与安全失败互转|与纯超时互转|最终成功差|')
    add('|---|---|---:|---:|---:|---:|---:|')
    for i,t in enumerate(HEADS):
        for m in ('price','sprint'):
            tot=sum(changes[k,m][i] for k in range(73,end+1))
            add(f'|{t}|{NAMES[m]}|{line(tot)}|')
    add('')
    add('## 每个任务的早成局数')
    add('')
    add('|千轮|方案|'+'|'.join(HEADS)+'|五项合计|')
    add('|---:|---|---:|---:|---:|---:|---:|---:|')
    for rec in items:
        k=rec['age']
        for m in ARMS:
            v=(rec['transitions']['price_plain']['other'] if m=='plain' else rec['transitions'][m+'_plain']['early'])
            add(f'|{k}|{NAMES[m]}|'+'|'.join(f'{x:,}' for x in [*v,sum(v)])+'|')
    add('')
    add('## 采样动作的标准差')
    add('')
    add('按各自策略的输出顺序列出限幅前的八维值。前七维另列算术均值。0.9 是动作限幅系数。这些值只描述同轮模型，不能把时间差单独归因于执行噪声或均值网络。')
    add('')
    add('|千轮|方案|前七维均值|'+'|'.join(f'第 {i} 维' for i in range(1,9))+'|')
    add('|---:|---|'+'---:|'*9)
    for rec in items:
        k=rec['age']
        for m in ARMS:
            v=rec['data'][m]['sigma']
            add(f'|{k}|{NAMES[m]}|'+'|'.join(f'{x:.4f}' for x in [sum(v[:7])/7,*v])+'|')
    add('')
    add('逐轮链接保留分任务的 4×4 互转表，行是比较组，列是参照组，两轴都依次为早成、晚成、安全失败、纯超时。')
    add('')
    add('[逐局核对](sprint_timing.py) · [同步实训结果](SPRINT_RESULT_CN.md)')
    return '\n'.join(out)


if __name__=='__main__':
    print(render(read(int(sys.argv[2]),Path(sys.argv[1]))))
