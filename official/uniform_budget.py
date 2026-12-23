"""Compare start laws under a common simulation-step budget on the uniform training arm."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

from global_diversity import NAMES, TASKS

CONTROL='flatplain'


def lengths(at,ends,where,width,ticks):
    """Count every step through the action preceding the next reset of the same lane."""
    assert width>0 and ticks>=350 and len(ends)==len(where)
    for v in (at,ends,where):
        assert v.ndim==1 and v.dtype.kind in 'iu'
    assert np.array_equal(np.sort(at[:width]),np.arange(width))
    assert at.max()<(ticks+1)*width and (np.diff(at//width)>=0).all()
    lane=at%width
    order=np.argsort(lane,kind='stable')
    brk=np.r_[np.diff(lane[order])!=0,True]
    tail=order[brk]
    assert np.array_equal(lane[tail],np.arange(width)) and (at[tail]//width>ticks-350).all()
    use=order[:-1][~brk[:-1]]
    delta=np.diff(at[order])[~brk[:-1]]
    assert np.all(delta%width==0) and np.all((delta>=width)&(delta<=350*width))
    out=np.zeros(len(at),dtype=np.int16)
    out[use]=delta//width
    assert out.sum()+(ticks-at[tail]//width).sum()==width*ticks
    assert np.all((0<=where)&(where<len(at))) and np.all(out[where]>0)
    assert np.array_equal(at[where]+(out[where].astype(np.int64)-1)*width,ends)
    return out


def moments(p,q,h,duration):
    """Unscaled totals relative to slot-uniform draws. h contains all, unsafe, timeout."""
    n=len(q)
    assert h.shape==(3,n) and p.shape==q.shape==duration.shape==(n,)
    assert h.min()>=0 and np.all(h[0]>=h[1]+h[2])
    assert (duration>=h[0]).all() and (duration<=350*h[0]).all()
    assert min(p.min(),q.min())>0 and max(abs(x.sum()-1) for x in (p,q))<1.e-10
    v=q*n
    w=p*n
    b=h[1]+h[2]
    z=w*w/v
    # draws, unsafe, timeout, cost, 1st and 2nd weighted failure and step totals
    return np.r_[h@v,duration@v,b@w,b@z,duration@w,duration@z]


def match(a,budget):
    assert a.shape==(8,) and np.isfinite(a).all() and a.min()>=0
    if budget==0:
        assert not a.any()
        return a.copy()
    assert budget>0 and a[3]>0
    return a*(budget/a[3])


def rates(a):
    n,safe,late,cost,w,w2,t,t2=a
    raw=safe+late
    assert np.isfinite(a).all() and a.min()>=0 and n>0 and raw<=n+1.e-6
    assert n-1.e-6<=cost<=350*n+1.e-6 and t>0 and t2>0
    ess=w*w/w2 if w2 else 0.
    frac=t*t/(cost*t2)
    assert ess<=raw+1.e-6 and frac<=1+1.e-9 and (w>0)==(w2>0)==(raw>0)
    counts=np.array([raw,safe,late,ess])*10000
    return dict(totals=a.tolist(),length=cost/n,per_10k_draws=(counts/n).tolist(),
                per_10k=(counts/cost).tolist(),step_ess=frac)


def check(win,out):
    assert list(win['methods'])==list(out)
    for m,v in out.items():
        for name,r in v.items():
            assert name in ('equal_steps','pooled')
            a=np.array(r['totals'])
            assert rates(a)==r
            np.testing.assert_allclose(np.array(r['per_10k'])*r['length'],r['per_10k_draws'],rtol=1.e-12)
            if name=='pooled':
                z=win['methods'][m]['details']
                np.testing.assert_allclose(a[:3],z[3],rtol=1.e-10,atol=1.e-8)
                np.testing.assert_allclose(a[4:6],[sum(z[j][1:]) for j in (0,4)],rtol=1.e-10,atol=1.e-8)
            else:
                np.testing.assert_allclose(a[3],out[CONTROL][name]['totals'][3],rtol=1.e-12)
        if m==CONTROL:
            assert v['pooled']==v['equal_steps']
            assert v['pooled']['totals'][:3]==[win['starts'],win['unsafe'],win['timeout']]


def run(folder,ref):
    import torch
    from uniform_transfer import METHODS, SEEDS, WIDTH, inputs, readings, batches
    torch.set_num_threads(2)
    raw=ref.read_bytes()
    d=json.loads(raw)
    n=d['budget']
    assert n in (36,5000) and d['control']==CONTROL and d['tasks']==TASKS
    task,_,p,q=inputs(folder)
    common,donors,sources=readings(folder,n,p,q)
    assert sources==d['sources'] and d['size']==len(task)
    time={}
    for s in SEEDS:
        x=common[s][1]
        time[s]=lengths(x['at'],x['finish'],x['where'],WIDTH,n*32)
        assert np.all(time[s][x['where'][x['safety']==0]]==350)
    windows={}
    for age,win in d['windows'].items():
        pieces=[]
        hist=np.zeros((3,len(task)),dtype=np.int64)
        sums={m:np.zeros((2,8)) for m in METHODS}
        for (rec,h),truth in zip(batches(common,donors,win['first'],win['last']),win['periods'],strict=True):
            assert truth==rec
            hist+=h
            cost=np.zeros(len(task),dtype=np.int64)
            for s,r in zip(SEEDS,rec['ranks'],strict=True):
                assert s==r['seed']
                cut=slice(r['begin'],r['end'])
                length=time[s][cut]
                assert np.all(length>0)
                cost+=np.bincount(common[s][1]['slots'][cut],weights=length,minlength=len(task)).astype(np.int64)
            budget=int(cost.sum())
            rows={}
            for m in METHODS:
                dist=donors[m][1][rec['versions'][m]]
                a=moments(p,dist,h,cost)
                rows[m]=a.tolist()
                sums[m][0]+=match(a,budget)
                sums[m][1]+=a
            assert rows[CONTROL][3]==budget
            pieces.append(dict(first=rec['first'],last=rec['last'],steps=budget,moments=rows))
        assert sha256(hist.astype('<i8').tobytes()).hexdigest()==win['tally']
        out={m:dict(equal_steps=rates(a),pooled=rates(b)) for m,(a,b) in sums.items()}
        check(win,out)
        windows[age]=dict(blocks=pieces,methods=out)
    return dict(source=sha256(raw).hexdigest(),budget=n,
                quantities=['draws','unsafe','timeout','steps','failed_w','failed_w2','steps_w','steps_w2'],
                per_10k=['failures','unsafe','timeout','failure_ess'],windows=windows)


def render(folder):
    from uniform_transfer_note import verify
    ref=verify(folder)
    d=json.loads((folder/'uniformBudget63.json').read_bytes())
    assert sha256((folder/'uniformTransfer63.json').read_bytes()).hexdigest()==d['source']
    assert d['budget']==5000 and list(ref['windows'])==list(d['windows'])
    methods=list(NAMES)[1:]
    for age,t in d['windows'].items():
        win=ref['windows'][age]
        for b,k in zip(t['blocks'],win['periods'],strict=True):
            assert (b['first'],b['last'])==(k['first'],k['last'])
            assert b['steps']==b['moments'][CONTROL][3]
        for m in methods:
            arr=[np.array(b['moments'][m]) for b in t['blocks']]
            fixed=[match(a,b['steps']) for a,b in zip(arr,t['blocks'],strict=True)]
            assert rates(sum(fixed))==t['methods'][m]['equal_steps']
            assert rates(sum(arr))==t['methods'][m]['pooled']
        check(win,t['methods'])
    labels=dict(NAMES,pooltree='固定风险（两组相同）')
    last=d['windows']['59']['methods']
    print('# 同样的仿真步数下，开局表能多遇到多少失败\n')
    print('只读[均匀 PPO 训练中的同一批开局](UNIFORM_TRANSFER_CN.md)。每条道从这次重置到下次重置为一局，'
          '包含最后一次动作。逐局核对失败时刻和道号，纯超时必须恰好 350 步。'
          '每条道末尾没结束的部分只用于核对总步数。比较时按每次开局的时刻分组，留足 350 步。\n')
    print('## 每万步预计遇到的失败局数\n')
    print('| 开局表来源 | 至 55,000 | 至 56,000 | 至 57,000 | 至 58,000 | 至 59,000 | 末段安全失败 | 末段纯超时 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for m,v in last.items():
        seq=[z['methods'][m]['equal_steps']['per_10k'][0] for z in d['windows'].values()]
        print(f'| {labels[m]} | '+' | '.join(f'{x:.3f}' for x in [*seq,*v['equal_steps']['per_10k'][1:3]])+' |')
    print('\n## 最后一千轮的时长和权重\n')
    print('| 开局表来源 | 平均步数 | 每万开局失败 | 每万开局有效失败 | 每万步失败 | 每万步有效失败 | 步权重有效比例 | 合并各时段的每万步失败 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for m,v in last.items():
        x=v['equal_steps']
        print(f'| {labels[m]} | {x["length"]:.2f} | {x["per_10k_draws"][0]:.2f} | {x["per_10k_draws"][3]:.2f} | '
              f'{x["per_10k"][0]:.3f} | {x["per_10k"][3]:.3f} | '
              f'{x["step_ess"]:.2%} | {v["pooled"]["per_10k"][0]:.3f} |')
    print('\n有效失败指按失败权重计算的有效样本数。对齐每段步数后，把每万开局的有效失败数除以平均步数，'
          '就得到每万步的有效失败数。后者同时受抽样权重和局长影响。两列取自同一份分段估计。\n')
    print('每次有任一开局表更新，就划出一段。设均匀概率为 $u$，开局概率为 $q$，'
          '局长为 $T$，失败标记为 $F$。每段预算 $B$ 取保留的均匀开局实际消耗的总步数。'
          '用 $c=B/\\sum (q/u)T$ 对齐，令 $a=cq/u$。把各段的 $\\sum aF$ 相加后除以总预算，再乘一万。'
          '末列先合并各段，直接用 $10^4\\sum(q/u)F/\\sum(q/u)T$ 检查口径影响。\n')
    print('训练的五任务等权目标为 $p$，令 $w=p/q$。失败权重的有效样本数按 '
          '$(\\sum aFw)^2/\\sum aFw^2$ 估计，再折算至一万步。步权重有效比例按 '
          '$(\\sum aTw)^2/[(\\sum aT)(\\sum aTw^2)]$ 估计。两者只描述权重集中程度。'
          '同一局内的步和重复的初态可能相关，这些数不能当作独立样本量或 PPO 梯度方差。\n')
    print('这些估计固定均匀训练的行为和记录到的局长。它们忽略重采样后策略的变化，也没有复制分支。'
          '来自分裂组的表只代表该组在相应时段生成的初态概率。'
          '实际训练的失败数量和来源见[完整轨迹统计](GLOBAL_DIVERSITY_CN.md)。本表不参与筛选。\n')
    print('[分段明细](uniformBudget63.json) · [计算](uniform_budget.py) · [边界测试](test_uniform_budget.py)')


if __name__=='__main__':
    root=Path(sys.argv[1])
    if sys.argv[2]=='compute':
        assert len(sys.argv)==4
        print(json.dumps(run(root,Path(sys.argv[3])),indent=2,allow_nan=False))
    else:
        assert sys.argv[2:] == ['render']
        render(root)
