"""Compare complete PPO updates at matched projection. No training changes."""
from hashlib import sha256
from pathlib import Path
import json
import sys
import numpy as np
from balance_update_stats import run,allmeans,measures,DRAW,SEED


def simultaneous(values,draws=DRAW):
    full,*deleted=np.stack(list(values.values()),axis=1)
    leave=np.asarray(deleted)
    n=len(leave)
    assert n>=4 and np.isfinite(full).all() and np.isfinite(leave).all()
    z=-(n-1)*(leave-leave.mean(0))
    norm=np.linalg.norm(z,axis=0)
    assert np.all(norm>0)
    se=norm/np.sqrt(n*(n-1))
    g=np.random.default_rng(SEED).standard_normal((draws,n))
    c=float(np.quantile(np.max(np.abs(g@(z/norm)),axis=1),.95))
    table={k:dict(point=float(x),se=float(s),lo=float(x-c*s),hi=float(x+c*s))
           for k,x,s in zip(values,full,se,strict=True)}
    return dict(critical=c,seed=SEED,draws=draws,n=n,rows=table)


def scores(g,v):
    assert g.shape==(len(v),3,3) and v.shape==(len(g),3)
    assert np.isfinite(g).all() and np.isfinite(v).all() and (v>0).all()
    np.testing.assert_allclose(g,np.swapaxes(g,1,2),rtol=1.e-10,atol=1.e-14)
    out={}
    ratios={}
    for k,key in enumerate('CR'):
        h=v[:,k]
        p,q,b=g[:,k,k]/h,(g[:,k,2]+g[:,2,k])/(2*h),g[:,2,2]/h
        t=v[:,2]/h
        dv=t*p*p-q*q
        dm=(t+b)*p*p-(1+p)*q*q
        np.testing.assert_allclose(dm-dv,p*p*(b-2*q+p)-p*(q-p)**2,atol=5.e-14,rtol=1.e-8)
        for name,x in zip(('p','q','delta','variance','mse'),(p,q,q-p,dv,dm),strict=True):
            out[key+'_'+name]=x
        ratios[key]=dict(b=float(b[0]),t=float(t[0]))
    return out,ratios


def calculate(rows):
    data=[np.stack([v[k] for v in rows]) for k in ('self','other','order','dispersion','second')]
    d,o,order,dispersion,second=data
    main,pieces=measures(*data)
    n=len(d)
    s=o.sum(0)
    g=np.concatenate([s[None]/(n*(n-1)),(s-o-o.transpose(0,2,1))/((n-1)*(n-2))])
    v=allmeans(second)-np.diagonal(g,axis1=1,axis2=2)
    np.testing.assert_allclose(pieces['variance'],v[0],rtol=1e-12)
    z,extra=scores(g,v)
    for k,key in enumerate('CR'):
        p=z[key+'_p']
        q=z[key+'_q']
        b=g[:,2,2]/v[:,k]
        np.testing.assert_allclose(100*(p+b-2*q),main['B'+key+'_bias2'],atol=1e-10)
    return z,extra


def report(path):
    raw=path/'updateGram97formal.json'
    ref=path/'updateResults97.json'
    old=json.loads(ref.read_bytes())
    assert old==run(raw)
    z,ratios=calculate(json.loads(raw.read_bytes())['rows'])
    assert len(z)==10 and all(len(v)==97 for v in z.values())
    x=simultaneous(z)
    for key,r in ratios.items():
        rows=x['rows']
        r['valid']=bool(min(rows[key+'_'+k]['lo'] for k in ('p','q'))>0)
        if r['valid']:
            p,q=(rows[key+'_'+k]['point'] for k in ('p','q'))
            r.update(projection=q/p,variance_change=100*rows[key+'_variance']['point']/(q*q),
                     mse_change=100*rows[key+'_mse']['point']/(q*q),
                     certified=all(rows[key+'_'+k]['hi']<0 for k in ('variance','mse')))
    return dict(**x,ratios=ratios,raw=old['source'],primary=sha256(ref.read_bytes()).hexdigest())


def note(root):
    x=json.loads((root/'updateProjection97.json').read_bytes())
    assert x==report(root)
    print('# 对齐平均更新方向上的投影后，平衡分组的方差如何变化')
    print('\n使用[完整更新的 96 个数据池](BALANCE_UPDATE_RESULT_CN.md)，平衡组分别与原时间顺序 C、随机分组 R 比较。这里的方向是包含旧动量和学习率调整的 20 步参数总增量。它不能单独表示新数据带来的梯度信号。离线换算不写回训练。')
    print('\n按不同池的平均参数增量两两做内积。对照均值平方、两组均值内积和平衡组均值平方分别记为 p、q、b，均除以对照方差。t 为平衡组方差与对照方差之比。若 p 和 q 都为正，将平衡组增量按 p/q 等比换算，其在对照均值方向的投影就与对照相同。')
    print('\n同投影后的相对方差变化乘 q²，得到 t p²−q²。再计入剩余均值偏移的平方，得到 (t+b)p²−(1+p)q²。两式相差 p²(b−2q+p)−p(q−p)²。用异池内积估计时，差值可能略为负，保留原值。')
    print('\n另为 10 项计算同时 95% 区间，整池留一、10,000 次高斯乘子。先查 p、q 的下界，再看两项判别式的上界是否低于零。\n')
    print('| 统计量 | 对原序 C | 对随机分组 R |\n|---|---:|---:|')
    def ci(u):
        return f"{u['point']:.6g} [{u['lo']:.6g}, {u['hi']:.6g}]"
    for k,l in [('p','p'),('q','q'),('delta','q−p'),('variance','方差判别式'),('mse','计偏移判别式')]:
        print('| '+l+' | '+' | '.join(ci(x['rows'][j+'_'+k]) for j in 'CR')+' |')
    for key,r in x['ratios'].items():
        print()
        if not r['valid']:
            print(f'相对 {key} 的 p、q 未同时确认正值，不能解释同投影比率。')
            continue
        up=all(x['rows'][key+'_'+k]['lo']>0 for k in ('variance','mse'))
        ans='两项降幅都得到支持。' if r['certified'] else ('两项均上升。' if up else '没有同时确认两项下降。')
        print(f"相对 {key}，换算前的平均投影倍率为 {r['projection']:.4f}。换算后方差变化 {r['variance_change']:+.2f}%，含偏移误差变化 {r['mse_change']:+.2f}%。{ans}")
    print('\n[数据与判据](updateProjection97.json) · [计算程序](balance_update_projection.py)')


if __name__=='__main__':
    root=Path(sys.argv[1])
    if len(sys.argv)==3:
        assert sys.argv[2]=='note'
        note(root)
    else:
        print(json.dumps(report(root),sort_keys=True,indent=2,allow_nan=False))
