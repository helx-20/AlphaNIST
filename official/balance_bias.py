"""Check the conditional gradient means directly, with no cancellation between pools."""
from pathlib import Path
import numpy as np
import sys
from balance_note import get,verify
from balance_stats import split


def family(d,o,w):
    t,g,m=split(d,o,w)
    v=t[:,0]+g[:,0]
    inner=m[:,0]
    out={}
    for j,k in enumerate('CR'):
        a=d[:,0]
        x=a[:,2,2]+a[:,j,j]-a[:,2,j]-a[:,j,2]
        assert np.isfinite(x).all() and np.min(x)>=-1e-12
        r=np.r_[x.mean(),(x.sum()-x)/(len(x)-1)]
        signal=inner[:,j,j]
        assert min(signal)>0 and min(v[:,j])>0
        out[k+'_abs']=r
        out[k+'_rel']=100*r/v[:,j]
        out[k+'_norm']=100*np.sqrt(np.maximum(r,0)/signal)
        out[k+'_projection']=100*(inner[:,2,j]/signal-1)
    return out


def summary(rows):
    args=[np.stack([v[k] for v in rows]) for k in ('self','other','within')]
    vals=family(*args)
    c,tab=intervals(vals)
    n=len(rows)
    d,o=args[:2]
    # Exact squared discrepancy between two conditional means averaged over this finite sample.
    a=(d[:,0]+o[:,0]).sum(0)/(n*n)
    empirical=[a[2,2]+a[j,j]-a[2,j]-a[j,2] for j in (0,1)]
    for j,k in enumerate('CR'):
        assert -1e-13<=empirical[j]<=vals[k+'_abs'][0]+1e-13
    return c,tab,empirical


def intervals(values,nrep=10000):
    raw=np.stack(list(values.values()),axis=1)
    x=raw[0]
    a=raw[1:]
    n=len(a)
    z=-(n-1)*(a-a.mean(0))
    norm=np.linalg.norm(z,axis=0)
    assert np.all(norm>0)
    se=norm/np.sqrt(n*(n-1))
    g=np.random.default_rng(974109).standard_normal((nrep,n))
    crit=np.quantile(np.max(np.abs(g@(z/norm)),axis=1),.95)
    return crit,{k:(p,p-crit*s,p+crit*s) for k,p,s in zip(values,x,se,strict=True)}


def render(root):
    r,d=get(root)
    verify(r,d)
    c,t,e=summary(d['rows'])
    def ci(k,n,s=''):
        x,l,h=t[k]
        return f'{x:.{n}f}{s} [{l:.{n}f}, {h:.{n}f}]'
    print('# 等概率抽一组后，梯度的期望变了多少\n')
    print('平衡分组 B 会先看数据再分组。每条 32 步片段只属于一组，按组均匀抽取后，入选概率仍为四分之一。'
          '给定候选池，若每条片段的梯度贡献固定，四个等大组的均值再取平均恰好是全池均值。这个等式对任意分法成立。'
          '原 PPO 在每个入选组里重算优势标准化和权重分母，片段贡献会变。以下直接看真实分组后的条件期望差。\n')
    print('固定每个池，先对四组整批梯度求平均，再用 B 的平均减去相应对照的平均，记为 δ。'
          '逐池平方后求平均不允许正负方向互相抵消。由 Jensen 不等式，\n')
    print(r'$$\|E\delta\|^2\le E\|\delta\|^2.$$')
    print('\n| 对照 | 池内均值差平方的平均 | 除以对照总方差 | 均值差范数上界相对对照信号的估计 | 沿对照均值方向的变化 |')
    print('|---|---:|---:|---:|---:|')
    for k,name in zip('CR',('原序 C','随机分组 R'),strict=True):
        print(f'| {name} | {ci(k+"_abs",7)} | {ci(k+"_rel",5,"%")} | {ci(k+"_norm",3,"%")} | {ci(k+"_projection",3,"%")} |')
    print('\n第四列为均方根差除以对照的总体平均梯度范数，分母的平方用不同池之间的内积估计。'
          '第五列是分组后的总体平均梯度在对照总体均值上的投影系数减一，分子也用不同池内积估计。'
          '比较对象都是按各自数据标准化后的整批梯度。')
    print(f'\n仅对这 96 个池全部等权，先跨池求平均再平方的实测值为 {e[0]:.7g}、{e[1]:.7g}。'
          '这个有限池结果包含抽样误差。原主表用异池内积去除了均值差平方中的抽样贡献，'
          '但真偏移接近零时，一阶留一方法可能估不准这项的区间，不能把那个区间当作严格等价界。')
    print(f'\n本表是独立于原判据的事后核对。仍用原 96 池，8 项同时留一、10,000 次共同高斯乘子、种子 974109，'
          f'近似 95% 同时临界倍数 {c:.6f}。区间及上界的估计均有抽样不确定性。范围仅限固定 84,000 轮模型下的批次选择，'
          '不能用来保证归一化、优化器及多轮采集反馈后的严格无偏性。')
    print('\n[原试验](BALANCE_RESULT_CN.md) · [逐池内积](balanceGram97formal.json) · [复算](balance_bias.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
