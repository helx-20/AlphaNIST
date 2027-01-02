"""Bound a common nonnegative entropy coefficient along the observed paths."""
import numpy as np
from bridge_note import table,row


def minimax(p,h):
    p,h=(np.asarray(x,dtype='d') for x in (p,h))
    assert p.ndim==1 and p.shape==h.shape and len(p)>0
    assert np.isfinite([p,h]).all() and (h>=0).all()
    z=h>0
    r0=np.abs(p[~z]).max(initial=0.)
    if not z.any():
        return 0.,r0
    x,y=p[z],h[z]
    pair=np.abs(np.outer(x,y)-np.outer(y,x))/(y[:,None]+y[None,:])
    r=max(r0,(-x).max(),pair.max())
    left=max(0.,((x-r)/y).max())
    right=((x+r)/y).min()
    assert left<=right+1.e-10*max(1.,abs(left))
    np.testing.assert_allclose(np.abs(p-left*h).max(),r,rtol=1.e-10,atol=1.e-12)
    return left,r


def parts(rows,b):
    assert rows and all(t['positions']==4000 for t in rows)
    def mean(phase,key):
        v=np.array([r[phase][key] for r in rows],dtype='d')
        assert v.shape==(len(rows),8) and np.isfinite(v).all()
        return v.mean(axis=0)
    d={}
    for k in ['policy','entropy','assigned']:
        a=mean('all',k)
        f=mean('first',k)
        rest=(20*a-f)/19
        np.testing.assert_allclose((19*rest+f)/20,a,rtol=1.e-11,atol=1.e-13)
        d[k]=np.stack([a,f,rest])
    np.testing.assert_allclose(d['policy']-b*d['entropy'],d['assigned'],atol=2.e-12,rtol=1.e-11)
    assert d['entropy'].min()>=-1.e-12
    return d


def details(d,low,zero,label,beta):
    print('\n## 能否用同一个熵系数让八维都停在原处？\n')
    print('先看最初 200 轮。每轮第一次更新使用刚采到的那一池数据，后 19 次更新沿用该池和优势，但重新计算策略、概率比和抽样权重。下表是全池策略导数，尚未扣除熵项。后 19 次的均值等于（20 × 全部均值 − 首次均值）÷ 19。比较两列可以看到同一池内的变化，不能把差值都归到截断或某一步上。\n')
    table('方法','熵系数','第四维首次 P','后 19 次 P','20 次平均 P','扣熵后','其余七维扣熵后为正的维数')
    for pair in zip(zero,low,strict=True):
        for v in pair:
            m=parts(d[v]['pressure']['windows'][:1],float(beta[v]))
            a,f,g=m['policy'][:,3]
            z=m['assigned'][0]
            row(label[v],beta[v],*(f'{x:+.6f}' for x in (f,g,a,z[3])),str((np.delete(z,3)>0).sum()))
    print('\n**一个共同系数能做到的最好程度**。把一段时间内观测到的八维平均导数 P、H 固定下来，选一个非负系数 b，使八维里最大的 |Pᵢ − bHᵢ| 尽可能小。「最小残差」如果大于零，说明一个共同系数无法同时抵消八维的平均导数。若最优解不止一个，列最小的 b。残差单位与 P 相同。')
    print('\n当 Hᵢ > 0 时，要求残差不超过 t，等价于 b 落在 [(Pᵢ − t)/Hᵢ, (Pᵢ + t)/Hᵢ]。所有区间必须与非负半轴有公共交点。对比每对左右端点，最小 t 即 0、各项 −Pᵢ、Hᵢ 为零时的 |Pᵢ| 和所有正分母项 |PᵢHⱼ − PⱼHᵢ|/(Hᵢ + Hⱼ) 中的最大值。\n')
    table('方法','系数','续训轮次','第四维 P','其他七维 P 均值','当前最大残差','最优 b','最小残差','主限制维度')
    for pair in zip(zero,low,strict=True):
        for v in pair:
            w=d[v]['pressure']['windows']
            for start in sorted({0,4,len(w)-1}):
                t=parts(w[start:start+1],float(beta[v]))
                p=t['policy'][0]
                h=t['entropy'][0]
                old=np.abs(t['assigned'][0]).max()
                b,r=minimax(p,h)
                assert old>=r-1.e-11
                hit=np.flatnonzero(np.isclose(np.abs(p-b*h),r,atol=1.e-12,rtol=1.e-9))+1
                row(label[v],beta[v],f'{start*200+1}–{(start+1)*200}',f'{p[3]:+.6f}',
                    f'{np.delete(p,3).mean():+.6f}',f'{old:.6f}',f'{b:.6f}',f'{r:.6f}','、'.join(map(str,hit)))
    print('\n若第四维的 P 为负，任何非负系数都不能消除它的增噪压力。这里仅重新组合已走过路径上的两项平均导数，换系数重新训练会改变后续状态和策略。表中最优 b 不代表成功率最优，也不能预测 Adam 的最终平衡点。')
