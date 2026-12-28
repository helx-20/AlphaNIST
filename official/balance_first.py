"""Exploratory breakdown identified after the frozen-pool test. No re-use for gating."""
from pathlib import Path
import sys
import numpy as np
from balance_stats import split,CODES
from balance_note import get,verify


def levels(v):
    assert v.ndim==3 and v.shape[1:]==(2,3) and np.isfinite(v).all() and v.min()>0
    s,m=v[:,0,:],v[:,1,:]
    r=m-s
    assert r.min()>0
    out={k+'_resid':r[:,j] for j,k in enumerate(CODES)}
    for j,k in enumerate(CODES[:2]):
        out[k+'_full']=100*(s[:,2]-s[:,j])/m[:,j]
        out[k+'_shuffle']=100*(r[:,2]-r[:,j])/m[:,j]
        out[k+'_delta']=100*(m[:,2]-m[:,j])/m[:,j]
        np.testing.assert_allclose(out[k+'_full']+out[k+'_shuffle'],out[k+'_delta'],atol=1e-10)
        out[k+'_zero']=100*(1-r[:,2]/m[:,j])
        out[k+'_need']=100*(1-(.5*m[:,j]-s[:,2])/r[:,2])
    assert len(out)==13
    return out


def intervals(values,nrep=10000):
    raw=np.stack(list(values.values()),axis=1)
    x=raw[0]
    a=raw[1:]
    n=len(a)
    z=-(n-1)*(a-a.mean(0))
    norm=np.linalg.norm(z,axis=0)
    assert np.all(norm>0)
    se=norm/np.sqrt(n*(n-1))
    g=np.random.default_rng(974107).standard_normal((nrep,n))
    crit=np.quantile(np.max(np.abs(g@(z/norm)),axis=1),.95)
    return crit,{k:(p,p-crit*s,p+crit*s) for k,p,s in zip(values,x,se,strict=True)}


def inspect(root):
    r,d=get(root)
    verify(r,d)
    t,g,_=split(*(np.stack([v[k] for v in d['rows']]) for k in ('self','other','within')))
    vals=t+g
    for j,h in enumerate(('sweep','mini')):
        np.testing.assert_allclose(vals[0,j],r['pieces'][h]['total'])
    c,tab=intervals(levels(vals))
    for k in CODES[:2]:
        np.testing.assert_allclose(tab[k+'_delta'][0],r['rows']['mini_B'+k+'_variance']['point'])
    return vals[0],c,tab


def render(v,c,tab):
    def row(k,d=2,s='%'):
        p,l,h=tab[k]
        return f'{p:.{d}f}{s} [{l:.{d}f}, {h:.{d}f}]'
    print('# 为什么整批降了六成，第一小批只降约一成半\n')
    print('用[原有 96 个数据池](BALANCE_RESULT_CN.md)作补充分析。固定策略参数，在裁剪梯度范数和 Adam 更新前，'
          '每次把同一批的数据打乱、均分成四份。记四份梯度平均为 G，第一份为 g。给定这批数据，'
          '四份的位置可交换，所以第一份相对 G 的偏差与 G 的期望内积为零。两种方差的差值估计了随机打乱带来的额外波动。\n')
    print(r'$$\operatorname{trVar}(g)=\operatorname{trVar}(G)+E\|g-G\|^2.$$')
    print('\n| 取数方法 | 整批方差 | 首小批方差 | 额外波动及同时区间 |')
    print('|---|---:|---:|---:|')
    for i,(k,label) in enumerate(zip(CODES,['原序 C','随机分组 R','平衡分组 B'])):
        print(f'| {label} | {v[0,i]:.5f} | {v[1,i]:.5f} | {row(k+"_resid",5,"")} |')
    print('\n下表的前三项都除以各自对照的首小批方差。前两项之和等于第三项，负值为降低。'
          '第四项假设平衡组的额外波动维持原值，进一步把它的整批方差降到零。第五项则固定平衡组的整批方差，'
          '倒算要使首小批方差比对照低一半，平衡组的额外波动还要降多少，分母改为平衡组当前额外波动。\n')
    print('| 比较 | 整批变化 | 额外波动变化 | 首小批总变化 | 整批为零时的降幅 | 额外波动所需降幅 |')
    print('|---|---:|---:|---:|---:|---:|')
    for k in CODES[:2]:
        print('| B 对 '+k+' | '+' | '.join(row(k+'_'+u) for u in ('full','shuffle','delta','zero','need'))+' |')
    print('\n若每卡 n 行，条件于该卡每行的固定贡献向量，首小批均值在不放回抽 n/4 行时的条件方差迹，'
          '等于每行相对卡均值的平均平方距离乘 3/(n−1)。两卡独立打乱后取均值，两卡的这项相加再除以四。'
          '整批的贡献总和平衡，仍可能同时包含很大的正负贡献。这里用实测总方差差值估计额外项，'
          '未把某次打乱的首小批当作四份的条件平均。')
    print(f'\n两个倒算只用于辨别瓶颈，不能作为其他数据分布或连续 20 步 PPO 更新的上限。'
          f'探索性 13 项以整池为单位同时留一，10,000 组高斯乘子、种子 974107，95% 临界倍数 {c:.6f}。'
          '这是原试验读数后提出的分解，不影响原登记的 18 项检验。')


if __name__=='__main__':
    render(*inspect(Path(sys.argv[1])))
