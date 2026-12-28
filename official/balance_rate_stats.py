"""Supplementary adjustment at the only level with stored update vectors, one pool and method."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np
from balance_update_stats import allmeans,measures,run
from balance_update_projection import simultaneous


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def adjust(rows,grams,ref):
    rate=np.array([v['rates'] for v in grams],float)
    f=np.array([v['factor'] for v in grams],float)
    assert rate.shape==(len(rows),3,4,2) and f.shape==(len(rows),3)
    assert np.min(rate)>0 and np.isfinite(rate).all() and ref>0 and np.min(f)>0
    assert [v['index'] for v in grams]==[v['index'] for v in rows]
    np.testing.assert_allclose(rate.mean((2,3))*f,ref,rtol=1e-12)
    np.testing.assert_allclose(rate.mean((2,3)),np.array([r['rates'] for r in rows]).sum(-1),rtol=1e-12)
    data=[np.stack([r[k] for r in rows]) for k in ('self','other','order','dispersion','second')]
    ori,original=measures(*data)
    data[0]=data[0]*f[:,:,None]*f[:,None,:]
    data[1]=np.array([r['other'] for r in grams])
    for k in range(2,5):
        data[k]=data[k]*f**2
    change,after=measures(*data)
    h=rate.mean((2,3))
    s=(rate**2).mean((2,3))
    u=allmeans(h)
    w=allmeans(s)
    r=allmeans(h*h)
    assert np.all(w>=r-1e-20)
    out={}
    for k,j in enumerate('CR'):
        header='B'+j+'_'
        out[header+'rate']=100*(u[:,2]/u[:,k]-1)
        out[header+'rate2']=100*(w[:,2]/w[:,k]-1)
        out[header+'pool2']=100*(r[:,2]/r[:,k]-1)
        for x in ('variance','mse','group','pool','permutation'):
            out[header+x]=change[header+x]
        out[header+'gap']=change[header+'variance']-ori[header+'variance']
    info=dict(mean=u[0].tolist(),mean_square=w[0].tolist(),square_mean_by_pool=r[0].tolist(),
              before=original,after=after)
    return out,info


def report(root):
    base=root/'updateGram97formal.json'
    extra=root/'updateRateGram97.json'
    ref=json.loads((root/'updateResults97.json').read_bytes())
    assert run(base)==ref
    data=json.loads(base.read_bytes())
    x=json.loads(extra.read_bytes())
    assert x['source']==digest(base)==ref['source'] and len(data['rows'])==len(x['rows'])==96
    assert all(x['reference']==20*t['lr'] for t in data['rows'])
    z,info=adjust(data['rows'],x['rows'],x['reference'])
    assert len(z)==18
    return dict(source=x['source'],other=digest(extra),reference=x['reference'],info=info,**simultaneous(z))


def note(root):
    raw=json.loads((root/'updateRateStats97.json').read_bytes())
    assert raw==report(root)
    print('# 平衡分组在一次更新中实际用了多大的学习率\n')
    print('复用[原来的 96 池回放](BALANCE_UPDATE_RESULT_CN.md)。这里对已经得到的参数增量做描述性换算。保持全部训练设置，未重算参数路径，无法据此确定学习率调整的因果作用。\n')
    print('每次从头还原模型和优化器，记 h 为 20 个小步在优化器执行时的实际学习率之和。每池每种分组有四份数据，每份打乱两次。将这八次 h 取平均，记为 H。两张卡同步更新，不重复计数。\n')
    print('| 取数 | 每步平均学习率 | h 的均方根 | H 的均方根 | 原参数方差 | 换算后方差 |')
    print('|---|---:|---:|---:|---:|---:|')
    t=raw['info']
    for i,m in enumerate(('原序 C','随机 R','平衡 B')):
        v=[t['mean'][i]/20,t['mean_square'][i]**.5,t['square_mean_by_pool'][i]**.5,t['before']['variance'][i],t['after']['variance'][i]]
        print('| '+m+' | '+' | '.join(f'{x:.7g}' for x in v)+' |')
    print('\n每池每种分组的八次参数增量统一乘以 20 倍起始学习率除以 H。保存的全维参数向量是八次均值，其余是池内二阶矩。因此能对齐各池的 H，不能逐次对齐 h，更不能还原固定学习率训练。重新计算跨池内积，不将原方差直接除以总体均值的平方。换算后各组的平均更新方向和幅度也可能变化。\n')
    print('以下按 96 池整体留一，10,000 次共同高斯乘子，对 18 项合算 95% 同时区间。相对变化以各自对照为分母。三项来源均除以换算后对应对照总方差。差值行用百分点。\n')
    print('| 平衡分组与对照的比较 | 对原序 C | 对随机 R |')
    print('|---|---:|---:|')
    def ci(x):
        return f"{x['point']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]"
    for k,l in (('rate','平均学习率变化，%'),('rate2','h² 的均值变化，%'),('pool2','H² 的均值变化，%'),
                ('variance','换算后参数增量方差变化，%'),('mse','计入平均偏移平方，%'),
                ('pool','方差来源 · 换池，百分点'),('group','方差来源 · 选组，百分点'),('permutation','方差来源 · 打乱，百分点'),
                ('gap','换算后方差变化率减原变化率，百分点')):
        print('| '+l+' | '+' | '.join(ci(raw['rows']['B'+j+'_'+k]) for j in 'CR')+' |')
    print()
    for j in 'CR':
        u=raw['rows']['B'+j+'_variance']
        dec='波动仍较大' if u['lo']>0 else ('波动较小' if u['hi']<0 else '没有分出高低')
        print(f"相对 {j}，按每池平均累计学习率换算后，方差变化 {u['point']:+.2f}%，{dec}。")
    print('\n同池八次的学习率差异、每一步的方向和自适应调整都仍在。数值变化不能当作其中任一机制的贡献。')
    print('\n[汇总](updateRateStats97.json) · [逐池学习率与异池内积](updateRateGram97.json) · [归档读取](balance_rate_gram.py) · [统计](balance_rate_stats.py)')


if __name__=='__main__':
    work=Path(sys.argv[1])
    if len(sys.argv)==2:
        print(json.dumps(report(work),allow_nan=False,sort_keys=True,indent=2))
    else:
        assert sys.argv[2:]==['note']
        note(work)
