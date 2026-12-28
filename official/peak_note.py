"""Check influence of the block with a negative local difference, retaining the full sample."""
from pathlib import Path
import sys,json
import numpy as np
from variance_stats import normalize,ratios
from uniform_cost import read,inputs,totals

TAGS=('动作敏感度','失败风险','预计净收益')
METRICS=('原始梯度','固定 Adam 分母')
TASKS=('大齿轮','16 毫米方销','12 毫米方销','8 毫米圆杆','RJ45')


def held(x):
    return np.r_[x.sum(0,keepdims=True),x.sum(0,keepdims=True)-x]


def check(rows,x,records):
    assert len(rows)==sum(r['union'] for r in records)==602
    assert len({(r['rank'],r['tick'],r['src']) for r in rows})==len(rows)
    use=np.asarray([r['use'] for r in rows])
    width=len(rows)
    assert use.shape==(width,3) and use.dtype==np.bool_ and use.any(1).all()
    t=np.array([r['steps'] for r in rows])
    gain=np.array([r['gain'] for r in rows])
    assert t.shape==gain.shape==(width,2) and np.isfinite(gain).all()
    for i,r in enumerate(rows):
        assert r['rank'] in (0,1) and r['tick'] in (352,360,368,376)
        assert 0<=r['src']<4096 and 8<=r['age']<=128 and 0<=r['task']<5 and 0.<r['weight']<2.097
        assert t[i].min()>=1 and t[i].max()+r['age']<=350
    for k,b in enumerate(records):
        keep=np.array([r['rank']==k for r in rows])
        assert keep.sum()==b['union'] and use[keep].sum(0).tolist()==b['counts']
    np.testing.assert_allclose(use.T@np.c_[t.mean(1),gain],x[5:].reshape(3,3),rtol=1.e-12,atol=0.)
    return gain,use


def render(root):
    x,u,sig,_,_=inputs(root,'formal')
    source,f=read(root/'fv94formal.json')
    single,g=read(root/'peak94detail.json')
    assert sig==f==single['input'] and g=='8742bbdc29c4da4f19274a3a8440660c4cb0e9ed064317e578682e73834e7ec5'
    _,gross,_,_=ratios(normalize(x))
    i=52196-52100
    assert np.argwhere(gross>=1.).tolist()==[[i,1,1],[i,1,2]]
    records=source['records'][2*i:2*i+2]
    assert [(b['index'],b['rank']) for b in records]==[(52196,0),(52196,1)]
    rows=single['data']
    gain,use=check(rows,x[i],records)
    j=int(gain[:,1].argmax())
    r=rows[j]
    assert r['use']==[False,True,True]
    print('# 同一对长后缀对方差估计有多大影响？')
    print()
    print('统一参照核验时发现一个批次需要单独解释。下面是看到数据后做的影响检查。[主表](FOCUS_VARIANCE_RESULT_CN.md)和[均匀开局对照](UNIFORM_COST_RESULT_CN.md)均保留全部 288 批。')
    print()
    print(f"固定 Adam 分母后，第 52,196 批按风险和按预计净收益选源的节省估计，分别是本批独立参照波动的 {gross[i,1,1]:.3f} 和 {gross[i,1,2]:.3f} 倍。节省来自 {int(x[i,4]):,} 个候选新开局，参照来自另 {int(x[i,0]):,} 局。两组相减在单批上可能为负。先合计再计算比值，全样本和登记的每一次重抽都通过正性检查。")
    print()
    print(f"在固定 Adam 分母下，本批两份名单的最大值来自同一个{TASKS[r['task']]}开局。卡内编号 {r['rank']}，第 {r['tick']} 步，原道 {r['src']}，已走 {r['age']} 步，权重 {r['weight']:.4f}。两条后续又走了 {r['steps'][0]} 和 {r['steps'][1]} 步。以下占比仅指毛节省分子。")
    print()
    print('| 尺度 | 规则 | 这一对占本批 | 这一对占全部 | 本批占全部 |')
    print('|---|---|---:|---:|---:|')
    for a,label in enumerate(METRICS):
        for k in (1,2):
            amount=x[:,6+a+3*k]
            print(f'| {label} | {TAGS[k]} | {gain[j,a]/amount[i]:.3%} | {gain[j,a]/amount.sum():.3%} | {amount[i]/amount.sum():.3%} |')
    print()
    print('## 每次去掉一个完整双卡批')
    print()
    print('表内是等步数方差相对各自参照的变化。最小和最大按全部 288 种删除结果取值，不是置信区间。两种参照均重算分子和分母。')
    print()
    print('| 参照 | 尺度 | 规则 | 全部 | 仅去第 52,196 批 | 去一批最小值 | 去一批最大值 |')
    print('|---|---|---|---:|---:|---:|---:|')
    full=held(x)
    eq=ratios(normalize(full))[2]
    other=totals(full,held(u))[0][:,:,1:]
    for base,m in [('现表不分裂',eq),('均匀开局不分裂',other)]:
        same=np.argsort(m,axis=-1)
        assert np.all(same==same[0])
        for a,label in enumerate(METRICS):
            for k,tag in enumerate(TAGS):
                row=m[:,a,k]
                print(f'| {base} | {label} | {tag} | {row[0]:+.3%} | {row[i+1]:+.3%} | {row[1:].min():+.3%} | {row[1:].max():+.3%} |')
    print()
    print('逐一去掉任一批，三种选法的点估计排序都保持。这个检查只回答结果对单批是否敏感，并不能排除更罕见的大值，也不说明训练曲线会如何变化。')
    print()
    print('[当批去重后 602 对记录](peak94detail.json) · [提取](peak_read.py) · [复算](peak_note.py) · [全体逐批汇总](fv94formal.json)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
