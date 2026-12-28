"""A summary of bounds on the observed pools, kept separate from actual PPO measurements."""
from pathlib import Path
import sys
import numpy as np
from dense_stage_note import read,heading,row
from column_floor import PIN,N,T,STEPS,MODES

NAMES=['保持失败次数','另保留两项失败权重统计','再保留至少九成原失败片段','固定全部原失败片段']


def check(root):
    z=read(root/'columnFloor97.json')
    g=read(root/'energyGram97formal.json',PIN)
    a=read(root/'energyResults97.json')
    assert z['source']==PIN==a['source'] and z['modes']==list(MODES)
    assert (z['n'],z['t'],z['knots'])==(N,T,STEPS+1) and len(z['data'])==192
    assert a['codes']=='CBE' and a['n']==96
    assert [v['index'] for v in g['rows']]==list(range(978000,978096))
    for i,v in enumerate(z['data']):
        assert (v['index'],v['rank'])==(978000+i//2,i%2)
        card=g['rows'][i//2]['cards'][i%2]
        assert len(v['rows'])==4
        for j,line in enumerate(v['rows']):
            p=card['selection']['groups'][j]
            assert line['b'][2]==line['e'][2]
            np.testing.assert_allclose([line['b'][0],line['e'][0]],
                                       [p['original_energy'],p['final_energy']],rtol=1.e-10)
        k=np.arange(5)
        total=np.array([[h['energy'],sum(h['mass'])] for h in card['coverage']])
        arr=np.array([np.sum([r[u] for r in v['rows']],0) for u in ('b','e')])
        np.testing.assert_allclose(arr[:,[0,3]],np.stack([total.sum(0),k@total]),rtol=1.e-10)
    return reduce(z),a


def reduce(z):
    info=[v for p in z['data'] for v in p['rows']]
    b,e=[np.array([v[k] for v in info]) for k in ('b','e')]
    lo=np.array([v['bounds'] for v in info])
    assert b.shape==e.shape==(768,5) and lo.shape==(768,4,4)
    assert np.isfinite(lo).all() and np.all(lo>=0)
    assert (b[:,0]>=b[:,1]).all() and (e[:,0]>=e[:,1]).all()
    assert np.array_equal(b[:,2],e[:,2])
    assert np.all(np.diff(lo[:,:,0],axis=1)>=-b[:,[0]]*1.e-5)
    assert (lo[:,:,0]<=b[:,[0]]*(1+1.e-5)).all() and (lo[:,0,0]<=e[:,0]*(1+1.e-5)).all()
    assert (lo[:,:,1]<=lo[:,:,0]+b[:,[0]]*1.e-5).all()
    assert (lo[:,:,1]<=lo[:,:,2]+b[:,[0]]*1.e-5).all()
    assert (lo[:,3,0]>=b[:,1]-b[:,0]*1.e-5).all()
    raw=b[:,0].sum()
    # 96 independent pools, four group labels, two cards, and (1/2)^2 per card.
    scale=3/(N*T*(N*T-1))/(96*4*4)
    return dict(b=b.sum(0),e=e.sum(0),cost=lo.sum(0),raw=raw,conversion=scale,
                ratios=lo.sum(0)/raw,slots=4*96*2*N)


def report(result,a):
    b,e,raw,frac=[result[k] for k in ('b','e','raw','ratios')]
    effect=(b[1]-e[1])/(b[0]-e[0])
    force=frac[-1,0]
    print('# 降低小批波动时，能不能保留所有失败片段？\n')
    print(f"把含失败终止的片段固定在原组，仅改变其余片段，行梯度平方和至少剩 **{force:.2%}**。保持失败次数分布，同时保持两项失败权重统计接近原组，允许换掉具体片段，下界为 **{frac[1,0]:.2%}**。下界低只表示这个限制没有排除更小值，不保证实际名单能达到。\n")
    print('## 已执行的选择把哪部分降下来了？\n')
    print(f"原分组中只有 {b[2]/result['slots']:.2%} 的候选片段含失败终止，却占行平方和的 {b[1]/raw:.2%}。从 B 换成 E，总行平方和下降 {1-e[0]/raw:.2%}，其中 {effect:.2%} 的减少来自含失败终止的片段。每组失败终止次数的分布不变，入选失败片段的权重合计变化 {e[3]/b[3]-1:+.2%}，按片段汇总的失败权重平方和变化 {e[4]/b[4]-1:+.2%}。\n")
    heading(['选择方式','含失败终止','其余片段','合计'])
    for tag,v in zip(('平衡分组 B','交换片段 E'),(b,e),strict=True):
        row([tag,*[f'{x/raw:.2%}' for x in (v[1],v[0]-v[1],v[0])]])
    print('\n分母均为原分组的总行平方和。每条片段 32 步，片段内看不到失败终止，也可能含有随后才失败的动作。这里按片段分类，与按完整局的成败拆分不同。\n')
    print('## 同一批候选、四种限制\n')
    heading(['允许的选择','行平方和下界','中心化离差下界','标量放松数值余隙','双卡打乱方差下界'])
    for label,(p,q,r,_),v in zip(NAMES,frac,result['cost'],strict=True):
        row([label,f'{p:.3%}',f'{q:.3%}',f'{(r-q)*100:.3f} 个百分点',f"{v[1]*result['conversion']:.5f}"])
    print('\n前两列都除以同一个未扣均值的原分组总行平方和。第三列是标量问题中可行分数解与下界之差，不能代表真实梯度的误差。第四列按每卡均匀不放回取四分之一，再对两卡取平均计算，只覆盖给定组后打乱的方差。八个统计容差沿用 E，失败权重两项分别限制在原 B 同组的 1% 以内。')
    p=a['pieces']
    threshold=p['mini'][0]/2-p['sweep'][2]-p['sweep'][0]*a['rows']['EC_bias2']['point']/100
    print(f"\n另看[按组重算标准化后的实测](ENERGY_RESULT_CN.md)，原顺序的小批方差是 {p['mini'][0]:.5f}，E 的打乱项为 {p['shuffle'][2]:.5f}。若 E 的整批误差不变，小批误差要减半，打乱项需降到 {threshold:.5f}。这组实测使用了不同的标准化分母，上表的界不能直接用于判定实测达标。")
    print('\n只复算已有 96 个双卡池，共 768 份选取问题。每组在各卡独立约束，各组名单可以重合。不包含优化器更新或新的实训，不能从标量下界推断梯度方向、成功率或严格无偏。')
    print('\n[限制和证明](COLUMN_FLOOR_CN.md) · [计算程序](column_floor.py) · [逐卡下界](columnFloor97.json) · [原始汇总](energyGram97formal.json)')


if __name__=='__main__':
    report(*check(Path(sys.argv[1])))
