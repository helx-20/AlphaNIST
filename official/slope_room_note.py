"""Generate the slope resolution supplement from committed contrasts and counts."""
from pathlib import Path
from hashlib import sha256
import sys,json
import numpy as np
from slope_room_stats import TABLES,FACTORS,AGES,KEYS,SEED,REPS,SIZES

TITLE={'dynamic':'动态风险表','fixed':'固定逐槽表'}
LABELS=['不分裂','分裂','分裂 − 不分裂','分裂 − 1.05 × 不分裂','分裂 − 1.25 × 不分裂','分裂 − 2 × 不分裂']


def check(folder):
    obj=json.loads((folder/'slopeRoom76.json').read_bytes())
    files=obj['files']
    assert set(files)=={'fixedCross80.json','sprintFull80.json','fixedFull80.json'}
    for name,h in files.items():
        assert sha256((folder/name).read_bytes()).hexdigest()==h
    src=json.loads((folder/'fixedCross80.json').read_bytes())['statistics']
    assert obj['arms']==src['arms']==['P','S','Q','T']
    x=obj['statistics']
    assert x['seed']==SEED and x['reps']==REPS and x['clusters']==list(SIZES)
    assert x['counts']==src['counts'] and x['factors']==list(FACTORS) and x['ages']==list(AGES)
    assert x['family']==x['defined']==12 and list(x['rows'])==list(KEYS)
    assert np.isfinite(x['critical']) and x['critical']>0
    age=np.array(AGES)
    arr=np.asarray(x['counts'])/1024.
    assert arr.shape==(8,4)
    for j,k in enumerate(KEYS):
        r=x['rows'][k]
        a,b=arr[:,2*(j//6):2*(j//6)+2].T
        z=[a,b]+[b-p*a for p in FACTORS]
        y=z[j%6]
        assert r['se']>0 and abs(r['half']-x['critical']*r['se'])<1.e-11
        np.testing.assert_allclose(r['joint'],r['pp']+r['half']*np.array([-1.,1.]),atol=1.e-11,rtol=0)
        for drop,est in zip([None,*AGES],[r['pp'],*r['omit']],strict=True):
            use=age>0 if drop is None else age!=drop
            v=np.linalg.lstsq(np.column_stack((np.ones(use.sum()),age[use]-72)),y[use],rcond=None)[0]
            assert abs(est-v[1])<1.e-10
    return x


def span(v):
    return f'[{float(v[0]):+.5f}, {float(v[1]):+.5f}]'


def render(x):
    r=x['rows']
    a,b=[r[t+'_d100']['half'] for t in TABLES]
    covers=lambda n:all(r[t+n]['joint'][0]<=0<=r[t+n]['joint'][1] for t in TABLES)
    headline='两套开局表下，分裂带来的斜率差都分不清方向。' if covers('_d100') else '至少一套开局表下，斜率差的区间不含零。'
    five='两组对照都无法区分分裂后斜率持平还是提高 5%。这也不能作为分裂带来改善的证据。' if covers('_d100') and covers('_d105') else '各组的斜率差和倍率对照见下表。'
    lines=['# 八个检查点能分辨多大的斜率差','',
           f'**{headline}** 以百分点每千轮计，动态表的差值区间半宽为 {a:.5f}，固定表为 {b:.5f}。{five}','',
           '这是看过两组成绩后的分辨力检查。两条不分裂曲线本身涨幅很小。下表只拿它们的实测斜率作量级参照。假设提高 5% 指斜率乘以 1.05，与梯度方差的变化没有换算关系。','',
           '|开局表|不分裂斜率|斜率提高 5% 对应的增量|提高 25% 对应的增量|实测斜率差|差值同时区间半宽|',
           '|---|---:|---:|---:|---:|---:|']
    for name in TABLES:
        p=r[name+'_base']['pp']
        d=r[name+'_d100']
        lines.append(f'|{TITLE[name]}|{p:+.5f}|{.05*p:+.5f}|{.25*p:+.5f}|{d["pp"]:+.5f}|{d["half"]:.5f}|')
    lines+=['','## 直接比较斜率','',
            '每个检查点测 102,400 局，五任务等权，模型各用自身的推理噪声。使用 73 至 80 千轮的八个点，拟合带截距的直线。72 千轮为共同起点，不参加拟合。斜率与下表各项差均用百分点每千轮表示。','',
            '设分裂和不分裂的斜率依次为 $b_s$、$b_p$，假设倍率为 $k$。每次重抽后直接计算 $b_s-k b_p$，所以基准斜率的误差也会按倍率进入差值。区间包含零，只说明这批记录无法排除该等式。基准斜率可能接近零，不能直接相除来估算加速倍数。','',
            '|开局表|量|估计|标准误|12 项同时 95% 区间|依次去掉一个点后的范围|','|---|---|---:|---:|---:|---:|']
    for i,k in enumerate(KEYS):
        v=r[k]
        line=f'|{TITLE[TABLES[i//6]]}|{LABELS[i%6]}|{v["pp"]:+.5f}|{v["se"]:.5f}|{span(v["joint"])}|'
        lines.append(line+span([min(v["omit"]),max(v["omit"])])+'|')
    lines+=['','末列逐次去掉一个检查点，保留其余点的真实轮次。这个范围描述单点对拟合结果的影响，不能替代重新训练的波动区间。','',
            f'沿用[跨表复查](FIXED_CROSS_RESULT_CN.md)的 37,530 个初态槽。按任务分五层，不同库的同号槽分开。同一槽的所有道、四组模型和八个轮次共同重抽，层内除以每次实际抽到的局数。种子 {x["seed"]}，共 {x["reps"]:,} 次。以 12 项的最大绝对标准化偏差的 95% 分位数 {x["critical"]:.5f} 同时构造区间。复核了原跨表九项和固定表十一项，原判据不变。','',
            '这里只有每种设置各一次训练。区间反映固定模型面对不同测试初态的变化，不包含训练种子、重新仿真、检查点选择或共同训练过程的波动。直线表示这段平均趋势，不能用来外推更晚的轮次。','',
            '[动态表主表](SPRINT_RESULT_CN.md) · [固定表主表](FIXED_RESULT_CN.md) · [汇总](slopeRoom76.json) · [原件核对](slope_room.py) · [重抽与拟合](slope_room_stats.py) · [单测](test_slope_room_stats.py)']
    return '\n'.join(lines)


if __name__=='__main__':
    print(render(check(Path(sys.argv[1]))))
