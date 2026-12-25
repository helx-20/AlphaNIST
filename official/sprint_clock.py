"""Express break-even conditions in the two different units without assuming learning improves."""
import json,sys
from pathlib import Path
import numpy as np
from capacity_stats import inference
from sprint_ledger_note import digest,parse,TITLES,INTERVAL,STEPS
from stream_note import match

def thresholds(change):
    x=np.asarray(change,dtype=np.float64)
    assert x.shape==(3,) and np.isfinite(x).all() and -1<x[1]<=x[0]<=x[2]
    out=-x[[0,2,1]]/(1+x[[0,2,1]])
    np.testing.assert_allclose((1+out)*(1+x[[0,2,1]]),1.)
    return out

def clock(records,key):
    assert records and {r['updates'] for r in records}=={4000}
    z=np.array([[max(r['time'][k]['training']),r['time'][k]['collect'],r['time'][k]['learn']]
                for k in ('plain',key) for r in records]).reshape(2,len(records),3).sum(1)
    total=z[:,0]
    cycles=z[:,1:].sum(1)
    assert np.all(total>=cycles-4*len(records)) and np.isfinite(z).all() and np.all(z>0)
    ratios=np.array([total[1]/total[0],cycles[1]/cycles[0]])
    req=1-1/ratios
    np.testing.assert_allclose((1-req)*ratios,1.)
    delta=z[1]-z[0]
    return ratios-1,req,np.array([delta[1],delta[2],delta[0]-delta[1]-delta[2],delta[0]])

def report(root):
    rows=[parse(root,j) for j in (74,76)]
    cfg=json.loads((root/'sprintGate76.json').read_bytes())
    cap=root/'capacity76formal.json'
    assert cfg['records'][cap.name]==digest(cap)
    r=json.loads(cap.read_bytes())
    assert (r['mode'],r['count'],r['decision'])==('formal',288,cfg['records']['trial76formal.json'])
    group='cap'+str(cfg['frozen'])
    assert group in r['arms'] and cfg['limit']==40 and cfg['frozen']==32
    stats=inference(np.asarray(r['measure']).reshape(3,96,17))
    match(stats,r['stats'])
    assert not stats['invalid'] and stats['family']==10
    points=[]
    for k in ('raw','adam'):
        d=stats['scales'][k]['differences'][group+'_minus_none']
        x=np.array([d['value'],*d['joint']])
        points.append((x,thresholds(x)))
    worst=clock(rows,'sprint')
    print('# 分裂多花的时间，需要节省多少方差才能抵消\n')
    assert worst[2][3]>0
    print(f"**八千轮用时合计，新版比不分裂多用 {worst[2][3]/60:.1f} 分钟（{worst[0][0]:+.2%}）。** 若这个时间比可以保持，"
          f"相同步数的方差须下降 {worst[1][0]:.2%} 才能持平。只计逐轮采样和优化，这个数为 {worst[1][1]:.2%}。"
          "这是对运行开销的敏感性分析，不能据此推算成功率。\n")
    print('## 把同一步数下的耗时拆开\n')
    print(f'每组每段 {STEPS:,} 步。每段先用较慢进程的训练时长，从中扣除日志记录的采样和学习总和得到剩余用时。'
          '合计先加秒数再算比值。每行都减去同段不分裂组的秒数，正数表示更耗时。各次运行的机器负载、日志和存档也会影响耗时，剩余用时无法单独归因。\n')
    print('|千轮|组别|采样差，秒|学习差，秒|其余差，秒|总差，秒|总用时变化|仅采样和学习变化|')
    print('|---|---|---:|---:|---:|---:|---:|---:|')
    for name,rr in [(INTERVAL[z['seed']],[z]) for z in rows]+[('合计',rows)]:
        for k in ('price','sprint'):
            rate,_,delta=clock(rr,k)
            print(f'|{name}|{TITLES[k]}|'+''.join(f'{d:+.1f}|' for d in delta)+f'{rate[0]:+.2%}|{rate[1]:+.2%}|')
    print('\n## 反过来，冻结模型的降幅能容纳多少开销\n')
    print('若固定模型、独立开局的估计可迁移，且时间与步数成比例，相同步数下降比例为 $g$，每步用时增加比例为 $h$，'
          '相同时间下的方差比为 $(1-g)(1+h)$。持平需要 $g=h/(1+h)$，允许的额外用时为 $h=g/(1-g)$。'
          '分裂占掉的步数已在 $g$ 内计算。这里仅换算每步额外花的时间。\n')
    print('|72 千轮冻结试验|等步数方差降幅|持平的每步时间增幅|增幅的同时 95% 区间|')
    print('|---|---:|---:|---:|')
    for name,(x,h) in zip(('原始梯度','固定 Adam 分母'),points,strict=True):
        print(f'|{name}|{-x[0]:.3%}|{h[0]:.3%}|[{h[1]:.3%}, {h[2]:.3%}]|')
    print('\n每卡 3,328 条候选道、每次至多 32 份，按 288 个双卡批次的原十项同时区间变换。区间只包含冻结测量的波动。'
          '实训每卡共 4,096 道、上限 40，策略和开局表持续改变。按这组点估计，原始梯度允许的时间增幅介于两种实测增幅之间，固定分母允许的增幅低于两者。实训的占用比例和每步开销都可能变化。\n')
    print('[实训用时](SPRINT_LEDGER_CN.md) · [冻结名额对照](CAPACITY_RESULT_CN.md) · [成功率和斜率](SPRINT_RESULT_CN.md) · [计算](sprint_clock.py)')

if __name__=='__main__':
    report(Path(sys.argv[1]))
