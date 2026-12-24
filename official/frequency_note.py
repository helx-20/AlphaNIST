"""Validate and print the planned cadence contrasts. Requires the matching two-fit records."""
import json
from pathlib import Path
import sys
from fixed_five import verify
from state_risk import digest
from grow_progress import same
from frequency_report import plan,linked
from replica_note import signed,estimate
from grow_family_note import LABELS


def validate(folder,age):
    names,terms,labels=plan(age)
    path=folder/f'frequency{age//1000}.json'
    d=json.loads(path.read_bytes())
    assert d['at']==age and d['order']==names and d['bootstrap']==5000
    assert d['slots']==37530 and d['trials']==102400 and d['machine']=='original'
    linked(d['training'],age)
    verify(d)
    assert d['simultaneous']['labels']==labels
    for t in range(65,age//1000+1):
        m=f'moreplain{t}'
        f=folder/f'long69{m}.json'
        assert digest(f)==d['reused'][f.name]
        same(d,json.loads(f.read_bytes()),[m])
        for k in (m,'freq'+str(t)):
            z=d['counts'][k]
            assert d['training'][k]['sha']==d['totals'][k]['sha']
            assert z['clean']==d['totals'][k]['success']
            assert z['clean']+z['safety']+z['timeout']==102400
    for label,coefficients in terms.items():
        for k,table in d['pairs'].items():
            z=table[label]
            assert z['coefficients']==coefficients
            assert z['net']==sum(c*d['counts'][m][k] for m,c in coefficients.items())
            assert z['net']==sum(z['by_task'])==sum(z['by_bank'])
            if label in labels:
                assert z['net']==z['won']-z['lost']
            estimate(z,z['net'])
        a=d['pairs']['clean'][label]
        for i in range(5):
            assert a['by_task'][i]==sum(c*d['totals'][m]['by_task'][i] for m,c in coefficients.items())
    return d


def show(folder,end):
    d=validate(folder,end*1000)
    success=d['pairs']['clean']
    final=success['difference'+str(end)]
    print('# 每 1,000 轮与每 2,000 轮更新一次的比较\n')
    text='预定终点' if end==69 else '中间检查点'
    net=final['net']
    change=('多' if net>0 else '少')+f'成功 {abs(net):,} 局' if net else '成功数相同'
    if end==65:
        print(f"第 65,000 轮，两条策略都还没有用新增风险表采到的数据做过优化。此时每千轮更新组相对每两千轮更新组{change}，差值和配对 95% 区间为 {estimate(final,net)} 个百分点。这是训练本身的差异，尚不能归因于更新频率。\n")
    else:
        print(f"第 {end*1000:,} 轮是{text}。每千轮更新组相对每两千轮更新组{change}，差值和配对 95% 区间为 {estimate(final,net)} 个百分点。\n")
    print('两条都从同一份 64,000 轮不分裂策略、风险模型和开局表出发。额外两次更新发生在 65,000、67,000 轮。两条都在 66,000、68,000 轮更新，68,000 轮以后才关熵。[事先约定的对照](FREQUENCY_CN.md)\n')
    print('| 轮次 | 每千轮更新 | 每两千轮更新 | 成功局数差 | 差值与 95% 区间（百分点） | 安全失败增减 | 纯超时增减 |')
    print('|---:|---:|---:|---:|---|---:|---:|')
    for t in range(65,end+1):
        k=f'difference{t}'
        x=success[k]
        a,b=(d['counts'][m]['clean']/102400 for m in (f'freq{t}',f'moreplain{t}'))
        print(f"| {t*1000:,} | {a:.3%} | {b:.3%} | {signed(x['net'])} | {estimate(x,x['net'])} | {signed(d['pairs']['safety'][k]['net'])} | {signed(d['pairs']['timeout'][k]['net'])} |")
    print()
    print('## 各任务的成功局数之差\n')
    print('| 轮次 | '+' | '.join(LABELS)+' | 千轮版独赢 | 两千轮版独赢 |')
    print('|---:|---:|---:|---:|---:|---:|---:|---:|')
    for t in range(65,end+1):
        a=success[f'difference{t}']
        print(f"| {t*1000:,} | "+' | '.join(map(signed,a['by_task']))+f" | {a['won']:,} | {a['lost']:,} |")
    print()
    print('## 两版的差距如何变化？\n')
    print('第 65,000 轮保存的策略尚未用新增抽样表收集的轨迹做过优化。这时的差值作为参照。其后的变化采用同一批槽配对重抽四个成绩，不能剔除后续训练波动。\n')
    print('| 轮次 | 当轮成功率差的同时区间（百分点） | 相对 65,000 轮的变化与配对区间（百分点） |')
    print('|---:|---|---|')
    for t in range(65,end+1):
        l,h=d['simultaneous']['intervals'][f'difference{t}']
        z=success.get(f'shift{t}')
        change=estimate(z,z['net']) if z is not None else '参照'
        print(f'| {t*1000:,} | [{l:+.3f}, {h:+.3f}] | {change} |')
    print()
    print(f'同时区间覆盖 65,000 到 {end*1000:,} 轮共 {end-64} 个检查点的两版成功率之差，其他区间均逐项计算。各检查点沿用五库 102,400 局，按 37,530 个初态槽配对重抽 5,000 次。区间只描述这对策略的测试差异。只有一对训练，五库反复用于开发。\n')
    print(f'[计数与检查点摘要](frequency{end}.json) · [复算](frequency_report.py) · [训练开局风险排序](DRIFT_CN.md)')


if __name__=='__main__':
    show(Path(sys.argv[1]),int(sys.argv[2]))
