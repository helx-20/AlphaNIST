"""Explain observed decisions separately from the mean-motion and variance-motion terms."""
import json,sys,math
from pathlib import Path
from pick_kl_read import START,ACTOR,bump,f32,summary,check


def data(root,t):
    f=root/('pickKl118'+t+'.json')
    d=json.loads(f.read_bytes())
    assert d['arm']==t and d['tag']=='Kl'+t+'GrowplainS82U36' and d['start']==ACTOR[t]
    assert d['steps']==37748736 and d['selected']==9437184
    vals=d['rows']
    assert len(vals)==720
    prev=START[t]
    for j,x in enumerate(vals):
        assert x['iter']==j//20+1 and x['sub']==j%20+1
        assert prev==x['lr0'] and bump(prev,x['k'])==x['lr1']
        assert (x['k']>f32(.02))==x['down'] and (x['lr0']==f32(1e-5))==x['at_floor']
        check(dict(**x,n=32768,value=x['k'],pooled=x['k']))
        prev=x['lr1']
    u=summary(vals)
    assert u==d['summary']
    assert u['actual_down']+u['already']==u['down']
    chosen=[r for r in vals if r['down']]
    assert u['fourth'] is not None
    z=sum(r['dim'][3] for r in chosen)
    move=sum(.5*r['motion'][3]/r['new'][3]**2 for r in chosen)
    assert math.isfinite(move) and 0<=move<=z+1e-5
    diff=lambda r:sum(v for j,v in enumerate(r['dim']) if j!=3)
    without=[r for r in chosen if diff(r)<=.02]
    assert len(without)==u['remove'][3]['stop']
    return dict(u,mu=move/z,actual=sum(not r['at_floor'] for r in without),
                half=[sum(r['down'] and diff(r)<=.02 for r in vals[j:j+240]) for j in range(0,720,240)],
                trigger=[sum(r['down'] for r in vals[j:j+240]) for j in range(0,720,240)],
                before=vals[0]['old'][3],after=vals[-1]['new'][3],
                both=sum(diff(r)>.02 and r['dim'][3]>.02 for r in chosen))


def note(root):
    teams=[('按优势选片段',data(root,'wpick')),('随机选片段',data(root,'mixed'))]
    w,r=[v for _,v in teams]
    assert w['already']==w['down'] and w['floors']==720 and not w['actual_down'] and not w['rise']
    print('# 第四关节对小批学习率判据的影响')
    print(f"""
按优势选片段这组有 **{w['down']} 次**超过减小学习率的阈值。保持当时其他七个动作维度的读数不变，在账上扣去第四维后，有 **{w['remove'][3]['stop']} 次**不再越线。随机组对应为 {r['remove'][3]['stop']}/{r['down']} 次。这里重算的是当时那一个小批的判断，下一次更新仍使用训练程序原本给出的学习率。

## 判据触发和实际减小分开看

两组均从各自 86,000 轮的模型、优化器和风险表复制一份，按原规则独立跑 36 轮。每轮 20 次更新，合计 720 次。每次两卡各 32,768 行，先算带权的动作分布差异，再取两卡平均。该量叫 KL 散度。大于 0.02 时学习率除以 1.5，最低 0.00001。大于零且低于 0.005 时则乘 1.5，最高 0.01。恰等于两端阈值时维持原值。

| 选取方式 | 超过上限 | 已在下限 | 实际调低 | 实际调高 | 更新后在下限 | 轮末在下限 |
|---|---:|---:|---:|---:|---:|---:|""")
    for k,v in teams:
        print(f"| {k} | {v['down']} | {v['already']} | {v['actual_down']} | {v['rise']} | {v['floors']} | {v['ends']}/36 |")
    print(f"""
按优势组的学习率从开始就处于下限，{w['already']} 次越线时都已经无法再降低。整个短测中，实际下调 {w['actual_down']} 次、上调 {w['rise']} 次。随机组实际下调 {r['actual_down']} 次，其中有 {r['actual']} 次在扣除第四维后不再越线。

## 把八个动作维度逐个扣掉

分母是各组已经越线的小批。第一列计数看只去掉这一项后，另外七项之和是否不超过 0.02。第二列计数看只留这一项是否已经超过 0.02。多个维度可能同时影响同一次判断，不能相加。

| 动作维度 | 按优势去掉后不过线 | 按优势单项超过 | 随机去掉后不过线 | 随机单项超过 |
|---|---:|---:|---:|---:|""")
    for j,(a,b) in enumerate(zip(w['remove'],r['remove'],strict=True)):
        print(f"| {j+1} | {a['stop']} | {a['alone']} | {b['stop']} | {b['alone']} |")
    print(f"""
在已经越线的小批上按 KL 总量计算，第四维占按优势组的 {w['fourth']:.2%}，占随机组的 {r['fourth']:.2%}。其中由动作均值移动产生的部分分别占第四维的 {w['mu']:.2%} 和 {r['mu']:.2%}。均值移动的贡献等于带权均方移动除以新标准差平方的两倍。同样的均值移动，动作标准差越小，这一项越大。

## 按时间核对

下表给出扣掉第四维就不过线的次数，分母为每 12 轮内所有超过 0.02 的次数。标准差取第一次更新前与最后一次更新前。

| 选取方式 | 前 12 轮 | 中间 12 轮 | 后 12 轮 | 第四维起点 | 第四维末次 |
|---|---:|---:|---:|---:|---:|""")
    for k,v in teams:
        s=' | '.join(f'{a}/{b}' if b else '无越线' for a,b in zip(v['half'],v['trigger'],strict=True))
        print(f"| {k} | {s} | {v['before']:.5f} | {v['after']:.5f} |")
    print(f"""
原始比较用训练程序的实际浮点结果。分维检查另用双精度加总。扣第四维后距阈值不超过百万分之一的次数，两组分别为 {w['remove'][3]['close']} 和 {r['remove'][3]['close']}。每一小批都核对了八维加总、两卡平均、学习率调整前后的值，以及每轮最后一次更新和原日志。

## 能解释到哪一步

诊断只在学习率决策之后读数，并逐次检查 CPU 与 GPU 随机状态。两组共用原训练设置，父模型和各自收集到的数据不同。这里能说明哪些项影响当次判断，无法推出换一套学习率规则会让成功率更高，也不能把逐小批结果当作 720 次独立训练。两份诊断权重都没有用于正式续训或五库评分。

复算见 pick_kl_build.py、pick_kl_trace.py、pick_kl_read.py、pick_kl_note.py 及 pickKl118wpick.json、pickKl118mixed.json。""")


if __name__=='__main__':
    note(Path(sys.argv[1]))
