"""Render the single-rollout audit with explicit populations, diagnostics and caveats."""
from pathlib import Path
from hashlib import sha256
import json
import sys

PINS={'pathTrajectory86.json':'8d94c7d6c701d21fe2ef13c77ef477a8ad95c4bb660e20802095474e3a7ba675',
      'pathApproach86.json':'8cf23109d3b97c7411e6e8b10ba6af324cb32e504032169223eb47154364201e',
      'pathOpportunity86.json':'3fbe84206a9522d99da63cc7898ccea7b53e76413c3af0cf9f8a07ee40cccd63',
      'pathRetreat86.json':'fec142960da3683cdcee111271507972c39fb3ae705394b3f722876e1341cdd5'}

NAMES={'gear_mesh_large':'大齿轮','peg_insert_16mm':'16 毫米方销',
       'peg_insert_12mm':'12 毫米方销','rod_insert_8mm':'8 毫米圆销','rj45':'RJ45'}


def read(root,f):
    data=(root/f).read_bytes()
    assert sha256(data).hexdigest()==PINS[f]
    return json.loads(data)


def fmt(y):
    return '—' if y is None else f'{y*100:.3f}%'


def ci(v):
    a,b=v['joint']
    return f"{v['pp']:+.3f} [{a:+.3f}, {b:+.3f}]"


def run(root):
    a,b,c,z=[read(root,k) for k in PINS]
    assert a['actor']==b['actor']==c['actor']==z['actor']
    assert c['reference']==PINS['pathApproach86.json']
    assert b['sources'][b['fresh']]['inputs']==z['old']['inputs']
    print('# 只看一条插入轨迹，能分出哪些场景？')
    print()
    item=z['groups']['positive_z']['five']
    neg,pos=item['counts']
    print(f"""**“回退后纠正”能识别同一开局下不一样的操作。** 在额外一批存档里，只看插入端起初高于入口的 {int(sum(neg[:3])+sum(pos[:3])):,} 局，出现回退再成功的有 {int(pos[0]):,} 局。至少两次成功的 {item['repeated']:,} 个开局中，{item['mixed']:,} 个开局既有回退成功，也有直接成功。但这条规则只覆盖 {int(sum(pos[1:3])):,}/{int(sum(pos[1:3])+sum(neg[1:3])):,} 次失败。建议保留失败，成功中标出这些窗口，先不要删掉其余成功。

坐标来自当局每步动作前的观测，结局来自原始终止记录。所有候选只依赖本局及已知的装配尺寸，未使用风险网络、其他局的结局或额外仿真打标签。下文用同一初态的其他记录判断是否集中于难开局。能辨认困难、能改变成败和能改善训练是三个不同问题。

## 三条规则

1. [临界对准](PATH_RULE_CN.md)看插入端靠近入口时，横偏或倾角是否连续两帧接近容差。也记录曾对准进入后又偏离、抬高或失败的局。
2. [偏着接近](APPROACH_CN.md)看是否以明显不对准的姿态靠近入口。用最近一次轴向位移做四步线性外推，不跑模拟器。
3. [回退](RETREAT_CN.md)看进入近口区以后，到装配底端的距离是否连续两帧比先前最近时远至少 2.5 毫米。五帧版要求在连续五次观察之内出现这一过程。按整局顺序扫描时，三次或四次真实观测已能触发，不复制第一帧。判断回退时不知道最后成败。算成功时不奖励提前完成。

## 确实还在入口上方时

下表用 StableX19-train。原先“入口外”还包含已越过底部或横向超界的情况。在读取该库轨迹前，因前一库出现深于底部的大齿轮，另加严格的首帧 z>0 条件，两个口径都报告。每个成功样本剔除自己后，用其余同初态记录的失败比例表示难度。去掉单例，先对任务内的成功记录求平均，再对五个任务等权。差值为标记减未标记，单位是百分点。区间按任务整槽配对重抽 5,000 次，种子 8643，四项联合 95%。

| 起点 | 回退观察范围 | 标记成功 / 总成功 | 标记失败 / 总失败 | 同槽难度差及区间 |
|---|---|---:|---:|---:|""")
    for label,s in [('positive_z','高于入口'),('outside','原入口外')]:
        for key,name in [('full','整局'),('five','最近五帧')]:
            v=z['groups'][label][key]
            n,y=v['counts']
            print(f"| {s} | {name} | {y[0]:,.0f} / {n[0]+y[0]:,.0f} | {sum(y[1:3]):,.0f} / {sum(n[1:3])+sum(y[1:3]):,.0f} | {ci(z['expanded']['items'][label+'_'+key])} |")
    print()
    print('原“入口外”两项单独成组，整局和五帧的结果分别为 '+ '、'.join(ci(v) for v in z['registered']['items'].values())+' 个百分点。')
    print()
    print("""五帧版按任务拆分如下。起点均高于入口。“混合槽”是多次成功中既出现回退，也出现直接成功的初态。

| 任务 | 回退后成功 | 直接成功 | 回退后成功的同槽难度 | 直接成功的同槽难度 | 混合槽 / 多次成功槽 |
|---|---:|---:|---:|---:|---:|""")
    for tag,k in NAMES.items():
        v=z['by_task'][tag]['positive_z']['five']
        n,y=v['counts']
        print(f"| {k} | {int(y[0]):,} | {int(n[0]):,} | {fmt(y[4]/y[3])} | {fmt(n[4]/n[3])} | {v['mixed']} / {v['repeated']:,} |")
    print(f"""
差异主要来自大齿轮，12 毫米方销方向相反。若直接把任务混在一起按记录加权，标记和未标记的同槽难度分别为 {fmt(pos[4]/pos[3])} 和 {fmt(neg[4]/neg[3])}。五任务等权的差异不能按全部成功局的比例外推。

## 前两版为什么不够

在最早两个存档中，第一版覆盖了许多成功局，但只标出 566 次失败中的 37 次。未标记失败中 415 次有安全问题，另 114 次超时。按关节、接触力、出界的顺序归类，394 次优先归为接触力，其中 {b['old_missed']['force']['first_8']} 次在前八步内就结束。等到靠近最终对准姿态才查，会错过这些局。

| 存档 | 标记成功 | 其余成功 | 标记失败 | 其余失败 | 成功后看同槽难度，标记 / 其余 |
|---|---:|---:|---:|---:|---:|""")
    for name,v in a['archives'].items():
        m,n=(v['summary']['all']['groups'][k] for k in ('marked','other'))
        print(f"| {name} | {m['success']:,} | {n['success']:,} | {m['failed']} | {n['failed']} | {fmt(m['other_failed_rate'])} / {fmt(n['other_failed_rate'])} |")
    print()
    u,v=b['overall']['approach']
    w=c['summary']['all']
    why=[sum(r[i][1]+r[i][2] for r in w['counts']) for i in range(5)]
    print(f"""在 StableX20-train 中，单用“偏着接近”标出 32,600/40,424 次成功和 302/536 次失败。看标记局自身，失败率为 {fmt(302/32902)}，未标记局为 {fmt(234/8058)}。未标记失败中 {why[0]} 次没有第二帧，{why[1]} 次从第二帧起没到过近口范围，{why[2]} 次进入范围但未越过两倍容差，另 {why[3]} 次未满足轴向条件。终止过早的局没有机会报警，所以不能把这两个比例解释成报警能降低失败。

只看其中成功的记录，标记与未标记的同槽难度按记录加权为 {fmt(v['rate'])} 和 {fmt(u['rate'])}，五任务等权差为 {ci(b['equal_task_pp']['items']['approach'])} 个百分点（四项同时区间）。但是 {w['repeat_success_slots']:,} 个多次成功的开局中，只有 {w['mixed_slots']} 个同时出现标记成功和未标记成功。全部 {z['prior']['total']:,} 次未标记成功在第一帧就已经对准且 z≤0，其中 25 次大齿轮比名义底端还深 0.123 至 0.475 毫米。这条规则主要反映起点。

## 使用边界与复算

这些都是已有 53 千轮策略存档，限幅 0.9，时限 375 步。四个存档不合并估计，每个存档都按实际槽号复核。相对位姿使用观测的最新一帧，校验了帧序和历史移位。环境判定成功另用实际终止标志，观测倾角与独立读取的开局倾角在极少数记录上有偏差，两个最早库最大绝对误差各为 {a['archives']['StableA-valid']['observed_initial_error'][2][2]:.4f} 和 {a['archives']['StableA-diag']['observed_initial_error'][2][2]:.4f} 弧度。碰撞危险的全部物理量没有逐帧存下。这里验证的是观测规则，不能倒推出接触力轨迹。

原件摘要、逐任务人数及配对分母见[第一版](pathTrajectory86.json)、[偏着接近](pathApproach86.json)、[报警机会](pathOpportunity86.json)和[回退](pathRetreat86.json)。复算入口为 [path_trajectory.py](path_trajectory.py)、[path_approach_report.py](path_approach_report.py)、[path_opportunity.py](path_opportunity.py)、[path_retreat_report.py](path_retreat_report.py)。传入原始数据根目录，第三项同时从当前目录读取 pathApproach86.json。""")


if __name__=='__main__':
    run(Path(sys.argv[1]))
