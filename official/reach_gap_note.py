"""Readable grain for random-start gap test."""
from pathlib import Path
import sys,json,numpy as np
p=Path(sys.argv[1])
r=json.loads((p/'reachGap120.json').read_bytes())
f=json.loads((p/'fall120.json').read_bytes())
e=r['original']
a=e['by_gap']
tot=sum(r['train']['total'])
far=sum(r['train']['total'][3:])
assert far==sum(r['train']['free'][3:])
assert sum(x['counts'][2] for x in e['falls'] if x['gap']>=150)==14
print("""# 开局工件悬空时，夹爪离它有多远

五个工件自由落下、碰到桌面后越界的初态，夹爪一开始就离抓取点 188–375 毫米。这五个初态共失败 14 次。它们都来自允许工件悬空的随机复位。另两个初态共失败 9 次，夹爪距离只有 6.7 和 23.8 毫米，不能用同一个原因解释。

随机复位时，代码会给夹爪一个离抓取点最多约 26 毫米的目标，随后让机械臂尝试靠近。每次求解只走 1–30 次迭代，每次只走四分之一步。这个复位分支不按末端到目标的误差剔除样本。因此，目标靠近工件和实际已经夹住工件是两件事。若任务要考从空中释放后拾取，保留这些状态有意义。若要考拿稳以后装配，应先明确允许的复位范围。

## 对照七个越界初态

沿用前一份逐帧报告的编号。距离是首动作前夹爪中心到工件抓取点的直线距离。指垫净空下界是用包围球保守计算的，两块指垫都保证离工件至少这么远。横线表示不能凭这个界确认分离。

| 编号 | 开局方式 | 距离（毫米） | 指垫净空下界（毫米） | 工件离桌（毫米） | 越界次数 |
| --- | --- | --- | --- | --- | --- |""")
for row in e['falls']:
    key='R%02d'%row['rare']
    b=f['rows'][key]
    assert all(t['tag']==row['tag'] and t['task']==row['task'] and t['height']==b[0]['height'] for t in b)
    clear='—' if row['clear']<1 else str(int(row['clear']))
    print(f"| {key} | {['随机','接近抓稳'][row['tag']==6]} | {row['gap']:.1f} | {clear} | {b[0]['height']:.1f} | {len(b)} |")
print(f"""
## 距离大能否直接算成坏场景

不能。训练库 {tot:,} 个随机复位中，{far:,} 个相距至少 150 毫米，占 {far/tot:.1%}。原五库十万轮动态重开组在六成噪声下，这一档 {sum(t['trials'] for t in a[3:]):,} 次里仍成功 {sum(t['counts'][0] for t in a[3:]):,} 次。少数位置会掉出工作区，但远距离本身在大量成功样本里也能看到。直接按距离剔除会改变训练和评测分布。

| 距离（毫米） | 训练初态 | 评测抽到的初态 | 评测试次 | 成功 | 超力 | 越界 | 超速 | 超时 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |""")
for label,u,b in zip(['低于 100','100 至不足 150','150 至不足 250','至少 250'],
                      [sum(r['train']['total'][:2]),*r['train']['total'][2:]],[a[:2],*[a[j:j+1] for j in (2,3,4)]]):
    q=[u,sum(t['unique'] for t in b),sum(t['trials'] for t in b),*np.sum([t['counts'] for t in b],0)]
    assert q[2]==sum(q[3:])
    print('| '+label+' | '+' | '.join(f'{int(i):,}' for i in q)+' |')
print(f"""
四档仅用于描述。表内为随机复位，共 {e['all']['trials']:,} 次。其余六种复位没有混入。R13 属于另一种复位，只列在上一张表。同一初态可反复抽到，不能把次数当独立初态数。不同任务、位置和姿态会影响各档成功率，表中差异不能解释为拉远夹爪的效果。

## 如何复核复位逻辑

当前仿真源码中，随机复位给工件默认高度叠加 15–200 毫米，再随机旋转。夹爪目标相对抓取点在水平两个方向各偏移至多 5 毫米，垂直方向在 −15 至 +25 毫米之间，旋转不会改变偏移的模长。五个任务都用同一个抓取点定义。这里把实际保存的七个关节角代回机器人关节链，加手部坐标系下 107 毫米的偏移，重建夹爪中心。

即使不知道当时具体抽到了什么目标，实际距离减去 √(5²+5²+25²) 毫米，仍是夹爪中心离目标距离的下界。以 R09 为例，夹爪距目标至少 161 毫米。另一个取件分支要求手部位置误差小于 1 毫米、角度误差小于 0.05 弧度。即使算上 107 毫米力臂，若满足这两个条件，中心到抓取点也不会超过 {r['compare']:.2f} 毫米左右。这个对照只说明两种复位允许的范围不同。

距离取自保存的状态和模型几何。工件自由落下的时序来自补录。源码说明当前生成规则允许这样的距离，原库没有逐次记录逆运动学目标和迭代次数，无法反推某次生成的具体过程。没有把这 14 次加入新的失败总数，也没有修改库、训练参数或正式得分。

复核材料为 reach_gap.py、reachGap120.json 和 fall120.json。源码位置为 nist_reset_env_cfg.py 的 START_RANDOM、nist_presets.py 的 HeldAssetGraspMiddleCfg、mdp/variant_events.py 的末端求解。汇总文件保留了源码和五库原件摘要。""")
