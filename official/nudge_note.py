"""Render paired reset checks, static eligibility and the independent first command tests."""
from pathlib import Path
import sys,json
from case_pads import digest
from nudge_effect import aggregate

p=Path(sys.argv[1])
a=json.loads((p/'nudgeEffect120.json').read_bytes())
assert a==aggregate(p)
c=a['cases']
s=a['shifts']
ps=a['paired']
env=p/'envelope120formal.json'
assert digest(env).startswith('64e44a10')
b=json.loads(env.read_bytes())
assert b['proof']['phase']=='formal'
e=b['cases']
assert e.keys()==c.keys()
q=json.loads((p/'nudge120formal.json').read_bytes())
assert q['repeat_mask_diffs']==12 and q['repeat_step_diffs']==82
assert [s[i] for i in (21,26)]==[['z',3.0],['z',4.0]]
assert c['R02']['ok_valid']==[21,26] and c['R06']['ok_valid']==[26]
assert all(c[k]['data'][26]['gate']==8 and c[k]['data'][26]['safe']==16 for k in c if k.startswith('C'))
for k in ('R02','R06'):
    assert all(c[k]['data'][j]['force']==16 and c[k]['data'][j]['first']==16 for j in (0,31))
    assert max(c[k]['data'][26]['newtons'])<50 and c[k]['data'][26]['steps']<=4
    assert c[k]['data'][26]['touch']>.8
print("""# 只把手腕起点上移 4 毫米，两处齿轮从全败变为全成

原五库有两处大齿轮，十万轮动态重开组六成噪声下共 9 次失败，历史 729 次记录都在第一步超力。固定工件、底座和指距，机械臂七轴都给零增量。每处在原位 16 次全败，上移 4 毫米 16 次全成功，放回原位 16 次又全败。上移前后都能通过现行复位检查。

这说明机械臂复位位置能决定这两处的结局。试验没有修改正式成绩。上移量来自挑出的故障样本，不能直接用来估计新策略收益。

## 接触力在什么位置降到阈值以下

![手腕上移量、首步接触力和装配成功次数](nudge120.png)

力值为首步接触力的最小值和最大值，单位为牛。原判据为超过 50 牛即算安全失败，哪怕同一步几何达标。每个位置在固定的八条仿真道分别发松爪和合爪指令，最多走 24 步。表中成功指没有安全失败且完成装配。

| 手腕起点 | R02 力值 | R02 成功 | R06 力值 | R06 成功 | 两处都通过初态检查 |
| --- | --- | --- | --- | --- | --- |""")
for j in (0,1,6,11,16,21,26,31):
    txt={0:'原位',31:'放回原位'}.get(j,f"上移 {s[j][1]:g} 毫米")
    col=[]
    for k in ('R02','R06'):
        v=c[k]['data'][j]
        lo,mid,hi=v['newtons']
        col.extend([f'{lo:.1f}–{hi:.1f}',str(v['won'])+'/16'])
    print('| '+' | '.join([txt,*col,'是' if all(c[k]['data'][j]['gate']==8 for k in ('R02','R06')) else '仅 R02'])+' |')
print("""
上移 3 毫米，第二处仍有 4 次超力。上移 4 毫米，第一处至多 4 步装好，第二处 1 步装好。此时网格仍能检测到局部相交，最深约 0.89 和 0.86 毫米。仅凭相交深度不能判断下一步的接触力。R06 的中间两档没有通过全部静态检查，表里保留它们作对照，未把它们算作可接受方案。

## 不动初态，只换第一个动作

在原位分别试 1,024 种非零指令，每种换两条仿真道。前七轴受原限幅约束，最后一轴分别松爪和合爪。分三类列出两次都安全的指令数。角点把各轴推到限幅边界，内部点覆盖动作范围，小幅点把一部分内部点缩至十分之一。只算第一步。

| 初态 | 角点 256 | 内部 512 | 小幅 256 | 两次都安全 | 仅一次安全 | 两次都在首步成功 |
| --- | --- | --- | --- | --- | --- | --- |""")
train=a['cohorts']['gear_train']['names']
ordered=['R02','R06','R08',*train,'T05','V01','V02']+[k for k in ps if k not in set(['R02','R06','R08',*train,'T05','V01','V02'])]
assert len(set(ordered))==len(ordered)==25
for k in ordered:
    o=e[k]
    def num(f):
        return o[f]['pairs']['safe'][2]
    assert sum(num(t) for t in ('tip','interior','local'))==num('all')
    print('| '+' | '.join(map(str,[k,num('tip'),num('interior'),num('local'),num('all'),o['all']['pairs']['safe'][1],o['all']['pairs']['success'][2]]))+' |')
assert e['T05']['all']['pairs']['force'][2]==e['V01']['all']['pairs']['speed'][2]==1024
print("""
两处齿轮分别只有 28 和 2 种指令能在两次试验中都避开首步安全失败，两次都在首步装好的指令均为零。这个抽法刻意包含限幅角点，不能把 28/1,024 和 2/1,024 当作模型的成功率。后续另用冻结策略走到整局结束。

训练库 T05 在 2,048 次中全部首步超力，V01 全部首步关节超速。T05 也有齿轮和底座直接重叠的证据。V02 有 9 种指令仅一次安全。所有试过的动作都失败，也不能证明整个连续动作空间里都找不到例外。R08 的越界通常发生在后续，首步通过不足以回答它能否装好。

## 把同一个改法用于其他起点

25 个待查初态各配 1 个同任务、同复位标签的对照。预先选出的十个训练齿轮是抬离机械臂后曾装好的案例。下面逐行列出原位及上移 4 毫米后，16 次中有多少次全程没有安全失败，又有多少次装好。未结束不计成功。末列从全部 30 个方向和幅度组合中查找，同时要求八道静态检查全通过、16 次都装好。横线表示没有找到。

| 初态 | 原位安全 | 上移后安全 | 上移后成功 | 上移后初态合格 | 最小全成位移（毫米） |
| --- | --- | --- | --- | --- | --- |""")
for k in ordered:
    orig=c[k]['data'][0]
    w=c[k]['data'][26]
    v=c[k]['ok_valid']
    def label(j):
        axis,h=s[j]
        return dict(x='腕 X',y='腕 Y',z='上移')[axis]+f' {h:+g}'
    small='、'.join(label(j) for j in v if abs(s[j][1])==abs(s[v[0]][1])) or '—'
    print(f"| {k} | {orig['safe']} | {w['safe']} | {w['won']} | {w['gate']}/8 | {small} |")
assert [k for k in train if c[k]['data'][26]['won']==16]==['T15','T17','V03']
assert [k for k in ps if ps[k]['gate_bad']]==['T04']
print("""
十个训练齿轮中，统一上移 4 毫米只有 T15、T17、V03 全部完成。T11 有两档位移能全部装好，但两档都未通过静态检查。R08 沿手腕 Y 负向移 0.25 毫米，16 次都能撑过 24 步且无安全失败，尚无一次装好。

25 个对照在上移 4 毫米后都过初态检查，且每个的 16 次都无安全失败。换别的方向，有 3 个对照出现新的安全失败。其中 T04 的对照沿手腕 X 负向移 1、3 毫米仍通过初态检查，却分别有 5、9 次安全失败。因此应先查局部异常受力与复位位置的关系，不能把一种位移推广到整个库。

## 哪些证据可以复查

50 个初态各做 32 个位置，含原位和放回，每个位置 16 次，合计 25,600 次短对照。比较原位和放回，800 对中终止标志有 12 对不同，步数有 82 对不同。两处评测齿轮的终止标志与步数全部对上。另一个首步动作试验独立运行，表格只列非零指令。

只用保存状态的副本。各组手腕位置相对设计值的最大误差小于 0.0001 毫米。首次读取姿态转欧拉角时有舍入差，案例最大约 0.0000024 弧度，填充道最大约 0.000081 弧度。原状态、关节与位置逐项核对，后续相同输入的欧拉角逐项核对。通过初态检查仅表示现行规则接受，尚缺实物接触对照。

复核材料包括 nudge120formal.json、static120formal.json、nudgeEffect120.json、envelope120formal.json。各方向首次通过及原样重复明细见 nudge_effect.py。""")
