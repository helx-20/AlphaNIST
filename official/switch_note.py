"""Explain replay disagreement on the same commands and show why both sides must be counted."""
from pathlib import Path
import json,numpy as np,sys
from case_pads import digest
from switch_response import summary

p=Path(sys.argv[1])
d=json.loads((p/'switch120formal.json').read_bytes())
s=json.loads((p/'switchResponse120.json').read_bytes())
b=json.loads((p/'switchLane120.json').read_bytes())
assert summary(p)==s and b['proof'][0]==digest(p/'switch120formal.json')
gr=b['groups']
t=s['panels']
def group(key):
    return [v for v in b['rows'] if v['kind']==key]
def varied(x):
    return 0<x['per'][0]<8
assert sum(map(varied,group('varied')))==gr['varied']['both_split']==13
assert len(set(q['key'] for q in group('varied') if varied(q)))==10
assert gr['varied']['max_grip_mm']<.01 and gr['varied']['max_obj_mm']<.003
assert t['varied']['safe_all'][2]==26
f=next(q for q in group('varied') if q['case']==7)
assert (np.array(f['force'])>50).tolist()==[[True,False,True,False,True,False,False,False]]*2
assert all(r['same_original'] for r in d['rows'])
print("""# 同一个动作，为什么有时第一步就超力

十万轮动态重开组六成噪声下，35 次首步超力里有 26 次能在同一初态找到成功记录。将这 26 次对应的补录指令逐条放进八个并行仿真环境，12 条在八处都超力，13 条有的地方超力、有的地方不超力，1 条都没超力。把七个关节的首步指令减半，夹爪指令不动，26 条在八处全都过了第一步的安全检查。

这说明模型开局怎样动、仿真环境怎样重现同一接触，都能影响结局。不能把换个尝试能成功的场景直接判为正常，也不能把这些分歧全部算成平台故障。

## 只换仿真道能差多少

![相同动作与八道回放](switch120.png)

一条仿真道就是一个并行运行的场景副本。F007 是一个 RJ45 接头。八道用完全相同的关节位置和实际下发的指令，读到的首步接触力从 0 到 184.1 牛。原道再做一次，仍是相同三道超力。减半后八道最高为 2.53 牛。这里的力来自仿真记录，不能当作实物读数。

## 在相同道上重试与换道重试

对每个指令都在原八道再做一次。第一次的每个结果先与第二次同一道比，再和第二次其余七道分别比。每条指令得到 8 对和 56 对。分歧指一个超过 50 牛、另一个没有。配对共享记录，只作描述。

| 首指令来源 | 指令数 | 初态数 | 同道分歧 | 换道分歧 | 两次均出现道间分歧 |
| --- | --- | --- | --- | --- | --- |""")
for h,label in [('varied','首步超力且同初态能成功'),('always','两处反复超力的齿轮'),('same_slot_success','相同初态另一次成功')]:
    c=gr[h]
    def fmt(num,den):
        return f'{num:,}/{den:,}（{num/den:.2%}）'
    m,n=c['trials']
    print(f"| {label} | {c['n']} | {t[h]['keys']} | {fmt(c['repeat'],m)} | {fmt(c['shift'],n)} | {c['both_split']} |")
print("""
26 条里两次都出现道间分歧的是同样的 13 条，来自 10 个初态。其中 9 条在第一次同时出现低于 40 牛和高于 60 牛的结果，分歧幅度明显超过阈值附近的取整。八道的存档和下发指令相同，但恢复后读到的工件原点位置有不足 0.003 毫米的差别，抓取位置相差不足 0.01 毫米。差异可能来自场景放置、数值计算和接触求解等环节，不能据此确定哪一项造成了分歧。

## 换动作和换姿态的影响

表中数字为八道全部通过首步安全检查的指令数。三组分别有 26、9、29 条，最后一组用来查改动是否会引入新失败。位置改变时动作保持原样。动作改变时初始位置不变。没有重新抽取动作。

| 条件 | 同初态能成功的超力组 | 两处齿轮组 | 原成功组 |
| --- | --- | --- | --- |""")
for i,title in enumerate(['原样','关节指令归零','关节指令减半','关节指令保留 90%','关节指令保留 99%','反转夹爪开合','腕 X 正向 0.25 毫米','腕 X 负向 0.25 毫米','腕 Y 正向 0.25 毫米','腕 Y 负向 0.25 毫米','上移 0.25 毫米','下移 0.25 毫米','原样重复']):
    print('| '+title+' | '+' | '.join(str(t[h]['safe_all'][i]) for h in ['varied','always','same_slot_success'])+' |')
f=t['varied']['force_stable']
assert [f[j][0] for j in ('n','arm','flip','pose','tiny')]==[12,12,10,7,0]
print("""
再只看两次八道均超力的 12 条。保留 99% 的幅度没有一条在八道全过，保留 90% 有 7 条，减半有 12 条。反转夹爪有 10 条。沿六个方向分别移动 0.25 毫米，有 7 条至少一个方向能全过。不同改动能影响同一条指令，不能将这些数量相加。

另两处齿轮的 9 条，在这组对照中全部首步超力。但前一份报告里把手腕上移 4 毫米并保持零臂指令，或在原位更广泛地试动作，都能找到例外。

## 结果的适用范围

35 次原首步超力在补录中步号与标志都对上。同初态的 29 次原成功在补录中也成功。本次用补录保存的首条指令，原件没有保存动作，无法证明两个版本动作完全相同。这里先选首步超力样本再做对照，八道也只代表八个重复环境，不能用 13/26 估计全部 396 次失败的归因。过第一步与最终装配成功另行计数，不能据这一项给全库动作统一缩放。

逐项复核材料包括 switch120formal.json、switchResponse120.json、switchLane120.json，计算脚本为 switch_check.py、switch_response.py、switch_lane.py。""")
