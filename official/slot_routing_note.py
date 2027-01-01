"""Explain what would still be needed to reach 99.9% with this set of scale choices."""
from pathlib import Path
import json,sys
from hashlib import sha256
root=Path(sys.argv[1])
d=json.loads((root/'slotHindsight97.json').read_bytes())
assert sha256((root/'lowCheck139.json').read_bytes()).hexdigest()==d['origin']
x=d['observed']
n=d['n']
assert n==102400 and x['slots']==37530
labs=['大齿轮','16 毫米销','12 毫米销','8 毫米杆','RJ45']
assert d['tasks']==['gear_mesh_large','peg_insert_16mm','peg_insert_12mm','rod_insert_8mm','rj45']
def row(*args):
    print('| '+' | '.join(map(str,args))+' |')
def head(*args):
    print()
    row(*args)
    row(*['---']*len(args))
def rate(f):
    return f'{1-f/n:.4%}'
print('# 知道初态以前失败过，能靠换噪声到 99.9% 吗？')
print()
print(f"**仅在同一初态的其他试次有过失败时才换档，即使次次都能挑对，仍至少失败 {x['bound_any']} 局。** 目标是 102,400 局中至多失败 102 局。这条限制适用于下面的七档、这份模型和指定的默认选档规则。它没有限制新模型或从位姿等特征预测风险的方法。")
print()
print('沿用原版 113,000 轮同一份模型的七套五库记录，测试动作标准差倍数从 1.00 到 0.30。逐一核对 35 份原件的摘要、初态、任务、道号和结局。把相同库、相同任务、相同初态槽的试次归为一组，合计 37,530 组。下面只比较已有试次，未将选档规则用于实际部署。')
print()
print('## 只用同一初态的其他结果')
print()
print('每次留出一库，先用另外四库给每个任务选一个失败数最少的默认档，平手取噪声较大的档。再看留出库同一初态的其他试次，排除当前试次的全部七个结果。用其他试次中失败数最少的档，平手先取另外四库该任务失败少的，再取较大倍数。没有同槽记录时沿用默认档。')
print()
print(f"默认档合计失败 {x['fixed']} 局。引入同槽历史后改了 {x['changed']} 次选择，挽回 {x['help']} 局，新增失败 {x['harm']} 局，合计失败 {x['test']} 局。五次选档共享数据，仅作描述。")
head('任务','默认档失败','改档试次','挽回','新增失败','改档后失败','有过失败才换档的最低失败数')
for label,w in zip(labs,d['by_task'],strict=True):
    row(label,*(w[s] for s in ('fixed','changed','help','harm','test','bound_any')))
row('合计',*(x[s] for s in ('fixed','changed','help','harm','test','bound_any')))
print()
print('## 为什么有失败记录也不够')
head('默认档失败时，同一初态其余试次的记录','局数')
for s,t in [('alone','没有其他试次'),('clear','有其他试次，但七档全部成功'),('other','另有失败，但都在其他档'),('own','默认档也有过失败')]:
    row(t,x[s])
print()
print(f"只有 {x['available']:,} 次试验能在同槽的其余记录中看到至少一次失败。即使允许这批试验逐次看完七档答案再选，其余试验仍用默认档，也要失败 {x['bound_any']} 局，成功率至多 {rate(x['bound_any'])}。若只在默认档有过失败时才换，可改档的有 {x['reachable']} 次，至少失败 {x['bound_own']} 局。")
print()
print('计算时把不允许换档的默认失败全部保留，允许换档的试次只保留七档都失败的部分。两部分互不重叠。真实选档不会比逐次知道正确答案更好。这里的其他试次包括时间上较晚的重复，提供的信息可能比在线系统更多。')
print()
print('## 如果事先知道整份成绩单')
print()
print('先从七档中选出一套允许使用的倍数。每个初态可独立挑其中最好的一档，同槽所有重复试次都用它。逐槽取最少失败数再相加，遍历全部 127 个非空组合。下表只表示在既有记录上能够拼出的上限。')
head('可用档数','一组最优候选','并列组合数','最低失败数','成功率上限')
for t in d['frontier']:
    row(t['size'],'、'.join(f'{k/100:.2f}' for k in t['rates']),t['ties'],t['minimum'],rate(t['minimum']))
print()
print(f"事后只按任务选档，至少失败 {d['task_min']} 局。允许每个初态分别选档，使用全部七档可降到 {x['impossible']} 局，离门槛只允许再多错 {102-x['impossible']} 局。相对于固定 0.40 倍的 {d['fixed']} 局，需要兑现理论可挽回局数的 {(d['fixed']-102)/(d['fixed']-x['impossible']):.1%}。")
print()
print(f"再允许同一初态的不同试次各选一档，才降到 {x['common']} 局。差出的 {x['impossible']-x['common']} 局来自 {x['extra_slots']} 个初态的重复结果冲突。七档全败中，{d['common_types'][0]} 次始终超力，{d['common_types'][1]} 次始终为其他安全失败，{d['common_types'][2]} 次始终纯超时，另有 {x['common']-sum(d['common_types'])} 次失败类型改变。")
print()
print('复算使用 slot_routing.py、test_slot_routing.py 和 slotHindsight97.json。小样本按全部初态分档方式穷举，共 150 组，同时独立计算排除本次结果后的选档和两项下限。')
