"""Generate the frozen-checkpoint noise sweep note from matched original five-bank outcomes."""
import json
from pathlib import Path
import sys

d=json.loads((Path(sys.argv[1])/'fineCheck139.json').read_text())
N=102400
models=d['order']
assert [d['scale'][k] for k in models]==[1.,.5,.6,.4,.45]
assert d['at']==113000 and d['trials']==N and d['slots']==37530
assert (d['family'],d['draws'],d['seed'])==(3,5000,139001)
assert d['classes']==['success','force','other','timeout']
assert d['tasks']==['gear_mesh_large','peg_insert_16mm','peg_insert_12mm','rod_insert_8mm','rj45']
labels=['大齿轮','16 毫米销','12 毫米销','8 毫米杆','RJ45']
order=[models[i] for i in [0,2,1,4,3]]
def scale(k):
    return f"{d['scale'][k]:.2f}"
def wins(k):
    return d['totals'][k]['success']
def rate(k):
    return f'{100*wins(k)/N:.4f}%'
def row(*args):
    print('| '+' | '.join(map(str,args))+' |')
def head(*args):
    print()
    row(*args)
    row('---',*(['---:']*(len(args)-1)))

best=max(order,key=wins)
ties='、'.join(scale(k) for k in order if wins(k)==wins(best))
print('# 同一个 11.3 万轮模型，动作噪声减到多少合适？')
print()
print(f"五档中，{ties} 倍的成功率最高，为 {rate(best)}，共失败 {N-wins(best)} 局。",
      f"同一模型此前减半时为 {rate(models[1])}，差 {wins(best)-wins(models[1])} 局。",
      f"若要达到 99.9%，还需净减少 {max(0,N-wins(best)-102)} 次失败。",sep='')
print()
print('固定动态重开后按优势选片段训练的第 113,000 轮策略。原版求解器、完整五库、同一批初态、评测随机种子和设备顺序均不变，只把策略给出的动作标准差乘以下表系数。保留每个动作末的 50 N 判定。这是选测试噪声，不涉及续训。')
print()
print('## 总体成功和三类失败')
head('噪声倍数','成功局数','成功率','超力','其他安全失败','纯超时','共失败')
for k in order:
    a,b,c,e=[sum(col) for col in zip(*d['counts'][k])]
    assert a+b+c+e==N and a==wins(k)
    row(scale(k),f'{a:,}',rate(k),b,c,e,N-a)
print()
print('## 同一试次换噪声后，哪些结果发生变化？')
print()
print('以表中后项为参照。挽回指原本失败转为成功，新增指原本成功转为失败。成功率差和区间单位均为百分点。')
head('对比','挽回','新增失败','仍失败','净成功差','成功率差','95% 同时区间')
for k,label in [('four_five','0.40 − 0.50'),('fortyfive_five','0.45 − 0.50'),('four_fortyfive','0.40 − 0.45')]:
    x=d['detail'][k]
    y=d['items'][k]
    a,b=y['joint']
    assert x['change'][0]==x['saved']-x['lost']==round(y['pp']*1024)
    row(label,x['saved'],x['lost'],x['both'],f"{x['change'][0]:+d}",f"{y['pp']:+.4f}",f'[{a:+.4f}, {b:+.4f}]')
print()
print(f"在 0.40、0.45、0.50 倍下都失败的有 {d['common_failures']} 局。三项差值中，{sum(a['direction']!='unresolved' for a in d['items'].values())} 项同时区间不含零。")
print()
print('## 五任务各自失败局数')
head('任务',*(scale(k)+' 倍' for k in order))
for i,name in enumerate(labels):
    assert all(sum(d['counts'][k][i])==20480 for k in order)
    row(name,*(20480-d['counts'][k][i][0] for k in order))
print()
print('每档 102,400 局，五任务各 20,480 局。将同一初态槽的重复试次和全部噪声档一起保留，在每库、每任务内对 37,530 个槽配对重抽 5,000 次，种子 139001。上表三项按最大标准化偏差给 95% 同时区间。分任务及五档最高点只作描述，区间不含不同训练种子的波动或事后挑选模型的影响。')
print()
print('## 只换噪声能改善多少？')
print()
from hashlib import sha256
u=json.loads((Path(sys.argv[1])/'fineResidual139.json').read_text())
assert u['source']==sha256((Path(sys.argv[1])/'fineCheck139.json').read_bytes()).hexdigest()
head('范围','单档最佳失败','逐任务事后挑档失败','逐局事后挑档失败','始终超力','始终其他安全失败','始终超时','失败原因变化')
for z,title in [('near','0.40 至 0.50 倍三档'),('all','五档合计')]:
    g=u[z]
    r=g['whole']
    row(title,r['best'],g['task_best'],r['all_fail'],*r['same'],r['mixed'])
print()
g=u['near']
head('任务','三档均失败','始终超力','始终其他安全失败','始终超时','失败原因变化')
for name,r in zip(labels,g['tasks']):
    row(name,r['all_fail'],*r['same'],r['mixed'])
print()
print('逐任务挑档给每个任务选一个固定倍数。逐局挑档只要任一档成功就算救回。两者都看了答案，仅说明这几档在这批试次上的空间，不能当成实测成绩，也不能推断同一初态换随机种子仍会失败。')
print()
print('原表见 fineCheck139.json 和 fineResidual139.json。复算用 fine_scale.py、fine_panel.py、fine_residual.py 和 fine_note.py。')
