"""Publish seven-setting paired data and leave-one-bank-out checks on the same policy."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np

root=Path(sys.argv[1])
d=json.loads((root/'lowCheck139.json').read_bytes())
assert d['origin']==sha256((root/'fineCheck139.json').read_bytes()).hexdigest()
names=d['order']
N=102400
rates=[int(round(100*d['scale'][k])) for k in names]
assert rates==[100,60,50,45,40,35,30] and len(names)==7
assert d['family']==21 and d['draws']==5000 and d['seed']==139002
assert d['classes']==['success','force','other','timeout']
assert d['slots']==37530 and d['trials']==N and d['at']==113000 and d['machine']=='original'
assert d['tasks']==['gear_mesh_large','peg_insert_16mm','peg_insert_12mm','rod_insert_8mm','rj45']
labels=['大齿轮','16 毫米销','12 毫米销','8 毫米杆','RJ45']
ch=d['choices']
F=np.array(ch['fail'])
assert F.shape==(5,5,7) and np.min(F)>=0
A=F.sum(0)
T=A.sum(0)
assert T.min()==ch['fixed'] and T[4]==252 and T[2]==262
assert sum(A.min(1))==ch['oracle']
assert T.argmin()==ch['best']
def row(*a):
    print('| '+' | '.join(map(str,a))+' |')
def head(*a):
    print()
    row(*a)
    row('---',*(['---:']*(len(a)-1)))
def factor(i):
    return f'{rates[i]/100:.2f}'
def pct(f):
    return f'{100*(1-f/N):.4f}%'
def values(ix):
    return '、'.join(map(factor,ix))
print('# 原版 11.3 万轮模型的七档噪声对照')
print()
b=ch['best']
ties=values(np.where(T==T.min())[0])
print(f"五个任务统一用一个倍数，{ties} 倍的成功率最高，为 {pct(T[b])}，共失败 {T[b]} 局。相对 0.40 倍净多成功 {T[4]-T[b]} 局。按 102,400 局计算，要达到 99.9% 最多能失败 102 局，还差 {max(0,T[b]-102)} 局。")
print()
print("固定同一份策略、原仿真器、原五库初态、随机种子和显卡顺序，只改测试动作标准差的倍数。各档每个任务测 20,480 局。看过前五档的结果后才补 0.35 和 0.30 倍，因此以下比较用于探索。")
print()
print('## 噪声降低时，哪些失败变多了？')
head('倍数','成功率','成功局数','超力','其他安全失败','纯超时','共失败')
for i,k in enumerate(names):
    c=np.array(d['counts'][k])
    win,h,o,t=c.sum(0)
    assert win==d['totals'][k]['success']==N-T[i] and h+o+t==T[i]
    assert np.array_equal(c[:,1:].sum(1),A[:,i])
    row(factor(i),pct(T[i]),f'{win:,}',h,o,t,T[i])
print()
head('任务',*(factor(i) for i in range(7)),'七档均失败')
for j,name in enumerate(labels):
    row(name,*A[j],ch['by_task'][j])
print()
h,o,t=ch['types']
cc=ch['common_failure']
print(f'各任务表内为失败局数。同一试次七档都失败的有 {cc} 局，其中 {h} 局始终超力，{o} 局始终是其他安全失败，{t} 局始终超时，其余 {cc-h-o-t} 局的失败原因有变。这里保留同一试次的配对关系，换随机种子后可能改变。')
print()
print('## 按任务分别选倍数，可以多救多少？')
print()
print(f"看过全部结果再给五任务依次挑 {values(ch['task'])} 倍，合计失败 {ch['oracle']} 局，比全任务共用最佳档少 {T[b]-ch['oracle']} 局。这是事后选档的乐观结果。")
print()
print('更贴近实用的检查是每次只用四库选档，剩下一库只计分，轮流留出五次。并列时选噪声较大的一档。下表为各库的选档结果，分任务倍数按上表任务顺序列出。每个库参与计分一次。')
head('留出库','统一倍数','分任务倍数','统一档失败','分任务失败','分任务净增成功')
for j,r in enumerate(ch['folds']):
    common,own=sum(r['common_fail']),sum(r['task_fail'])
    train=A-F[j]
    assert j==r['bank'] and train.sum(0).argmin()==r['common'] and train.argmin(1).tolist()==r['by_task']
    row(j+1,factor(r['common']),values(r['by_task']),common,own,f'{common-own:+d}')
print()
c,s=ch['held_common'],ch['held_task']
a=ch['paired']['task_common']
assert c-s==a['saved']-a['lost']
print(f"合并五次，统一选档失败 {c} 局，成功率 {pct(c)}。分任务选档失败 {s} 局，成功率 {pct(s)}，挽回 {a['saved']} 局，新增失败 {a['lost']} 局，净增成功 {c-s:+d} 局。")
print()
print('这个检查只隔开选倍数和计分。模型和候选档位参考过五库结果，五次选档也共享部分数据，不能视作在全新测试集上确认。逐局看完结果再挑倍数无法用于部署。')
print()
print('## 七档逐局配对')
print()
print('前档减后档。挽回指后档失败而前档成功，新增指后档成功而前档失败。成功率差和区间的单位均为百分点。')
head('比较','挽回','新增失败','共同失败','净成功差','成功率差','95% 同时区间')
for j in range(1,7):
    for i in range(j):
        k=f'{rates[j]}_{rates[i]}'
        r=d['detail'][k]
        x=d['items'][k]
        diff=T[i]-T[j]
        assert r['saved']+r['both']==T[i] and r['lost']+r['both']==T[j]
        assert diff==r['change'][0]==round(x['pp']*1024)
        lo,hi=x['joint']
        row(f'{factor(j)} − {factor(i)}',r['saved'],r['lost'],r['both'],f'{diff:+d}',f"{x['pp']:+.4f}",f'[{lo:+.4f}, {hi:+.4f}]')
print()
print('在每库每任务内对 37,530 个初态槽配对重抽 5,000 次，保留同槽全部试次和档位，种子 139002。按 21 项差值的最大标准化偏差计算 95% 同时区间，故与先前只比较三项时的区间宽度不同。区间不包含训练种子和看过结果后选择模型的波动。')
print()
print('原表为 lowCheck139.json，先前五档为 fineCheck139.json。用 low_scale.py、low_panel.py、test_low_panel.py 和 low_note.py 复核。')
