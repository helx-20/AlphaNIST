"""Compare real Adam movement after 20 updates while separating order and collection."""
from pathlib import Path
import hashlib,json,sys

def row(*cells):
    print('| '+' | '.join(map(str,cells))+' |')
def head(*cells):
    print()
    row(*cells)
    row(*['---']*len(cells))
root=Path(sys.argv[1])
def read(file):
    return json.loads((root/(file+'.json')).read_bytes())
d=read("rankedResults97")
assert d['n']==48 and d['seed']==970254 and d['draws']==10000 and len(d['results'])==13
assert d['steps']==150994944
pool=root/"rankedReplayFormal97.json"
assert d['source']==hashlib.sha256(pool.read_bytes()).hexdigest()
rec=read('rankedReplayFormal97')
pilot=read('rankedReplayPilot97')
assert pilot['part']=='pilot' and pilot['n']==1 and rec['part']=='formal'
for k in ('methods','initial','actor','solver','screen','law'):
    assert rec[k]==pilot[k]
assert d['methods']==rec['methods']
methods={'same':'常规单池','single':'梯度单池','gsza':'分层单池','equal':'均分双池','double':'梯度双池','gdza':'分层双池','gqna':'梯度四池','gqza':'分层四池'}
assert list(methods)==d['methods']
ks=('first','within','total','mse','unit','unit_between','unit_within')
assert sum(s[k] is not None for s in d['results'].values() for k in ks)==d['estimated']

def stat(x):
    if x is None:return '不可估'
    l,h=x['interval']
    return f"{x['ratio']:.3f} [{l:.3f}, {h:.3f}]"

def describe(s):
    if s is None:return '分母不稳定，无法估计比值'
    a,b=s['interval']
    if b<1:return f"下降 {(1-s['ratio'])*100:.1f}%"
    if a>1:return f"上升 {(s['ratio']-1)*100:.1f}%"
    return '尚未分出升降'

p=d['results']['gqza_vs_same']
print('# 113,000 轮固定模型重放，首批方差的变化能否传到一整轮？')
print()
print(f"分层四池与常规单池相比，首批策略梯度总方差{describe(p['first'])}，20 次更新后参数位移总方差{describe(p['total'])}。位移总方差比为 **{stat(p['total'])}**，计入相对常规组的均值偏移后，均方误差比为 **{stat(p['mse'])}**。")
print()
print("同一份 113,000 轮模型、优化器和观测统计，每组模拟四份独立数据，八种取数方式分别用前一、二、四份，顺序各抽两遍。每次开始都恢复原模型，按真实 PPO 和 Adam 连续更新 20 次，观测统计按原流程处理。两卡共采 150,994,944 个仿真步，取每道最后 32 步。四池每轮用到的采样量是单池的四倍，每小批都更新 65,536 行。")
print()
print("分层单池按第四维标准差的梯度排序，分层双池和四池再用第四维均值梯度细分。单池的两种梯度取数同时存在排列规则差异。所有补权在固定参数下还原原池平均梯度，连续更新后的位移可以有不同的期望。双池和四池在两卡上顺序收集，不能保证数值求和次序与多卡实训相同。")
print()
print('## 同一数据换顺序、换一份数据，各贡献多少波动')
print()
print('参数位移是第 20 次更新结束时与起点的差。每套顺序的位移除以自身长度得到方向。顺序方差用同组两次结果的差平方除以二，再跨组平均。换池项用总方差减顺序方差估计，可能因有限样本为负。')
head('方法','首批总方差','位移顺序方差','位移换池方差','位移总方差','平均位移长度','方向总方差')
for j,m in enumerate(methods.values()):
    row(m,*[f'{v[j]:.6g}' for v in (d['total'][0],d['order'][1],d['between'][1],d['total'][1],d['length'][1],d['total'][2])])
print()
print('## 相同起点上的 13 对比较')
print()
print(f"每格为前者除以后者，方括号是 95% 同时区间。48 组配对留一，10,000 次共同随机符号，临界倍数 {d['critical']:.5f}。91 项中可估 {d['estimated']} 项。均方误差比用前者位移总方差加上两组平均位移差的平方，再除以后者的位移总方差。均值项用异组内积估计。")
for cap in (('首批总方差','位移顺序方差','位移总方差','均方误差比'),('方向总方差','方向换池方差','方向顺序方差')):
    head('比较',*cap)
    for name,b in d['results'].items():
        i,j=name.split('_vs_')
        row(methods[i]+' / '+methods[j],*[stat(b[key]) for key in (ks[:4] if len(cap)==4 else ks[4:])])
    print()
print('## 第四维动作标准差为何变化')
print()
x=d['scale']
print(f"起点标准差为 {x['initial']:.6f}。下表给出最小化损失的梯度。负数会使普通梯度下降增大标准差，实际位移还受 Adam 历史状态影响。冻结全池列按各方法使用的数据，各算一次完整的起点梯度。首批误差按每次首批与同组冻结梯度之差计算均方根。")
head('方法','冻结全池','首批误差','首批梯度','后 19 批平均梯度','首批位移','后 19 批累积位移','整轮位移')
for j,m in enumerate(methods.values()):
    row(m,*[f'{v[j]:.6g}' for v in (x['frozen'],x['start_rmse'],x['first']['gradient'],x['rest']['gradient'],x['first']['shift'],x['rest']['shift'],x['overall']['shift'])])
print()
print('逐步按实际平均权重和标准差算出熵项，再从裁剪前总梯度中扣掉熵项得到优势项。后者已包含 PPO 的概率比截断。各行均为 20 次的平均，最后两列按 48 组和两次抽签合计。')
head('方法','优势项','熵项','裁剪前合计','裁剪后合计','梯度为负','实际上升')
z=x['overall']
for j,m in enumerate(methods.values()):
    row(m,*[f'{z[k][j]:.6g}' for k in ('actor','entropy','gradient','clipped')],*[f'{z[k][j]*100:.2f}%' for k in ('negative','increase')])
print()
print('熵和优势能在梯度上相加。裁剪、动量和二阶矩共同决定 Adam 的位移，不能把梯度加项的比例直接当作各自带来的位移。重放不产生候选模型，长期效果以原仿真器五库评测为准。')
