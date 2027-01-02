"""Read-only publisher for the original-simulator single-seed continuations."""
from pathlib import Path
from hashlib import sha256
import sys,json

ROOT=Path(sys.argv[1])
ages=(114,115,117,120)
arms={'bn':'常规单池','gsn':'梯度单池','gdna':'均分双池','gdpa':'梯度双池'}
scales={'n':'原噪声','h':'标准差减半'}
START=[101833,102138]
N=102400
def row(*args):
    print('| '+' | '.join(map(str,args))+' |')
from native_allocation import allocation
def head(*args):
    print()
    row(*args)
    row(*['---']*len(args))
def read(key):
    return json.loads((ROOT/(key+'.json')).read_bytes())
d=read('nativeMotion7000140')
t=read('nativeTrace7000140')
assert d['trace']==sha256((ROOT/'nativeTrace7000140.json').read_bytes()).hexdigest()
assert d['inputs']==9600 and set(t)==set(arms)
points=d['records']
assert tuple(map(int,points))==ages
data={}
for v in arms:
    r=read('nativeFull140'+v)
    x=allocation(r,v)
    assert x['sha']==points['120']['arms'][v]['sha']==t[v]['series'][-1]['sha']
    assert t[v]['sha_launch']==r['sha_launch'] and t[v]['run']==r['run']
    for a in ages:
        rec=read('source140'+v+str(a))
        assert rec['checkpoint']['sha']==points[str(a)]['arms'][v]['sha']
    data[v]=x

print('# 原版续训到 12 万轮，小批抽样和动作策略分别变了多少')
print()
s=data['gsn']
b=data['gdpa']
def conclusion(x):
    if x['saved']>0:
        return f"至少减少 {x['saved']:.2%}"
    return "还无法证明减少"
print(f"固定本轮数据和更新前的模型，按各自的池与均匀抽样比较，梯度单池的首批策略梯度方差{conclusion(s)}，梯度双池{conclusion(b)}。方差统计覆盖全部 7,000 轮。")
print()
print('四组从同一份 113,000 轮模型接着训练，初态从原库抽取，沿用原仿真器、原判定和原训练参数。每个小批仍有 65,536 行，每轮更新 20 次。两个双池组每轮多采一倍环境步数。')
head('组别','环境步数','完成局数','训练失败局数','模型摘要')
for v,n in arms.items():
    r=data[v]
    row(n,f"{r['steps']:,}",f"{r['finished']:,}",f"{r['failures']:,}",r['sha'][:12])
print()
print('## 哪些行反复出现')
print()
print('每行代表一次环境动作。配额组把同一行在 20 批中出现的次数记为 n，损失权重用单池 5/n、双池 2.5/n。固定模型时，每个指定小批选到该行的概率是 n/20，补权后每行对小批均值的期望系数都是原池大小的倒数。整轮按次数相加也能逐行还原。')
head('组别','每批必选的行占比','占抽样前梯度平方和','失败终止行中每批必选的比例')
for v in ('gsn','gdna','gdpa'):
    r=data[v]
    row(arms[v],*(f'{r[k]:.2%}' for k in ('forced','mass','forced_failure')))
print()
print('均分双池中一半行用两次，另一半用三次。均分的含义是尽量让不同数据行得到相近的次数，仍须补权。梯度组用每行策略梯度范数分配名额。')
head('组别','同池均匀抽样下界','配额抽样上界','全程降幅下界','首百轮下界','末百轮下界')
for v in ('gsn','gdna','gdpa'):
    r=data[v]
    row(arms[v],f"{r['low']:.5f}",f"{r['high']:.5f}",*(f'{r[k]:+.2%}' for k in ('saved','early','late')))
print()
print('每轮分别给同卡均匀无放回抽样的方差下界和配额抽样的方差上界，按轮取均值后算降幅下界。负下界表示这组界无法证明有收益。均分双池另有解析结果，同池随机决定哪些行用三次时，两种次数的区别会增加首批方差。常规单池训练沿用原抽样规则，不参与这张配额表。')
print()
print('## 第四维噪声与动作均值')
print()
print('下表是策略中实际保存的第四维动作标准差。所有测点均在测试缩放前读取。')
head('轮次',*arms.values())
row('113,000',*([f"{d['source_sd'][3]:.5f}"]*4))
for a in ages:
    row(f'{a},000',*(f"{points[str(a)]['arms'][v]['sd'][3]:.5f}" for v in arms))
print()
print('在 9,600 行固定的训练侧输入上比较前七维动作均值。只在计算时临时换回起点的观测归一化参数，读出该替换对均值的影响。两种变化可相互抵消，表中各列均方根不能直接相加。')
head('组别','轮次','相对起点的变化','换回起点归一化后的变化','两次推理间距离','第四维占原单位平方和','按起点标准差缩放后占比')
for a,p in points.items():
    for v,n in arms.items():
        x=p['arms'][v]
        row(n,a+',000',*(f"{x[k]:.4f}" for k in ('raw_rms','fixed_norm','norm_only')),
            f"{x['raw4']:.2%}",f"{x['scaled4']:.2%}")
print()
print('## 不同取数方式下，策略变化的方向有多相似')
print()
print('把每组相对起点的均值变化逐行拼成一个向量。下表是原动作单位下两个向量的余弦，越靠近 1，越接近同一方向。')
head('比较',*(str(a)+',000' for a in ages))
for k in points['120']['pair']:
    left,right=k.split('_')
    row(arms[left]+' 与 '+arms[right],*(f"{z['pair'][k]['raw']['cos']:.4f}" for z in points.values()))
print()
print('固定输入上的方向可以接近，幅度和实际接触轨迹仍会不同。上表没有估计换一池仿真数据的方差，也没有给出 20 次更新后参数位移的无偏保证。是否更容易完成任务，见同轮原五库的成功率表。')
