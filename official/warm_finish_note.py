"""Terminal diagnostics of the four already-running revised-environment trials."""
from pathlib import Path
import json,sys
from hashlib import sha256

root=Path(sys.argv[1])
def read(n):
    return json.loads((root/(n+'.json')).read_bytes())
def sig(n):
    return sha256((root/(n+'.json')).read_bytes()).hexdigest()
def row(*args):
    print('| '+' | '.join(map(str,args))+' |')
def head(*args):
    print()
    row(*args)
    row('---',*(['---:']*(len(args)-1)))
trace=read('policyTraceFull135')
before=read('policyTrace135')
legacy=read('policyOld135')['series']
axes=read('policyAxes2000135')
order={'by':'9.2 万常规','gsy':'9.2 万梯度分配','bx':'11.3 万常规','gsx':'11.3 万梯度分配'}
assert legacy[0]['sha']==trace['bx']['parent']==trace['gsx']['parent']
assert trace['bx']['start']==trace['gsx']['start']==legacy[0]['sd']
assert set(trace)==set(order)==set(before)
for t in (1000,2000):
    w=axes[str(t)]
    f=f'policyWarm{t}135'
    m=f'policyMeta{t}135'
    assert w['record']==sig(f) and read(f)['receipt']==sig(m)
    for k,b in trace.items():
        r=read(m)[k]
        assert b['series'][:5]==before[k]['series'] and len(b['series'])==10
        assert b['version']==r['code'] and b['parent']==r['parent'] and b['screen']==r['screen']
        assert b['sha_launch']==r['sha_launch'] and r['steps']==t*262144
        end=b['series'][t//200-1]
        assert end['sha']==r['checkpoint']['sha']==w['rows'][k]['sha']
        assert end['sd']==w['rows'][k]['sd'] and end['adam']==20*(t+b['age']+1)
        assert all(s['iteration']==b['age']+(i+1)*200 for i,s in enumerate(b['series']))
def sigma(k,t):
    return (trace[k]['series'][t-1]['sd'] if t else trace[k]['start'])[3]
print('# 修正版收尾，动作均值与动作噪声分别变了多少？')
print()
print(f"同一个 113,000 轮起点，续训 2,000 轮后，常规组的第四维标准差从 {sigma('bx',0):.5f} 升到 {sigma('bx',10):.5f}，按梯度分配组升到 {sigma('gsx',10):.5f}。同期旧版选片训练从同一点走到 {legacy[10]['sd'][3]:.5f}。")
print()
print('本表核对换回原版前已经开跑的四组实验。每组跑满 2,000 轮，采集 524,288,000 步。下列读数只检查模型自身变化，未新增修正版五库测试。此前五库测试只覆盖其中一部分中间点。')
print()
print('## 每 200 轮的第四维动作标准差')
print()
print('各值均为训练模型中的原值，尚未乘任何测试倍数。旧版列沿用当时的中途重开、优势选片和选片后再标准化。其余四列用修正版，从保留的完整初态开局。')
head('续训轮数','旧版 11.3 万选片',*order.values())
for i in range(11):
    assert legacy[i]['iteration']==113000+i*200
    row(f'{i*200:,}',f"{legacy[i]['sd'][3]:.5f}",*(f'{sigma(k,i):.5f}' for k in order))
print()
print('## 第四维占动作均值变化的多少')
print()
print('在同一份 9,600 行训练侧输入上，读出前七维动作均值。分别在原始动作单位下计算均方根，以及除以各维起点标准差后重新计算。两列占比均为第四维均值变化的平方和除以全部七维的平方和。这里读的是执行限幅前的均值，不能从中直接推算接触力。')
head('组别','续训轮数','原单位变化','第四维占比','按起点标准差换算','换算后第四维占比')
for k,n in order.items():
    for t in (1000,2000):
        z=axes[str(t)]['rows'][k]
        row(n,f'{t:,}',f"{z['raw_rms']:.4f}",f"{z['raw4']:.2%}",f"{z['scaled_rms']:.4f}",f"{z['scaled4']:.2%}")
print()
z=axes['1000']['rows']['gsx']
print(f"例如从 113,000 轮起的梯度分配组，前 1,000 轮第四维按原单位只占 {z['raw4']:.2%}，除以各维起点标准差后占 {z['scaled4']:.2%}。起点第四维的标准差很小，会放大这一维的相对变化。")
print()
print('## 同起点两种取数的动作均值是否朝同一方向变动')
head('起点','续训轮数','方向余弦','两组均值间距')
for name in ('q92stepwise92','b116bendw113'):
    for t in (1000,2000):
        z=read(f'policyWarm{t}135')['panels'][name]['distance']['uniform']
        assert z['n']==9600
        row('92,000' if name.startswith('q') else '113,000',f'{t:,}',f"{z['cos']:.4f}",f"{z['rms']:.4f}")
print()
print('方向余弦比较两组相对起点的均值变化。间距用两组之间的均方根差。两项均先按起点标准差换算。旧版与修正版还同时改变了数据来源、标准化流程和训练随机序列，无法从这些差值单独估算求解器的影响。')
print()
print('读取训练存档用 warm_trace.py 与 warm_legacy.py，动作均值对照用 warm_motion.py 与 warm_axes.py，保留每个时点的模型摘要、Adam 步数及标准差。')
