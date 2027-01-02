"""Report a separately fixed 0.40 evaluation without changing the primary two-scale comparisons."""
from pathlib import Path
from hashlib import sha256
import sys,json

root=Path(sys.argv[1])
end=int(sys.argv[2])
assert end in (115,120)
ages=(115,120) if end==120 else (115,)
names={'bn':'常规单池','gsn':'梯度单池','gdna':'均分双池','gdpa':'梯度双池',
       'gsza':'分层单池','gdza':'分层双池'}
N=102400
source=[101833,102138,102148]
origin=102148
def read(name):
    return json.loads((root/name).read_bytes())
def sha(name):
    return sha256((root/name).read_bytes()).hexdigest()
def rate(n):
    return f'{n/1024:.4f}%'
def row(*cells):
    print('| '+' | '.join(map(str,cells))+' |')
def head(*cells):
    print()
    row(*cells)
    row(*['---']*len(cells))

info={}
if end==120:
    d=read('fortyJoint140.json')
    assert d['seed']==140261 and d['family']==len(d['items'])==54 and len(d['hashes'])==24
    for k,h in d['hashes'].items():assert sha(k)==h

def effect(k,n):
    if end<120:return f"{n:+d}"
    w=d['items'][k]
    assert abs(w['pp']*1024-n)<1.e-6
    if w['joint'] is None:return f'{n:+d} [不可估]'
    a,b=[1024*v for v in w['joint']]
    return f'{n:+d} [{a:+.1f}, {b:+.1f}]'

for v in names:
    for a in ages:
        main='widePoint97' if v in ('gsza','gdza') else 'point140'
        f='fortyPoint140'+v+str(a)+'.json'
        b=main+v+str(a)+'.json'
        if end==120:assert f in d['hashes'] and b in d['hashes']
        y,x=read(f),read(b)
        assert x['arm']==y['arm']==v and x['at']==y['at']==a*1000
        assert x['manifest']==y['manifest'] and x['trials']==y['trials']==N
        assert x['slots']==y['slots']==37530
        assert list(map(x['scale'].get,x['order']))==[1.,.5,1.,.5]
        assert list(map(y['scale'].get,y['order']))==[1.,.4,.4]
        assert x['order'][0]==y['order'][0] and x['evidence'][x['order'][0]]==y['evidence'][y['order'][0]]
        assert all(read(k+'.json')['train']==read(y['order'][2]+'.json')['train'] for k in x['order'][2:])
        o,h,n,u=[x['totals'][k]['success'] for k in x['order']]
        z,f0,m=[y['totals'][k]['success'] for k in y['order']]
        assert z==o and [o,h,f0]==source and y['detail']['change'][0]==m-f0
        info[v,a]=(n,u,m,y['detail'])

def color(best):
    v,a=best
    y=info[best][2]
    return f'{names[v]} {a},000 轮，{rate(y)}（{y:,} / {N:,}）'

print(f'# 0.40 倍噪声补测到 {end},000 轮')
print()
mx=max(info,key=lambda k:info[k][2])
n=info[mx][2]
ties=[k for k in info if info[k][2]==n]
suffix='，'.join(map(color,ties))
print(f"补测范围内最高为 **{suffix}**。相对 113,000 轮的 99.7539%，净成功 {n-origin:+d} 局。")
print()
if n>=102298:
    print(f'这次共失败 {N-n} 局，达到单种子 99.9% 的数值目标。下一步要区分沿用的起点、训练中的采样和测试降噪各自的作用。')
else:
    print(f'这次共失败 {N-n} 局。达到单种子 99.9% 还需净减少 {102298-n} 次。')
print()
print('本表使用原版仿真和原库，训练用原噪声，只在测试时缩放八维标准差。改用四成噪声训练后，两种尚未启动的原噪声四池组取消。本表保留六组，已有部分较早点的原噪声结果，按探索性分析解读。每个条件 102,400 局，37,530 个初态。同一训练池内，固定策略时每个小批的平均梯度期望与原池相同。常规和梯度单池每轮采 262,144 行，双池多用一倍的采集量，20 次参数更新的行数不变。')
print()
print('## 同模型的三个噪声档')
for a in ages:
    head('模型','原噪声','0.50 倍','0.40 倍','0.40 倍失败数')
    row('起点 113,000',*map(rate,source),N-origin)
    for v,label in names.items():
        n,h,m,_=info[v,a]
        row(f'{label} {a},000',rate(n),rate(h),rate(m),N-m)
    print()
print('## 0.40 倍相对起点的逐局变化')
print()
print('挽回是起点失败、续训后成功。新增失败按相反方向计。三类失败变化均为续训后减去起点，合计等于净成功差的相反数。')
head('模型','挽回','新增失败','净成功','超力','其他安全失败','纯超时')
for (v,a),(_,_,m,p) in info.items():
    assert p['saved']-p['lost']==m-origin and sum(p['change'])==0
    row(f'{names[v]} {a},000',p['saved'],p['lost'],*[f'{int(z):+d}' for z in p['change']])
print()
print('## 训练和减噪的效果分别有多大')
print()
print('下表以净成功局数表示。起点由减半调至 0.40 倍多成功 10 局，由原噪声调至 0.40 倍多成功 315 局。最后两列用续训后相同两档之间的差，分别扣掉这 10 局和 315 局。正值表示减噪对续训后的模型帮助更多。')
print()
if end==120:
    print(f"方括号为 54 项共用的 95% 同时区间。按库和任务分层、按初态配对重抽 5,000 次，种子 140261，临界倍数 {d['critical']:.5f}。")
else:
    print("这里只列描述性净差。等 120,000 轮全部测完后，按余下 54 项共同计算区间。")
head('模型','相对 113,000 轮同档','同轮相对减半','减半到四成的收益变化','原噪声到四成的收益变化')
for (v,a),(x,h,t,p) in info.items():
    r=f'{v}_{a}_'
    row(f'{names[v]} {a},000',effect(r+'origin',t-origin),effect(r+'half',t-h),
        effect(r+'half_change',t-h-10),effect(r+'raw_change',t-x-315))
print()
if end==120:
    head('组别','115,000 到 120,000 轮同档净成功变化')
    for v in names:
        row(names[v],effect(v+'_tail',info[v,120][2]-info[v,115][2]))
    print()
print('0.40 倍来自起点的七档比较。只要原始标准差在训练中改变，相同倍数就不保证实际噪声相同。每组只有一次续训，多组最高点仍需结合整组结果看。区间只衡量评测样本的变化。')
