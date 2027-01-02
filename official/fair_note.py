"""Primary and supplemental scores have separate device orders."""
import numpy as np
import json,sys,hashlib
from pathlib import Path
D=Path(sys.argv[1])
a=int(sys.argv[2])
assert a in [113,120]

def read(k): return json.loads((D/(k+'.json')).read_bytes())

def sha(f): return hashlib.sha256((D/f).read_bytes()).hexdigest()

def row(*args):print('| '+' | '.join(map(str,args))+' |')

def head(*args):
    print()
    row(*args)
    row('---',*(['---:']*(len(args)-1)))

def span(x):
    t=x['joint']
    return '不可估' if t is None else '[{:+.4f}, {:+.4f}]'.format(*t)

def model(k):return '官方 '+k[1:]+' 千轮' if k[0]=='p' else '旧高分 113 千轮'

def key(v,p):return 'fair'+v[0]+p+v[1:]

def pct(s):return f'{s/1024:.4f}%'

x=read('fairPoint138a'+str(a))
assert x['family']==len(x['items'])==(11 if a==113 else 22)
assert x['cut']==a and x['trials']==102400 and x['seed']==138277 and x['draws']==5000
reference={'b116bendw113':'bendPoint113.json','quietfive113':'quietCheck136.json',
           'finefour113':'fineCheck139.json','a120ppo113':'summit138At113.json'}
if a==120:reference['a120ppo120']='summit138At120.json'
assert set(reference)==set(x['reference'])
assert all(sha(reference[k])==d for k,d in x['reference'].items())
groups=['w113','p113']+(['p120'] if a==120 else [])
c=x['counts']
modes=dict(n='原噪声',h='0.50 倍',f='0.40 倍')
palette={key(v,p):[model(v),modes[p]] for v in groups for p in modes}
assert set(c)==set(palette)==set(x['metadata'])
for k,d in x['metadata'].items():
    assert sha(k+'.json')==d['file']
    assert sum(c[k])==102400
    assert all(r['logs'][r['alias'][k]]['gpu']==1 for r in x['rows'])
    z=read(k)
    assert z['sha']==d['sha'] and z['source']==d['source'] and z['n']==9600 and z['before']['mean']==z['after']['mean']
    assert np.allclose(np.array(d['sigma'])*z['factor'],d['changed'],rtol=1.e-7,atol=0)
base={key('w113',p):n for p,n in zip(modes,[101833,102138,102148],strict=True)}
for v in groups[1:]:
    old=read('summit138At'+v[1:])
    base[key(v,'n')]=old['totals']['a120ppo'+v[1:]]['success']
    assert all(x['metadata'][key(v,p)]['source']==old['training']['a120ppo'+v[1:]]['sha'] for p in modes)
print('# 同卡对照，官方策略也把测试噪声降下来会怎样？' if a==113 else '# 官方策略多训 7,000 轮后，各噪声档表现如何？')
print()
if a==113:
    s=[c[key('p113',p)][0] for p in modes]
    print('官方 113,000 轮在原噪声、0.50 倍和 0.40 倍下依次为 '+ '、'.join(map(pct,s))+'。')
    print('旧高分模型减去官方同轮模型，三档成功差依次为 '+ '、'.join(f'{c[key("w113",p)][0]-v:+,}' for p,v in zip(modes,s,strict=True))+' 局。')
else:
    print('官方策略从 113,000 轮练到 120,000 轮，原噪声、0.50 倍和 0.40 倍下净成功差依次为 '+ '、'.join(f'{c[key("p120",p)][0]-c[key("p113",p)][0]:+,}' for p in modes)+' 局。')
    print('终点三档依次为 '+ '、'.join(pct(c[key('p120',p)][0]) for p in modes)+'。')
print()
print('每行对应原仿真器五库 102,400 局。本次统一用评测卡 1，以便逐局比较。旧高分指之前采用中途重开和优势选片的模型。按既定卡序产生的原成绩保留在右栏。空白表示没有按旧卡序测过该档。')
head('模型','测试倍率','同卡成功率','成功局数','超力','其他安全失败','纯超时','原卡序成功率')
for k,(v,p) in palette.items():
    s,h,r,t=c[k]
    row(v,p,pct(s),f'{s:,}',h,r,t,pct(base[k]) if k in base else '')
print('\n## 成功率差与逐局互转\n')
print('挽回指右组失败而左组成功，丢失指右组成功而左组失败。成功和超力差均按左组减右组。成功率差和区间以百分点计。')
head('左组','右组','挽回','丢失','净成功','超力差','其他安全失败差','超时差','成功率差','95% 同时区间')
for k,(u,v) in x['pairs'].items():
    r=x['detail'][k]
    d=x['items'][k]
    delta=np.subtract(c[u],c[v])
    assert list(delta)==r['change'] and delta.sum()==0
    assert delta[0]==r['saved']-r['lost']==sum(r['by_bank'])
    assert abs(delta[0]-d['pp']*1024)<1.e-7
    row(' '.join(palette[u]),' '.join(palette[v]),r['saved'],r['lost'],*[f'{z:+d}' for z in delta],f"{d['pp']:+.4f}",span(d))
print('\n## 调整噪声后，差距变了多少\n')
print('正数表示相对原噪声，减噪后左组的优势扩大或劣势缩小。')
head('比较','倍率','相对原噪声的净成功差变化','差值变化（百分点）','95% 同时区间')
for k,(u,v) in x['gaps'].items():
    d=x['items'][k]
    t=x['detail'][u]['change'][0]-x['detail'][v]['change'][0]
    assert abs(d['pp']*1024-t)<1.e-7
    s,r,p=u.split('_')
    row(model(s)+' − '+model(r),modes[p],f'{t:+d}',f"{d['pp']:+.4f}",span(d))
print('\n## 口径和限制\n')
print(f"本表复用 {x['existing']} 份同卡记录、补齐 {x['added']} 份，逐张量核对策略，再逐局核对初态、任务、道和种子。按库和任务分层，对 37,530 个初态槽整体重抽 5,000 次，种子 138277。{x['family']} 项差值共同校准。区间只覆盖评测初态的抽样波动。")
print()
print('倍数乘各自模型的动作标准差，绝对噪声未必相同。高分模型经过多次试验择优，训练方式及数据预算都与官方组不同。组间差异不能单独归因于某一项取数方法，也不能说明旧选片方式的梯度期望无偏。')
print()
print(f'[对照方案](FAIR_NOISE_PLAN_CN.md)给出预先固定的组别和比较。数据见 fairPoint138a{a}.json。')
