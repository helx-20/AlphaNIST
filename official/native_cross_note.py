"""Original-engine, matched trial diagnosis. No edited actor is a training-model record."""
import json,sys
from hashlib import sha256
from pathlib import Path
import numpy as np

D=Path(sys.argv[1])
x=json.loads((D/'nativeCrossFixed140.json').read_bytes())
assert x['source']==sha256((D/'point140gdna114.json').read_bytes()).hexdigest()
assert x['family']==12 and x['seed']==140002 and x['draws']==5000
assert x['classes']==['success','force','other','timeout'] and x['diagnostic_only']
names=x['order']
assert names==['quietfive113','nativegdnah114','crossoldall114','crossnewall114','crossoldfour114','crossnewfour114']
rows=[x['totals'][k]['success'] for k in names]
assert rows[0]==102138 and rows[1]-rows[0]==x['whole']['total'][0]
a,b=[np.array(json.loads((D/(k+'.json')).read_bytes())['changed']) for k in names[:2]]
for j,k in enumerate(names[2:]):
    f=D/(k+'.json')
    assert sha256(f.read_bytes()).hexdigest()==x['evidence'][k][0]
    z=json.loads(f.read_bytes())
    assert z['diagnostic_only'] and z['before']['mean']==z['after']['mean'] and z['n']==9600
    r=(a if j%2==0 else b).copy()
    p=b if j%2==0 else a
    r[:]=p if j<2 else r
    r[3]=p[3]
    assert z['changed']==r.tolist()
def row(*args):print('| '+' | '.join(map(str,args))+' |')
def head(*args):
    print()
    row(*args)
    row('---',*(['---:']*(len(args)-1)))
def f(a):return f'{a:+g}' if a!=0 else '0'
def n(code):return f(x['whole'][code][0])
def ci(code):
    m=x['items'][code]
    assert abs(m['pp']*1024-x['whole'][code][0])<1.e-7
    return '不可估' if m['joint'] is None else '[{:+.4f}, {:+.4f}]'.format(*m['joint'])
labels=['原始两点总差','先换全部标准差','后换全部标准差','全部标准差平均','其余参数平均','全部后换减先换',
        '先换第四维','后换第四维','第四维平均','其余部分平均','第四维后换减先换','全维平均减第四维平均']
print('# 同一轮续训前后，把网络与动作噪声分开看')
print()
print(f"在原版均分双池从 113,000 轮续到 114,000 轮时，动作噪声减半档的成功率从 {rows[0]/1024:.4f}% 到 {rows[1]/1024:.4f}%，净成功差为 {n('total')} 局。按两种替换顺序取平均，换全部动作标准差贡献 {n('all_avg')} 局，换其余参数贡献 {n('all_rest')} 局。")
print()
print(f"只换第四维的平均变化为 {n('four_avg')} 局。第四维是全部标准差的一部分，这两项有重叠。两张表里的平均变化都允许半局，代表两种替换顺序的算术平均。")
print()
print('## 原模型与四个专用测试副本')
print()
print('新、旧分别指 114,000 轮和 113,000 轮。网络一栏包含动作均值和观测归一化。实际送入测试的八维标准差均已经减半。除了新旧原模型，其余四行只用于核对原因，不参与最佳模型或 99.9% 判定。')
head('网络','标准差来源','第四维','成功局数','成功率','失败局数')
for j,((m,s),k,w) in enumerate(zip([('旧','全旧'),('新','全新'),('旧','全新'),('新','全旧'),('旧','第四维新'),('新','第四维旧')],names,rows,strict=True)):
    v=json.loads((D/(k+'.json')).read_bytes())['changed'][3]
    row(m,s,f'{v:.6f}',f'{w:,}',f'{w/1024:.4f}%',f'{102400-w:,}')
print()
print('## 成败逐局互转')
print()
print('先换表示在旧网络上把指定标准差从旧值换到新值，后换表示保留其余新参数再做这次替换。两者分别回答替换同一组标准差在两种背景下产生的变化。')
head('替换项目','挽回','新增失败','均失败','净成功','超力变化','其他安全失败变化','纯超时变化')
for code in ('total','all_first','all_last','four_first','four_last'):
    d=x['pairs'][code]
    assert d['change'][0]==d['saved']-d['lost'] and sum(d['change'])==0
    row(labels[x['columns'].index(code)],d['saved'],d['lost'],d['both'],*map(f,d['change']))
print()
print('## 先后顺序与区间')
print()
print('成功差为正代表成功更多，百分数的差与区间均按百分点计。其余变化为总差减对应的平均值。后换减先换衡量替换的效果随其余参数改变了多少。')
head('比较','净成功差','成功率差','95% 同时区间')
for title,k in zip(labels,x['columns'],strict=True):
    row(title,n(k),f"{x['items'][k]['pp']:+.4f}",ci(k))
print()
print('## 五个任务的净成功差')
head('任务','总差','换全维','换其余参数','仅换第四维','换第四维以外部分')
a=np.array(x['by_task'])
assert a.shape==(5,12,4) and np.array_equal(a.sum(0),[x['whole'][k] for k in x['columns']])
for name,entry in zip(['大齿轮','16 毫米销','12 毫米销','8 毫米杆','RJ45'],a[:,:,0],strict=True):
    assert entry[0]==entry[3]+entry[4]==entry[8]+entry[9]
    row(name,*map(f,entry[[0,3,4,8,9]]))
print()
print('五个任务按两种顺序的平均拆分。第四维和其余七维可能相互影响，不能把全维与单维之差解释为另七维单独作用。')
print()
print('原版五库每组 102,400 局，按同一初态、道号、评测种子、设备配对。每库每任务内按槽重抽 5,000 次，保留 37,530 个槽内的全部重复试次，种子 140002。12 项共同校准，未包含训练种子的差异。这里只观察测试时互换噪声的变化，不能推出训练时改变噪声的后果。')
print()
print('初次制表时两列顺序不一致，核对模型名时发现并拦下。此处用六个模型名绑定列顺序，从同一批原件重算全部比较和区间。')
print()
print('数据见 nativeCrossFixed140.json。使用 native_cross.py、native_cross_panel.py、test_native_cross.py 和 native_cross_note.py 复算。native_cross_check.py 从 30 份逐局记录独立核对 12 项及其区间，端点最大绝对差小于 2×10⁻¹⁵ 个百分点。')
