"""Compare the rebound of the fourth action deviation across two training environments."""
from pathlib import Path
import json
from hashlib import sha256
from math import isfinite
import numpy as np

HERE=Path(__file__).resolve().parent
PARENT='f8e2dbdf717b83c3d914daa2a2b1cc534670df9e1776dd260d346f1140b97fd5'
CORRECTED='63ced9898430846558861e9382797f93da7394ffd276be57e7ee205bf3b2c7d1'
FULL='8a39d2abd3999ab73c34db2476849cddf303ce389b35826850f9a700589b4a90'


def read(f,h=None):
    b=(HERE/(f+'.json')).read_bytes()
    if h is not None:
        assert sha256(b).hexdigest()==h
    return json.loads(b)


def row(*v):
    print('| '+' | '.join(map(str,v))+' |')


def head(*v):
    row(*v)
    row(*['---']*len(v))


w=read('policyOld135','f0f08f2c2be3a72f6dd6c1017b0914bbd2f076cd1087c93e2a65fda92ca02ca2')
assert w['tag']=='BendwGrowplainS94U4000' and w['series'][0]['sha']==PARENT
wr=read(w['tag'])
assert wr['entropy_on']==4000 and wr['entropy_off']==0
z=read('policyTraceFull135')
native=read('sameStart140')
assert set(native)=={'bn','gsn'}
z.update(native)
names={'bx':'修正版常规','bn':'原版常规','gsx':'修正版梯度取数','gsn':'原版梯度取数'}
series={'w':w['series'][:11]}
for v in names:
    r=z[v]
    original=v in native
    expected=7000 if original else 2000
    method='Rows' if v.startswith('gs') else 'Base'
    assert r['run']==f'Clean{method}{v}GrowplainS96U{expected}'
    assert r['screen']==(FULL if original else CORRECTED)
    assert r['updates']==2000 and r['parent']==PARENT and r['age']==113000
    assert r['start']==series['w'][0]['sd']
    series[v]=[series['w'][0]]+r['series']
    if original:
        s=read('source140'+v+'115')
        assert s['run']==r['run'] and s['reader'] and s['code']==r['version'] and s['sha_launch']==r['sha_launch']
        assert s['checkpoint']['sha']==r['series'][-1]['sha']
        assert s['steps']==524288000
for v,q in series.items():
    assert [k['iteration'] for k in q]==list(range(113000,115001,200))
    assert all(len(k['sd'])==8 and all(isfinite(x) and x>0 for x in k['sd']) for k in q)
s={v:[k['sd'][3] for k in q] for v,q in series.items()}
print('# 恢复原版仿真器后，第四维动作噪声还会回升吗？\n')
print('同一份 113,000 轮模型出发，完整开局的四组在续训 1,000 轮后第四维动作标准差都增大。按原先的动态重开和选片方法继续时，这项标准差下降。就这几条轨迹看，回升在两版中都出现，恢复原版并未消除它。\n')
print('## 每 200 轮读取训练模型\n')
print('表中是策略本身的第四维动作标准差，尚未乘测试噪声系数。每对都使用种子 96、97，常规组整池打乱，梯度取数组按梯度大小分配使用次数并补权。两组每轮都收 262,144 行。\n')
head('轮次',*names.values(),'原版旧选片')
for j in range(11):
    row(f'{113000+j*200:,}',*(f'{s[v][j]:.6f}' for v in (*names,'w')))
print('\n从同一检查点恢复后，两版取数都从初态开局，保留原训练设置。旧选片列来自此前持续跑到 116,000 轮的原版训练，使用按历史调整的开局表、中途重开、按优势选片和选后标准化。随机流和接续方式也不同。旧列用来对照方向，无法仅凭这几组把差异归给其中某一项。\n')
print('## 按梯度取数后，各自环境的五库结果\n')
print('只列两版都测过的 114,000 轮。每行用本环境的起点做参照，各 102,400 局。最后一列为起点和终点改用不同显卡的库数。\n')
head('仿真器','测试噪声','起点','1,000 轮后','多成功','超力变化','其他安全失败变化','超时变化','换卡库数')
c=read('cleanWarmStep135','7c7ec5a85d5e9f3050a41d6b348c19aa99ca3467122a31ea202d19e793958472')
d=read('point140gsn114')
e=read('source140gsn114')
assert e['checkpoint']['sha']==series['gsn'][5]['sha']
assert d['trials']==102400 and d['slots']==37530
for i,(p,label) in enumerate([('n','原噪声'),('h','减半')]):
    h=c[i+1]
    assert h['receipt']['checkpoint']['sha']==series['gsx'][5]['sha'] and h['scale']==label
    a=h['q']['all']
    b=d['detail'][p]
    before=d['totals'][d['order'][i]]['success']
    after=d['totals'][d['order'][i+2]]['success']
    assert after-before==b['change'][0]
    for n,old,new,mat,dev in [('原版',before,after,b['matrix'],0),('修正版',a['old'],a['new'],a['matrix'],sum(h['q']['changed_device']))]:
        mat=np.array(mat)
        assert mat.shape==(4,4) and mat.sum()==102400
        assert mat[0].sum()==old and mat[:,0].sum()==new
        change=mat.sum(0)-mat.sum(1)
        row(n,label,f'{old/1024:.4f}%',f'{new/1024:.4f}%',*(f'{x:+d}' for x in change),dev)
print('\n修正版评测更换过部分初态，共 37,529 个不同初态，原版为 37,530 个。训练初态和仿真设置也一起变化，每种方法仅有一条训练轨迹，跨行的差额无法单独衡量求解器的作用。当前训练和评测使用原版。')
