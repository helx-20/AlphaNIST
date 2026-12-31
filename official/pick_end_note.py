"""Render only after the parent, cluster and task counts have been checked."""
from hashlib import sha256
from pathlib import Path
import sys,json
import numpy as np

CODES=('W','R','P','A')
TITLES=('按优势选片 W','随机选片 R','原库 P','动态重开 A')
AGES=tuple(range(85,93))
REASON=('成功','安全失败','纯超时')


def table(names,rows):
    print('| '+' | '.join(map(str,names))+' |')
    print('| '+' | '.join(['---']+['---:']*(len(names)-1))+' |')
    for row in rows:
        assert len(row)==len(names)
        print('| '+' | '.join(map(str,row))+' |')
    print()


def pp(r):
    if r['joint'] is None:return f"{r['pp']:+.4f}（区间不可估）"
    l,h=r['joint']
    return f"{r['pp']:+.4f} [{l:+.4f}, {h:+.4f}]"


def pct(v):
    return f'{100.*v/102400:.4f}%'


def assess(d):
    return dict(positive='更高',negative='更低',unresolved='尚未分出高低',undefined='不能估计')[d['direction']]


def verify(d):
    a,b=d['native'],d['scaled']
    assert (a['family'],b['family'],a['seed'],b['seed'])==(37,10,118920,118926)
    assert a['slots']==37530 and a['trials']==b['trials']==102400 and a['draws']==b['draws']==5000
    assert a['groups']==[[c,k] for c in CODES for k in AGES] and b['order']==list(CODES*2)
    y=np.asarray(a['counts']).reshape(3,5,4,8)
    z=np.asarray(b['counts']).reshape(3,5,2,4)
    assert np.array_equal(y[:,:,:,-1],z[:,:,0,:])
    assert (y.sum(0)==20480).all() and (z.sum(0)==20480).all()
    for box in (a,b):
        assert len(box['items'])==box['family']
        for v in box['items'].values():
            if v['joint'] is not None:
                np.testing.assert_allclose(v['joint'],v['pp']+np.array([-1,1])*v['se']*box['critical'],atol=1e-11)
    hits=y[0].sum(0)
    six=z[0].sum(0)
    for j,c in enumerate(CODES):
        np.testing.assert_allclose(b['items'][c+'_switch']['pp'],(six[1,j]-six[0,j])/1024,atol=1e-12)
        if j==0:continue
        raw=(hits[0]-hits[j])/1024
        low=(six[1,0]-six[1,j])/1024
        for k,x in zip([*AGES,'early','late','mean','change'],[*raw,raw[:4].mean(),raw[4:].mean(),raw.mean(),
                                                                      raw[4:].mean()-raw[:4].mean()]):
            np.testing.assert_allclose(a['items'][f'W_{c}_{k}']['pp'],x,atol=1e-12)
        np.testing.assert_allclose(b['items']['W_'+c+'_six']['pp'],low,atol=1e-12)
        np.testing.assert_allclose(b['items']['W_'+c+'_change']['pp'],low-raw[-1],atol=1e-12)
    np.testing.assert_allclose(a['items']['W_change']['pp'],(hits[0,4:].mean()-hits[0,:4].mean())/1024,atol=1e-12)
    return y,z


def show(d,tasks):
    y,z=verify(d)
    x=d['native']['items']
    u=d['scaled']['items']
    hits=y[0].sum(0)
    six=z[0].sum(0)
    print('# 四倍候选池续训八千轮后，优势抽样的效果能否保持')
    print()
    print('第 89–92 千轮用模型原噪声，按优势抽片段的 W 平均成功率为 '+pct(hits[0,4:].mean())+'。'
          '相对等概率抽片段的 R，每 102,400 次平均净增成功 '+f"{(hits[0,4:]-hits[1,4:]).mean():+.2f} 次，"
          '成功率差为 '+pp(x['W_R_late'])+' 个百分点。')
    print()
    print('W 自身后四点减前四点为 '+pp(x['W_change'])+' 个百分点。差值大于零表示后四点更高。'
          '按 95% 同时区间，后期相对随机抽样的差为“'+assess(x['W_R_late'])+'”，W 自身后期为“'+assess(x['W_change'])+'”。')
    print()
    print('## 五库实际成功率')
    print()
    print('从同一 84 千轮策略出发，W 和 R 每轮各采四倍数据，只选四分之一更新。W 按相对平均优势的偏离量和开局权重定入选概率，并按概率还原。'
          'P 和 A 用当轮采集的全部数据。四组更新次数相同，P、A 用的仿真步数只有 W、R 的四分之一。')
    print()
    lines=[[str(k),*(pct(j) for j in v)] for k,v in zip(AGES,hits.T)]
    for k,r in [('前四点',hits[:,:4]),('后四点',hits[:,4:]),('八点',hits)]:
        lines.append([k+'均值',*(pct(j) for j in r.mean(1))])
    table(['千轮',*TITLES],lines)
    print('## 增益有没有随训练累积')
    print()
    print('单位为百分点，括号内为 37 项同时区间。三列都是 W 减对应方法。最后一行用后四点差减前四点差，正数代表 W 的相对表现改善。')
    print()
    ends=[*zip(AGES,AGES),('前四点','early'),('后四点','late'),('八点','mean'),('差距变化','change')]
    table(['千轮','W 减 R','W 减 P','W 减 A'],[[k,*(pp(x[f'W_{c}_{col}']) for c in CODES[1:])] for k,col in ends])
    print('## 后四点的差异来自哪里')
    print()
    print('各任务每点 20,480 次。表内为后四点平均成功次数，末列为 W 减 R 的成功次数。分项只作描述。')
    print()
    task=y[0,:,:,4:].mean(-1)
    table(['任务',*CODES,'W 减 R'],[[k,*(f'{j:,.2f}' for j in v),f'{v[0]-v[1]:+.2f}'] for k,v in zip(tasks,task,strict=True)])
    n=y[:,:,:,4:].sum(1).mean(-1)
    table(['每点结局均数',*CODES],[[k,*(f'{j:,.2f}' for j in v)] for k,v in zip(REASON,n)])
    print('## 只在第 92 千轮把动作噪声缩到六成')
    print()
    print('同一模型的八个动作标准差乘 0.6。动作均值、任务和判分不变。以下变化为百分点，十项同时区间另算。')
    print()
    table(['组','原噪声失败数','六成失败数','六成成功率','六成减原噪声'],
          [[c,int(102400-six[0,i]),int(102400-six[1,i]),pct(six[1,i]),pp(u[c+'_switch'])] for i,c in enumerate(CODES)])
    table(['对照','六成噪声下成功率差','六成差减原噪声差'],
          [['W 减 '+c,pp(u['W_'+c+'_six']),pp(u['W_'+c+'_change'])] for c in CODES[1:]])
    print('## 证据范围')
    print()
    print('每点五库 102,400 次，99.9% 要求最多失败 102 次。按[事先写下的方案](PICK_END_CN.md)在库和任务内配对重抽 37,530 个初态槽 5,000 次。'
          '两个表的同时区间临界倍数分别为 '+f"{d['native']['critical']:.5f} 和 {d['scaled']['critical']:.5f}。"
          '第 91、92 千轮是此次延长的两点，前六点与早期比较重叠。区间只覆盖评测初态的波动。'
          '一条训练轨迹不能替代更换训练种子的检验，成功率的改变也不能单独证明梯度方差是原因。')


def main(path):
    d=json.loads((path/'pickEndFull92.json').read_bytes())
    assert len(d['files'])==11
    for k,v in d['files'].items():
        assert Path(k).name==k and sha256((path/k).read_bytes()).hexdigest()==v
    tasks=json.loads((path/'pickEndPoint92.json').read_bytes())['tasks']
    show(d,tasks)


if __name__=='__main__':
    main(Path(sys.argv[1]))
