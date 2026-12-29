"""Render the predeclared native family separately from the one scaled endpoint."""
import json
from pathlib import Path
import numpy as np
from far_stats import NAMES,FIRST,LAST,AGES,CODES,ENDS
from far_source import digest

ROOT=Path(__file__).resolve().parent
LABELS=('重开时加权，CR − MR','加权并重开，CR − P','从头走时加权，C − M','加权从头走，C − P',
        '加权后重开，CR − C','重开与加权的交互','重开时超力减少，MR − CR','从头走时超力减少，M − C')


def fmt(v):
    a,b=v['joint']
    assert a<=v['pp']<=b
    return f"{v['pp']:+.4f} [{a:+.4f}, {b:+.4f}]"


def tally(d):
    out={}
    for m in CODES:
        z=np.asarray(d[m])
        assert z.shape==(6,5) and (z>=0).all() and np.array_equal(z.sum(0),[20480]*5)
        out[m]=np.array([z[0],z[1:4].sum(0),z[4],z[5]])
    return out


def note(x,scaled=False):
    z=x['secondary'] if scaled else x
    assert z['trials']==102400 and z['slots']==37530 and z['draws']==5000 and z['scaled']==scaled
    assert z['seed']==105100+int(scaled) and z['family']==(8 if scaled else 16) and tuple(z['names'])==NAMES
    assert z['ages']==([100] if scaled else list(AGES))
    items=z['items']
    if scaled:
        data={100:tally(x['counts'])}
    else:
        assert tuple(x['causes'])==tuple(ENDS)
        data={a:tally(x['counts'][str(a)]) for a in AGES}
    lines=[]
    put=lines.append
    def avg(arm,ages):
        return np.stack([data[a][arm] for a in ages]).mean(0)
    def scores(arm,ages):
        return avg(arm,ages).sum(1)
    window=[100] if scaled else LAST
    start=scores('MR',window)
    end=scores('CR',window)
    diff=end-start
    assert diff.sum()==0
    tag='' if scaled else '_late'
    for j,k in enumerate(('CR_MR','MR_CR_force')):
        assert abs(items[k+tag]['pp']-diff[j]*(-1)**j/1024)<1e-10
    where='第十万轮' if scaled else '第 97–100 千轮平均'
    put('# 超力三倍评分续训至十万轮'+('，六成推理噪声' if scaled else '，原推理噪声'))
    put('')
    put(f"**{where}**，两组都可从失败前八步重开时，按历史超力三倍评分分配练习机会，"
        f"成功率从 {start[0]/1024:.4f}% 到 {end[0]/1024:.4f}%。每 102,400 局成功 {diff[0]:+.2f}，"
        f"超力 {diff[1]:+.2f}，其他安全失败 {diff[2]:+.2f}，纯超时 {diff[3]:+.2f}。")
    put('')
    if not scaled:
        both=all(items[k+'_late']['joint'][0]>0 for k in ('CR_MR','MR_CR_force'))
        assert z['gate']['both_positive']==both
        put('末窗成功率增加、超力减少两项均通过预定检验。' if both else '末窗未能同时确认成功率增加和超力减少。')
        for k,label in [('CR_MR','成功率'),('MR_CR_force','超力减少')]:
            a,b=items[k+'_change']['joint']
            put(label+'的差距相对第 89–92 千轮'+('向有利方向扩大。' if a>0 else '向不利方向移动。' if b<0 else '变化方向尚不确定。'))
        put('')
    put('[比较方案](FAR_FORCE_CN.md)沿用五库 37,530 个初态。P 用原库。M 与 MR 按成败分配额外初态，C 与 CR 将超力计三倍。'
        '带 R 的组可按原时钟重开，评测全部从头走。只改数据，训练设置不变。以百分点为单位，正值表示成功增加或超力减少。'
        f"方括号为 {z['family']} 项同时 95% 区间，按初态配对重抽，只覆盖初态波动。")
    put('')
    if scaled:
        put('| 对照 | 十万轮 |')
        put('|---|---:|')
        for l,k in zip(LABELS,NAMES,strict=True):
            put(f'| {l} | {fmt(items[k])} |')
    else:
        put('| 对照 | 89–92 千轮，已知差值 | 97–100 千轮 | 末窗减前窗 |')
        put('|---|---:|---:|---:|')
        for i,(l,k) in enumerate(zip(LABELS,NAMES,strict=True)):
            base=np.mean([x['changes'][str(a)][i] for a in FIRST])/1024
            assert abs(items[k+'_late']['pp']-items[k+'_change']['pp']-base)<1e-10
            put(f"| {l} | {base:+.4f} | {fmt(items[k+'_late'])} | {fmt(items[k+'_change'])} |")
    put('')
    put('## 逐点成功率')
    put('')
    put('| 千轮 | P | M | MR | C | CR | CR 比 MR 多成功 | CR 比 MR 少超力 |')
    put('|---:|---:|---:|---:|---:|---:|---:|---:|')
    for a,v in data.items():
        rates=' | '.join(f'{v[m][0].sum()/1024:.4f}%' for m in CODES)
        g,h=(int(n) for n in z['changes'][str(a)][:1]+z['changes'][str(a)][6:7])
        assert v['CR'][0].sum()-v['MR'][0].sum()==g and v['MR'][1].sum()-v['CR'][1].sum()==h
        put(f'| {a} | {rates} | {g:+d} | {h:+d} |')
    put('')
    put('## '+where+'，CR 减 MR 的局数')
    put('')
    put('| 任务 | 成功 | 超力 | 其他安全失败 | 超时 |')
    put('|---|---:|---:|---:|---:|')
    for name,row in zip(('大齿轮','16 毫米销','12 毫米销','8 毫米圆杆','RJ45'),(avg('CR',window)-avg('MR',window)).T,strict=True):
        assert row.sum()==0
        put('| '+name+' | '+' | '.join(f'{n:+.2f}' for n in row)+' |')
    put('')
    put('同一份评测库反复使用，训练随机性未重复取样。两项干预的交互为 (CR − MR) − (C − M)。'
        '各任务只列描述。每点失败不超过 102 次才达到 99.9%，仍需独立初态确认。')
    return '\n'.join(lines)


if __name__=='__main__':
    import sys
    assert sys.argv[1] in ('native','scaled')
    flag=sys.argv[1]=='scaled'
    result=json.loads((ROOT/('farScaleCheck105.json' if flag else 'farFull105.json')).read_text())
    for k,h in (result['files'] if flag else result['inputs']).items():
        assert digest(ROOT/k)==h
    print(note(result,flag))
