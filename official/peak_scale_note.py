"""Preselected descriptive comparison. Do not infer a winner across checkpoints."""
import json,sys
from pathlib import Path
import numpy as np
from hashlib import sha256

KEYS=('u97backmild88','w92stayback91','p103stayback91')
TASKS=('大齿轮','16 毫米销','12 毫米销','8 毫米杆','RJ45')
TITLES=('88 千轮六成噪声','91 千轮原噪声','91 千轮六成噪声')


def check(d):
    assert d['trials']==102400 and d['slots']==37530 and d['order']==['g78r3',KEYS[0],KEYS[2],KEYS[1]]
    assert d['native_model']==KEYS[1] and [d['factors'][n] for n in KEYS]==[.6,1.,.6]
    assert d['tasks']==['gear_mesh_large','peg_insert_16mm','peg_insert_12mm','rod_insert_8mm','rj45']
    rows=[]
    for name in KEYS:
        t=d['totals'][name]
        y=np.asarray([t['by_task'],t['safety'],t['timeout']]).T
        assert y.shape==(5,3) and (y>=0).all() and (y.sum(1)==20480).all()
        assert y[:,0].sum()==t['success']
        rows.append(y)
    assert rows[0][:,0].sum()==101950 and rows[1][:,0].sum()==101562
    assert set(d['transitions'])==set(KEYS[:2])
    for i,k in enumerate(KEYS[:2]):
        v=np.array(d['transitions'][k])
        assert v.shape==(5,3,3) and v.dtype.kind in 'iu' and (v>=0).all()
        np.testing.assert_array_equal(v.sum(2),rows[i])
        np.testing.assert_array_equal(v.sum(1),rows[2])
    return np.array(rows).sum(1)


def render(d):
    values=check(d)
    n=values[2,0]
    print('# 原噪声表现最好的 91 千轮重开模型，缩小噪声后表现如何？\n')
    print(f'第 91 千轮推理动作标准差乘 0.6 后，五库成功率为 **{n/1024:.4f}%**，失败 {102400-n:,} 次。'
          f'相比同模型原噪声，成功次数变化为 {n-values[1,0]:+,}。相比第 88 千轮六成噪声，成功次数变化为 {n-values[0,0]:+,}。')
    print('\n| 同一训练路线 | 成功率 | 成功 | 安全失败 | 纯超时 | 失败合计 |')
    print('|---|---:|---:|---:|---:|---:|')
    for name,(s,b,c) in zip(TITLES,values,strict=True):
        print(f'| {name} | {s/1024:.4f}% | {s:,} | {b:,} | {c:,} | {b+c:,} |')
    for i in (1,0):
        a=np.array(d['transitions'][KEYS[i]])
        print('\n## '+TITLES[i]+' → 91 千轮六成噪声\n')
        print('| 任务 | 安全失败转成功 | 超时转成功 | 成功转安全失败 | 成功转超时 | 两次都失败 | 净增成功 |')
        print('|---|---:|---:|---:|---:|---:|---:|')
        for task,q in zip([*TASKS,'合计'],[*a,a.sum(0)],strict=True):
            x,y=q[1:,0]
            z,w=q[0,1:]
            print(f'| {task} | {x} | {y} | {z} | {w} | {q[1:,1:].sum()} | {x+y-z-w:+} |')
    print('\n五库每次共 102,400 局、37,530 个唯一初态槽。同库同槽同道配对。配对后动作和后续状态仍可能不同。'
          '两个模型都用有成有败的训练初态加一倍、提前八步重开，五库测评都从头走。'
          '只改推理副本的八维动作标准差，已用 9,600 个固定输入核对均值。')
    print('\n第 91 千轮在看过截至 92 千轮的原噪声成绩后选取。本表只描述这些试次，不用于选择训练时长或判断训练方法优劣。'
          '[补测说明](HUNDRED_PEAK_CN.md) · [逐任务计数和配对](peakScaleCheck103.json) · [模型核验](peakScale103stayback.json)')


if __name__=='__main__':
    root=Path(sys.argv[1])
    d=json.loads((root/'peakScaleCheck103.json').read_bytes())
    for f,h in d['files'].items():
        assert f==Path(f).name and sha256((root/f).read_bytes()).hexdigest()==h
    render(d)
