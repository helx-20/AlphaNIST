"""Render the paired 113k evaluation without selecting a second checkpoint."""
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
d = json.loads((ROOT/'quietCheck136.json').read_text())
assert d['family'] == 2 and d['seed'] == 136001 and d['draws'] == 5000
t = d['totals']
base,half,six = d['order']
assert t[base]['success']==101833 and [d['scale'][x] for x in [base,half,six]]==[1,.5,.6]
names = {base:'原噪声', half:'五成噪声', six:'六成噪声'}
tasks = ('大齿轮','16 毫米销','12 毫米销','8 毫米圆杆','RJ45')
print('# 原噪声最高的 11.3 万轮模型，减噪还能提高多少')
print()
print('固定同一份模型，在原仿真器复用五库、动作随机种子、显卡顺序和判分。原噪声有 567 次失败。')
print()
for k in [half,six]:
    n = t[k]['success']
    w = d['detail'][k]
    a,b = w['gain'],w['loss']
    n0 = n-101833
    assert a-b==n0==sum(w['bank_delta'])==sum(w['task_delta'])
    x = d['items'][k]
    assert abs(x['pp']-n0/1024)<1e-10
    effect = '减少' if n0>=0 else '增加'
    print(f"- {names[k]}成功率 **{n/1024:.4f}%**，失败{effect} {abs(n0)} 次，较原来的失败数{effect} {abs(n0)/567:.1%}。")
print()
print('## 逐局对照')
print()
print('| 动作标准差 | 成功局数 | 安全失败 | 纯超时 | 失败转成功 | 成功转失败 | 净增成功 | 成功率变化及同时 95% 区间，百分点 |')
print('|---|---:|---:|---:|---:|---:|---:|---:|')
for k in [base,six,half]:
    p = t[k]
    n = p['success']
    s,u = sum(p['safety']),sum(p['timeout'])
    assert n+s+u==102400
    out = '— | — | — | 基准 99.4463%'
    if k!=base:
        v = d['detail'][k]
        x = d['items'][k]
        band = x['joint']
        label = f"[{band[0]:+.4f}, {band[1]:+.4f}]" if band else "不可估"
        out = f"{v['gain']:,} | {v['loss']:,} | {n-101833:+,} | {x['pp']:+.4f} {label}"
    print(f'| {names[k]} | {n:,} | {s:,} | {u:,} | {out} |')
print()
print('## 哪些任务的成功数有变化')
print()
print('| 任务 | 原噪声失败 | 六成噪声失败 | 五成噪声失败 | 六成净增成功 | 五成净增成功 |')
print('|---|---:|---:|---:|---:|---:|')
for i,label in enumerate(tasks):
    f = [20480-t[k]['by_task'][i] for k in [base,six,half]]
    assert [f[0]-s for s in f[1:]]==[d['detail'][k]['task_delta'][i] for k in (six,half)]
    print(f'| {label} | {f[0]} | {f[1]} | {f[2]} | {f[0]-f[1]:+} | {f[0]-f[2]:+} |')
print()
import numpy as np
from hashlib import sha256
ab=json.loads((ROOT/'quietJoint136.json').read_bytes())
assert sha256((ROOT/'quietCheck136.json').read_bytes()).hexdigest()==ab['panel']
assert ab['order']==d['order']
x=np.asarray(ab['joint'])
assert x.shape==(4,4,4) and x.sum()==102400 and np.array_equal(np.sum(ab['by_bank'],0),x)
print('## 哪些失败随着减噪消失')
print()
print('| 动作标准差 | 超力 | 其他安全失败 | 纯超时 | 跟原噪声同时失败 |')
print('|---|---:|---:|---:|---:|')
for j,k in enumerate([base,half,six]):
    v=x.sum(axis=tuple(i for i in range(3) if i!=j))
    assert v[0]==t[k]['success'] and v[1]+v[2]==sum(t[k]['safety']) and v[3]==sum(t[k]['timeout'])
    both = x[1:].sum() if j==0 else x[1:,1:,:].sum() if j==1 else x[1:,:,1:].sum()
    print(f'| {names[k]} | {v[1]} | {v[2]} | {v[3]} | {both} |')
print()
still=int(x[1:,1:,1:].sum())
both_pass=int(x[1:,0,0].sum())
either=int(x[1:].sum())-still-both_pass
print(f'原来的 567 次失败中，{both_pass} 次在五成和六成噪声下都转成成功，{either} 次只在其中一档转成成功，{still} 次三档都失败。每次都对齐同库、同初态、同道和随机种子。三档都失败只描述这次试验，不能断定该初态必败。')
print()
print('## 怎么读这组数')
print()
print('这份策略从 11.2 万轮的动态重开模型继续训练 1,000 轮。训练时每轮采四倍的 32 步片段，优先抽取优势偏离全池平均值较多的片段，选出四分之一，用入选概率校正贡献。原始候选池含读档重练的数据。')
print()
print('此次只改变推理时动作的随机标准差。9,600 份固定输入上动作均值逐项相同，标准差逐维核对。三组各测 102,400 局，在每库、每任务内按 37,530 个初态槽成组重抽 5,000 次，种子 136001。两档相对原噪声共用抽样和临界倍数。区间只描述初态抽样波动，未校正之前挑选最佳轮次的影响。')
print()
print('本表的两档变化来自同一份模型，不能与其他轮次、修正仿真器或不同训练方案的单点最高值相减来判断减噪效果。')
