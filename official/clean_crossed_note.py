"""Report a frozen 2 by 2 paired comparison using only the registered evaluation files."""
import json,sys
from pathlib import Path
from itertools import product

d=json.loads((Path(sys.argv[1])/'cleanCross135.json').read_bytes())
assert d['slots']==37528 and d['whole']['n']==102400 and d['kept']['n']==102391
assert d['replaced']['n']==9 and d['identical_batch']['n']==81920
a,b,c,e=d['whole']['counts']
assert [a[0],b[0],c[0]]==[101833,102138,101821]
gain=e[0]-c[0]
less=c[1]-e[1]
times=e[3]-c[3]
remainder=102400-e[0]
z=d['items']['interaction']
print('# 同一份 11.3 万轮模型，换仿真器后减噪还能赢多少局')
print()
print(f"固定模型，在修正版上把动作标准差减半，成功率从 **{c[0]/1024:.4f}%** 变为 **{e[0]/1024:.4f}%**，净增成功 {gain:+,} 局。超力失败变化 {-less:+,} 局，纯超时变化 {times:+,} 局。")
print()
if remainder>102:
    print(f'五成噪声还剩 {remainder} 次失败。要到 99.9%，102,400 次试验最多失败 102 次，还要净减 {remainder-102} 次。')
else:
    print(f'五成噪声剩 {remainder} 次失败，符合单种子 99.9% 判据。')
print()
print('## 原始计数')
print()
print('| 仿真器 | 动作噪声 | 成功率 | 总失败 | 超力 | 其他安全失败 | 纯超时 |')
print('|---|---|---:|---:|---:|---:|---:|')
for j,(v,n) in enumerate(product(['原版','修正版'],['原噪声','五成'])):
    x,y,h,m=d['whole']['counts'][j]
    assert x+y+h+m==102400
    print(f'| {v} | {n} | {x/1024:.4f}% | {102400-x} | {y} | {h} | {m} |')
print()
print('## 减噪后原有失败去了哪里')
print()
def pair(src,i,j):
    f=src['cells']
    assert sum(f)==src['n']
    def get(x,y):
        return sum(n for l,n in enumerate(f) if ((l>>(3-i))&1)==x and ((l>>(3-j))&1)==y)
    both,saved,lost=get(0,0),get(0,1),get(1,0)
    assert both+lost==src['n']-src['counts'][j][0]
    assert saved-lost==src['counts'][j][0]-src['counts'][i][0]
    return both,saved,lost
print('| 范围 | 两档都失败 | 失败转成功 | 成功转失败 | 净增成功 |')
print('|---|---:|---:|---:|---:|')
for name,src,i,j in [('原版全部',d['whole'],0,1),('修正版全部',d['whole'],2,3)]+[('修正版'+label,src,2,3) for label,src in zip(('大齿轮','16 毫米销','12 毫米销','8 毫米圆杆','RJ45'),d['task'].values(),strict=True)]:
    both,saved,lost=pair(src,i,j)
    print(f'| {name} | {both} | {saved} | {lost} | {saved-lost:+} |')
print()
shared,saved,lost=pair(d['whole'],2,3)
print(f'修正版在五成噪声下的 {remainder} 次失败里，{shared} 次用原噪声也失败，另有 {lost} 次原本会成功。两档都失败只代表这两次指定试验，并不能说明该初态无法完成。')
print()
print('## 换仿真器是否改变了减噪收益')
print()
text='区间包含零，尚不能确认减噪收益随版本改变。' if z['ci'][0]<=0<=z['ci'][1] else '该组合下减噪收益随版本改变。'
print(f"在相同初态上，修正版的减噪收益减去原版的减噪收益为 {z['pp']:+.4f} 个百分点。{text}")
print()
print('| 比较 | 全部净增 | 其中换初态 | 沿用初态净增 | 沿用初态变化及同时 95% 区间，百分点 |')
print('|---|---:|---:|---:|---:|')
for i,(key,name) in enumerate(zip(d['key'],['原版减噪','修正版减噪','原噪声换仿真器','五成噪声换仿真器','减噪收益的版本差'],strict=True)):
    r=d['items'][key]
    whole=d['whole']['delta'][i]
    sw=d['replaced']['delta'][i]
    assert whole==sw+r['n']
    print(f"| {name} | {whole:+d} | {sw:+d} | {r['n']:+d} | {r['pp']:+.4f} [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}] |")
print()
print('## 如何复核')
print()
print('四格各测 102,400 局。五库、试次、显卡顺序、动作随机种子、限幅和终止规则相同。原版的五成模型提前改写了标准差，修正版在测试时应用相同倍率。27 个策略张量在缩放后逐个一致，未对策略做额外训练。旧模型训练包含失败后读档，不把这次测试减噪作为无偏重采样训练的证据。')
print()
print('修正版按统一规则替换了 9 次初态。推断只用其余 102,391 次，按库和任务分层，同一初态的结果合在一起计算配对差的聚类标准误。共 37,528 个沿用初态。五项用正态近似和 Bonferroni 校正。区间只描述这组初态的抽样误差，未计入先挑高分模型或重复训练的不确定性。')
print()
print('检查数字可用 [四格计数与输入摘要](cleanCross135.json) 和 [逐局计算](clean_crossed.py)。每个四位编码从左到右依次为原版原噪声、原版五成、修正版原噪声、修正版五成，成功记 1。')
