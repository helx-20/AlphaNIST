"""Explain observed fixed-pool policy pressures separately from optimization dynamics."""
from pathlib import Path
import json,sys
import numpy as np
from bridge_note import table,row
from ratio_slope_stats import NAMES,SEED,B
from ratio_slope_pack import digest

LAB=('策略均值','标准差','正优势截断','负优势截断','两种截断合计','策略导数净变化')
BETA=('0','0.0024','0.006')


def fmt(a):
    return f'{10000*a:+.4f}'


def show(p):
    z=json.loads((p/'slopeResults144.json').read_text())
    assert z['source']==digest(p/'slopeFormal144.json')
    assert z['parent']==digest(p/'normRoundFormal143.json')
    assert tuple(z['names'])==NAMES and z['order']==['nz','nd','no']
    assert z['n']==48 and z['seed']==SEED and z['B']==B
    q=np.array(z['table'])
    x=np.array(z['raw'])
    m=np.array(z['trace'])
    print('# 同一批数据再更新，哪一步推动了第四维噪声？\n')
    print('从 113,000 轮模型出发，按 0.4 倍噪声采集数据。取 48 个独立池，每池重放两次。每个小批前重算策略梯度二范数，有放回抽样后按概率补权。下文只看抽之前的全池策略导数，不含熵项本身。\n')
    print('所有导数都对第四维 log σ 求导，表内放大 10,000 倍。负数推动增噪，正数推动减噪。看“变化”时，负数表示比首更更偏向增噪。\n')
    table('熵系数','第 1 次','第 2–20 次均值','均值项变化','标准差项变化','截断项变化','净变化')
    for b,t,a in zip(BETA,m,q):
        row(b,fmt(t[0,5]),fmt(t[1:,5].mean()),*(fmt(a[j,0]) for j in (0,1,4,5)))
    print('\n按现在的参数和同一份优势重算导数，依次比较均值改变、标准差改变和比率截断。均值和标准差先后替换各算一次再取平均，截断最后加入。两种截断合计只加一次。因共用八维概率比，均值项包括其余七维变化。')
    print('\n## 和每轮第 1 次更新相比\n')
    table('熵系数','来源','平均变化','同时 95% 下限','同时 95% 上限')
    for b,a in zip(BETA,q):
        for k,(t,se,lo,hi) in zip(LAB,a):
            row(b,k,fmt(t),fmt(lo),fmt(hi))
    print(f"\n先平均同池的两次抽样，再以池为单位同时重抽 10,000 次。18 项同时区间的临界倍数为 {z['critical']:.5f}，只反映同一起点反复抽取训练数据的差异。")
    print('\n## 哪几次更新改变最大？\n')
    table('熵系数','位置','策略导数','正优势截断','负优势截断','正侧被截行占比','负侧被截行占比')
    for b,t,v in zip(BETA,m,x):
        for i,j in ((0,1),(1,5),(5,10),(10,15),(15,20)):
            part=t[i:j].mean(0)
            row(b,'1' if not i else f'{i+1}–{j}',fmt(part[5]),fmt(part[2]),fmt(part[3]),*(f'{100*h:.4f}%' for h in v[i:j,7:9].mean(0)))
    print('\n## 替换顺序和数值精度\n')
    table('熵系数','先改均值时均值项','再改标准差','后改均值时均值项','先改标准差')
    for b,a in zip(BETA,z['endpoints']):row(b,*map(fmt,a))
    f,d=z['max_rounding']
    print(f'\n按训练时的单精度判断是否截断。各熵系数和更新位置里，改用双精度计算后跨过截断线的平均占比最高为 {100*f:.7f}%，单行导数绝对差的平均值最高为 {1.e4*d:.6f}（同表内单位）。')
    print('\n这里只改变读数。与训练数值不同的假设没有送给优化器。这项分解不能推出关掉截断、固定某一维或改动更新次数后，标准差和成功率会怎么变。')


if __name__=='__main__':show(Path(sys.argv[1]))
