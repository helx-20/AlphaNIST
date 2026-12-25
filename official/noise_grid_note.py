"""Render a signed, bank-aligned table of the six predeclared inference settings."""
from pathlib import Path
import json
import sys
import numpy as np
from fixed_five import verify,SEEDS
from noise_grid import key,NAMES,GRID,CARDS
from noise_grid_report import PROOF,select,design

LABEL={'r':'重采样','o':'官方'}
SCALE=['0','0.2','0.4','0.6','0.8','1']


def pct(n):
    return f'{n/1024:.3f}%'


def delta(t):
    a,b=t['joint']
    return f"{t['pp']:+.4f} [{a:+.4f}, {b:+.4f}]"


def flip_notes(folder,d):
    from state_risk import digest
    a=json.loads((folder/'noiseFlip78full.json').read_bytes())
    assert a['source']==digest(folder/'noiseGrid78full.json')
    assert a['levels']==list(GRID) and a['tasks']==d['tasks']
    print('## 改变噪声后，哪些开局改变了结果')
    print()
    print('按同一初态、种子和并行道逐局配对。以下各档均与零档比较，四类成败变化满足「超时转成功 + 安全失败转成功 − 成功转安全失败 − 成功转超时 = 净增」。')
    print()
    print('| 组别 | 倍率 | 超时转成功 | 安全失败转成功 | 成功转安全失败 | 成功转超时 | 净增 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for m,label in LABEL.items():
        for i in GRID[1:]:
            z=a['paired'][key(m,i)]['total']
            x=z['matrix']
            assert x[2][0]+x[1][0]-x[0][1]-x[0][2]==z['net']==-d['contrasts'][m+'0_'+str(i)]['clean']['net']
            print(f"| {label} | {SCALE[i]} | {x[2][0]:,} | {x[1][0]:,} | {x[0][1]:,} | {x[0][2]:,} | {z['net']:+,} |")
    print()
    print('### 只看零噪声时纯超时的开局')
    print()
    print('百步成功占比的分母固定为该模型零噪声时的全部超时局。步数中位数只对各档成功局计算，成功名单随倍率变化。')
    print()
    print('| 组别 | 倍率 | 零档超时局数 | 100 步内成功 | 占比 | 成功中位步数 | 其他开局成功中位步数 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for m,label in LABEL.items():
        for i in GRID[1:]:
            z=a['paired'][key(m,i)]['total']['prior_timeout']
            n=z['n']
            assert n==sum(d['totals'][key(m,0)]['timeout'])
            hit=z['by']['100']
            qs=['—' if z[k] is None else f"{z[k]:g}" for k in ('median','other_median')]
            print(f'| {label} | {SCALE[i]} | {n:,} | {hit:,} | {hit/n:.2%} | {qs[0]} | {qs[1]} |')
    print()
    print('与原始噪声相比，零噪声多出的纯超时按大齿轮、16 毫米插销、12 毫米插销、8 毫米插杆、RJ45 排列。')
    print()
    for m,label in LABEL.items():
        z=[d['totals'][key(m,i)]['timeout'] for i in [0,5]]
        changes=np.subtract(*z)
        v='、'.join(f'{x:+,}' for x in changes)
        print(f'- {label}组共 {sum(changes):+,} 局，各任务为 {v} 局。RJ45 和 12 毫米插销合占净增量的 {(changes[2]+changes[4])/sum(changes):.1%}。')
    print()
    print('这些分解来自同一批评测记录。动作噪声从第一步就改变，无法靠这组配对区分早期避免卡住和后期脱困。')
    print()
    print('[分任务、分库的三类结果转换表](noiseFlip78full.json) · [配对复算](noise_flip.py)')
    print()


def render(folder):
    d=json.loads((folder/'noiseGrid78full.json').read_bytes())
    verify(d)
    assert d['family']==36 and d['draws']==5000 and d['gpu']==CARDS
    assert d['inputs']['noiseGrid78.json']==PROOF
    records=d['totals']
    cv=d['selection']
    groups=cv['groups']
    for m in LABEL:
        x=np.array([[v['models'][key(m,i)]['success'] for v in d['records']] for i in GRID])
        assert all(groups[m][k]==v for k,v in select(x).items())
    for k,rule in design(GRID).items():
        row=d['contrasts'][k]
        assert row['coefficients']==rule
        assert row['clean']['net']==sum(records[n]['success']*x for n,x in rule.items())
    comp=lambda k:d['contrasts'][k]['clean']
    print('# 开熵训练到 84,000 轮后，推理要留多少动作噪声')
    print()
    for m,name in LABEL.items():
        s=groups[m]
        i=s['chosen']
        n=s['total']
        assert n==records[key(m,i)]['success']
        gains=n-records[key(m,5)]['success']
        print(f"**{name}组在六档中以 {SCALE[i]} 倍最高**，成功 {n:,} / 102,400 局（{pct(n)}），较原噪声净增 {gains:+,} 局。")
        print()
    print('两组各自最高成绩相差 {:+,} 局。沿用固定五库选最高，结果可能偏乐观。四库选档、余下一库计分的流程见下表。'.format(groups['r']['total']-groups['o']['total']))
    print()
    print('![两组 84 千轮模型的成功率、安全失败和纯超时随噪声倍率变化](noiseGrid78.png)')
    print()
    print('## 原始成功率与同档差距')
    print()
    print('每组在自身训练所得的八维动作标准差上乘相同倍率。相同倍率时，实际标准差仍可能不同。0 倍执行策略均值，1 倍为原始开熵曲线。所有档位执行同一 0.9 倍机械臂限幅。')
    print()
    print('| 倍率 | 重采样成功率 | 官方成功率 | 重采样净多成功 | 差值及同时 95% 区间（百分点） |')
    print('|---:|---:|---:|---:|---:|')
    for i in GRID:
        a,b=[records[key(m,i)]['success'] for m in LABEL]
        print(f'| {SCALE[i]} | {pct(a)} | {pct(b)} | {a-b:+,} | {delta(comp(f"r_o{i}"))} |')
    print()
    print('## 每组内部调噪声的效果')
    print()
    print('下表正值表示前一档多成功。区间覆盖了预先指定的 36 个比较，包括每组所有档间差。')
    print()
    print('| 比较 | 重采样净多成功 | 重采样差值（百分点） | 官方净多成功 | 官方差值（百分点） |')
    print('|---|---:|---:|---:|---:|')
    for i in GRID:
        for j in GRID[i+1:]:
            p,q=[comp(f'{m}{i}_{j}') for m in LABEL]
            print(f"| {SCALE[i]} 减 {SCALE[j]} | {p['net']:+,} | {delta(p)} | {q['net']:+,} | {delta(q)} |")
    print()
    for m,name in LABEL.items():
        z=comp(m+'0_1')
        a,b=z['joint']
        remark='0.2 倍领先' if b<0 else '0 倍领先' if a>0 else '还不能区分两档'
        print(f"{name}组 0.2 倍比零噪声净多 {-z['net']:+,} 局，同时区间 [{-b:+.4f}, {-a:+.4f}] 个百分点，{remark}。")
        print()
    print('## 每次用四库选档，留一库计分')
    print()
    print('| 留下的库 | 重采样倍率 | 成功 / 20,480 | 官方倍率 | 成功 / 20,480 | 相差局数 |')
    print('|---|---:|---:|---:|---:|---:|')
    for j,seed in enumerate(SEEDS):
        i,h=[groups[m]['selected'][j] for m in LABEL]
        x,y=[groups[m]['test'][j] for m in LABEL]
        print(f'| {seed} | {SCALE[i]} | {x:,} | {SCALE[h]} | {y:,} | {x-y:+,} |')
    print()
    for m,name in LABEL.items():
        r=groups[m]
        s='、'.join(f'{SCALE[j]} 倍 {c} 次' for j,c in enumerate(r['frequency']) if c)
        print(f"{name}组选中 {s}，合计 {r['combined']:,} / 102,400（{pct(r['combined'])}）。")
        print()
    print(f"按这个流程，重采样相对官方净增 {cv['net']:+,} 局。每折只按其他四库的成功总数选档，同分取较小倍率。若各折选择不同，合并成绩只描述选档流程。")
    print()
    print('## 分任务成功数与失败构成')
    print()
    print('每个任务、每档 20,480 局。最后两列为五项合计。')
    print()
    print('| 组别 | 倍率 | 大齿轮 | 16 毫米插销 | 12 毫米插销 | 8 毫米插杆 | RJ45 | 安全失败 | 纯超时 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for m,name in LABEL.items():
        for i in GRID:
            r=records[key(m,i)]
            cells=r['by_task']+[sum(r['safety']),sum(r['timeout'])]
            assert sum(cells)==102400
            print('| '+name+' | '+SCALE[i]+' | '+' | '.join(f'{x:,}' for x in cells)+' |')
    print()
    flip_notes(folder,d)
    print('## 评测范围')
    print()
    print('[六档方案](NOISE_GRID_CN.md)固定在比较前。0.6 原先按收尾前后平均噪声大小预选，和替换成另一份策略的逐维标准差有区别。没有额外训练。')
    print()
    print('每表每个任务按初态槽配对重抽 5,000 次，共 37,530 个不同槽。每次 12 格共享抽取，以 36 项中标准化偏差绝对值的最大值给出同时区间。五库已反复用于开发。每组仅有一条训练路径，区间未计入训练、仿真复跑与历史选择的波动。重采样逐表用卡 0、0、1、0、1，官方为 0、1、0、1、0，同组各档一致，跨组四表用卡不同。')
    print()
    print('[逐表结果](noiseGrid78full.json) · [复算](noise_grid_report.py) · [各维标准差](noiseGrid78.json) · [测试](test_noise_grid.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
