"""Fixed comparisons on 64 independent two-GPU batches, with the full cost per extra suffix."""
import json
from hashlib import sha256
from pathlib import Path
import sys

from cycle_note import pct,span,table,title


ARMS=['random','head','weighted','duration']


def relative(point,k,label):
    r=point[k]
    l,h=r['joint']
    if h<0:
        decision='同时区间全部低于零，估计更省。'
    elif l>0:
        decision='同时区间全部高于零，估计更费。'
    else:
        decision='同时区间包含零，无法确认有净差。'
    return f"与{label}相比，变化为 **{pct(r['net'])}**，同时 95% 区间为 {span([l,h])}。{decision}"


def render(root):
    d=json.loads((root/'head76formal.json').read_bytes())
    b=(root/'forkfit76.json').read_bytes()
    fit=json.loads(b)
    assert d['version']=='fz10' and not d['pilot']
    assert sha256(b).hexdigest()==d['receipt']
    assert d['head']==fit['fit']=='5406e5f6c51e495ad84f4f2f44bd293fb864b4ebdfaddc02a57ede61c95bf605'
    assert d['fit']==fit['pin']
    assert set((r['index'],r['rank']) for r in d['raw'])=={(i,j) for i in range(4000,4064) for j in range(2)}
    assert not {r['random'] for r in d['raw']}&{r['rng'] for r in fit['rows']}
    n=sum(row['n'] for row in fit['rows'])
    assert n==fit['refit']['total']['n']==fit['train']+fit['valid']['total']['n']
    print('# 分裂时单独学习梯度收益和剩余时长，能否选得更准\n')
    print('在同一份 72,000 轮开熵策略上，把每个初态当成一次独立开局。每局至多有一个时点可以分裂。以下是固定仿真预算下原始策略梯度方差的相对变化，负值有利。')
    p=d['statistics']['comparisons']['all']
    print('\n'+relative(p,'head','完全不分裂'))
    print('\n'+relative(p,'head_minus_duration','用加权失败方差除以时长'))
    print('\n比较中用同一批开局，直接配对相减。差值按不分裂的方差为共同分母，训练成功率另行检验。')
    print('\n## 训练和检验怎样分开\n')
    print(f"用此前 64 个双卡批次中不同规则选出的 {n:,} 个来源拟合。用 {fit['train']:,} 个来源先拟合，在 {fit['valid']['total']['n']:,} 个来源上做内部检查，随后合并重训并冻结。下面的检验用另外 64 个双卡批次。训练和检验均来自训练仿真，各批次独立抽样，允许同一初态再次出现。五个测试库都没有参与拟合和这次方差检验。\n")
    print('输入是分裂前可得的风险网络表示、风险分数、价值估计和已走步数。两个输出分别估计额外一条后缀节省的方差、以及需要走的步数。选源分数为预测收益乘以开局权重平方，再除以预测步数，分母下限为 8。原开局风险模型不需要改标签。\n')
    table(d,ARMS)
    print('\n## 学习模型对各份名单的预测\n')
    print('对每条规则选出的来源，都用同一个学习模型预测。单条后缀的实际结果为两路到首次结束的平均步数，收益用两路梯度差估计。预测和实测收益均已乘开局权重平方。两组名单可能重叠。\n')
    print('| 选源 | 预测步数 | 实测步数 | 实测中位数 | 实测第 90 百分位 | 预测收益 | 实测收益 | 实测总收益 / 总步数 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for k in ARMS:
        a=d['pred']['all'][k]
        z=d['desc']['all']['groups'][k]
        assert abs(a['time']*a['n']-z['d'])<1.e-8 and abs(a['g']*a['n']-z['g'])<1.e-6
        print(f"| {title(k)} | {a['forecast']:.1f} | {a['time']:.1f} | {a['median_time']:.1f} | {a['q90_time']:.1f} | {a['forecast_gain']:,.0f} | {a['g']:,.0f} | {z['efficiency']:.2f} |")
    print('\n[预先确定的规则](FORK_HEAD_CN.md) · [拟合记录](forkfit76.json) · [独立检验](head76formal.json) · [复算](fork_head_report.py) · [连续开熵训练](RENEW_DESIGN_CN.md)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
