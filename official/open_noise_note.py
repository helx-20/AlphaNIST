"""Show the first registered ordered substitution at one entropy-on policy."""
from pathlib import Path
import json
import sys

from fixed_five import verify
from open_noise import OLD,MIX,NEW,ORDER,PARTS,FIELDS,PROOF
from noise_effect import specification
from state_risk import digest

TASKS=('大齿轮','16 毫米插销','12 毫米插销','8 毫米插杆','RJ45')


def read(folder):
    p=folder/'noiseModels63.json'
    assert digest(p)==PROOF
    plan=json.loads(p.read_bytes())
    d=json.loads((folder/'openNoise58.json').read_bytes())
    rows=verify(d)
    assert d['source']==PROOF and d['selected']==plan['selected']=='flowplain'
    assert tuple(d['order'])==ORDER and d['catalog']==plan['source'] and d['bootstrap']==5000
    for k in (OLD,NEW):
        source=folder/('catalog'+k[-2:]+'.json')
        prev=json.loads(source.read_bytes())
        name='flowplain'+k[-2:]
        assert digest(source)==d['catalog'][k[-2:]] and verify(prev)==rows
        assert prev['totals'][name]==d['totals'][k]
        for r,q in zip(d['records'],prev['records'],strict=True):
            for col in ('models','logs'):
                assert r[col][k]==q[col][name]
    assert d['totals'][MIX]['sha']==plan['models'][MIX]['sha']
    for i,row in enumerate(d['records']):
        assert {row['logs'][k]['gpu'] for k in ORDER}=={plan['models'][MIX]['gpu'][i]}
    for k,q in d['counts'].items():
        assert q['clean']==d['totals'][k]['success']==102400-q['safety']-q['timeout']
        assert q['by100']==sum(sum(e['models'][k]['completed_by']['100']) for e in d['records'])
        for f in ('safety','timeout'):
            assert q[f]==sum(d['totals'][k][f])
    spec=specification()['selected']
    for f in FIELDS:
        for k in PARTS:
            x=d['parts'][k][f]
            assert x['coefficients']=={m+'_'+f:c for m,c in spec[k].items()}
            n=sum(c*d['counts'][m][f] for m,c in spec[k].items())
            assert n==x['net']==x['won']-x['lost']==sum(x['by_task'])==sum(x['by_bank'])
            assert abs(n/1024-x['macro']['pp'])<1.e-10
            if f=='clean':
                assert x['by_task']==[sum(c*d['totals'][m]['by_task'][i] for m,c in spec[k].items()) for i in range(5)]
    return d,plan['probe']['cells']


def render(root):
    d,probe=read(root)
    c=d['counts']
    diff=d['parts']
    x=diff['scale_first']['clean']
    y=diff['actor_second']['clean']
    full=diff['native']['clean']['net']
    assert x['net']+y['net']==full==658
    print('# 只改执行时的动作噪声，能复现多少提升？\n')
    print('同一条不分裂的风险重采样训练从 58,000 到 59,000 轮多成功 658 局。'
          f'冻结 58,000 轮的均值网络和观测归一化，只把八维动作标准差换成 59,000 轮的数值，'
          f'成功局数变化 **{x["net"]:+,}**。固定这份较小的标准差，再换均值网络和归一化，变化 **{y["net"]:+,}**。\n')
    print('## 固定五库实测\n')
    print('| 均值与归一化 | 动作标准差 | 前七维平均标准差 | 成功率 | 成功 | 安全失败 | 纯超时 | 百步内成功 |')
    print('|---:|---:|---:|---:|---:|---:|---:|---:|')
    for m,a,b in zip(ORDER,(58,58,59),(58,59,59),strict=True):
        q=c[m]
        std=sum(probe[m]['std'][:7])/7
        print(f"| {a},000 | {b},000 | {std:.4f} | {q['clean']/102400:.3%} | {q['clean']:,} | "
              f"{q['safety']:,} | {q['timeout']:,} | {q['by100']:,} |")
    print('\n每行 102,400 局，五任务等权。每个初态和随机序号按相同位置配对，先采样再按原有 0.9 系数限制前七维动作，时限 15 秒。'
          '换标准差会改变后续轨迹，不能把两组里某一局的成败翻转直接归因于噪声。\n')
    print('| 替换步骤 | 败转胜 | 胜转败 | 净增成功 | 差值与 95% 区间（百分点） | 安全失败增减 | 纯超时增减 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for k,title in [('scale_first','只换噪声'),('actor_second','再换均值和归一化'),('native','原始两端总差')]:
        r=diff[k]
        z=r['clean']
        lo,hi=z['macro']['interval']
        print(f"| {title} | {z['won']:,} | {z['lost']:,} | {z['net']:+,} | {z['macro']['pp']:+.3f} [{lo:+.3f}, {hi:+.3f}] | "
              f"{r['safety']['net']:+,} | {r['timeout']['net']:+,} |")
    print('\n## 分任务净增成功局数\n')
    print('| 任务 | 只换噪声 | 再换均值和归一化 | 总变化 |')
    print('|---|---:|---:|---:|')
    for i,t in enumerate(TASKS):
        a=x['by_task'][i]
        b=y['by_task'][i]
        assert a+b==diff['native']['clean']['by_task'][i]
        print(f'| {t} | {a:+,} | {b:+,} | {a+b:+,} |')
    print('\n只报告[事先登记](NOISE_PLAN_CN.md)的第一种替换顺序。两项的大小可能随替换顺序改变。'
          '这里比较的是原训练相邻的两个检查点，[重启后同时训至 59,000 轮](COOLDOWN_EVAL_CN.md)的 679 局差值属于另一项对照。'
          '这次冻结策略测试不能判断继续训练时的探索、学习率或动作速度如何变化。\n')
    print('五库反复使用。区间按表和任务分层，37,530 个初态槽配对重抽 5,000 次。区间只反映评测初态差异，不含不同训练和物理仿真复跑的波动。\n')
    print('[实测汇总](openNoise58.json) · [冻结参数核对](noiseModels63.json) · [汇总脚本](open_noise.py) · [测试](test_open_noise.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
