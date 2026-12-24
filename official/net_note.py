"""Recheck all point estimates and simultaneous intervals before rendering."""
from pathlib import Path
import json,sys
import numpy as np
from hashlib import sha256
from net_report import CODE,CHECK,COST
from net_analysis import PRIMARY,AGES,NAMES,RULES,delta


ARMS=dict(random='随机',raw='原差值',calibrated='校准差值',cal_ratio='校准比值',ratio='原比值')
END=dict(both_success='两路成功',one_failure='一成一败',both_failed='两路失败')


def name(k):
    if k in ARMS:
        return ARMS[k]+' − 不分裂'
    if k=='interaction':
        return '校准对差值的影响减去对比值的影响'
    a,b=k.split('_vs_')
    return ARMS[a]+' − '+ARMS[b]


def check(root):
    d=json.loads((root/'net76formal.json').read_bytes())
    assert d['source']==CODE and d['calibration']==CHECK and d['lambda0']==COST
    assert sha256((root/'forkPrice76.json').read_bytes()).hexdigest()==CHECK
    assert sha256((root/'head76formal.json').read_bytes()).hexdigest()==d['history']
    assert d['version']=='fz14' and d['batches']==64 and not d['pilot']
    assert [(x['index'],x['rank']) for x in d['raw']]==[(i,j) for i in range(7000,7064) for j in range(2)]
    s=d['statistics']
    assert s['group']==list(RULES)==list(ARMS) and s['family']==60 and s['primary']==list(PRIMARY)
    assert (s['per_age'],s['seed'],s['replicates'])==(16,767061,10000)
    m=np.asarray(s['averages'])
    np.testing.assert_allclose(m[-1],m[:4].mean(0))
    cnt={'primary':0,'secondary':0}
    for j,a in enumerate(AGES):
        table=d['desc'][a]
        assert table['workers']==(128 if a=='all' else 32) and table['max_union']<=120
        assert table['available_quota']<=table['workers']*24
        den,change=delta(m[j])
        for i,k in enumerate(RULES):
            item=table['groups'][k]
            assert item['n']==table['intersections'][i][i]<=table['available_quota']
            assert 0<=item['empty']<=item['thin']<=item['n']
            assert sum(row['n'] for row in item['end'].values())==item['n']
            for t in ('n','g','d','predicted','time','cal_gain','cal_time'):
                np.testing.assert_allclose(sum(row[t] for row in item['task']),item[t],rtol=1.e-10,atol=1.e-8)
            for t,col in [('g',7),('d',2)]:
                np.testing.assert_allclose(item[t],m[j,col+i]*3840*table['workers'],rtol=1.e-10)
        if not s['defined']:
            continue
        stats=s['comparisons'][a]
        for i,k in enumerate(NAMES):
            z=stats[k]
            tag='primary' if a=='all' and k in PRIMARY else 'secondary'
            assert z['family']==tag
            cnt[tag]+=1
            np.testing.assert_allclose(change[i]/den,z['net'],atol=1.e-12)
            if not z['constant']:
                for u in (tag,'joint'):
                    r=z['se']*s['multiplier'][u]
                    np.testing.assert_allclose(z[u],z['net']+np.array([-r,r]))
                assert z['joint'][0]<=z[tag][0]<=z[tag][1]<=z['joint'][1]
    if s['defined']:
        assert cnt=={'primary':2,'secondary':58}
        values=[s['comparisons']['all'][k] for k in PRIMARY]
        for tag,label in [('primary','decision'),('joint','all_decision')]:
            test=None if any(v['constant'] for v in values) else all(v[tag][1]<0 for v in values)
            assert test==s[label]
    return d


def interval(z,k):
    if z['constant']:
        return '退化'
    lo,hi=z[k]
    return f'[{100*lo:+.3f}%, {100*hi:+.3f}%]'


def inference(s):
    if not s['defined']:
        print('至少一项未分裂参照方差非正，无法稳定估计相对变化。两项主要比较均保留为未确定。')
        return
    def result(x):
        return {None:'未确定',True:'同时优于两个基准',False:'没有同时证明优于两个基准'}[x]
    print(f"按[收批前指定](FORK_NET_CN.md)的两项主要比较，校准差值法{result(s['decision'])}。使用覆盖全部 60 项的区间时，{result(s['all_decision'])}。")
    print('\n| 主比较 | 净变化 | 主区间 | 60 项同时区间 |')
    print('|---|---:|---:|---:|')
    for k in PRIMARY:
        v=s['comparisons']['all'][k]
        print(f"| {name(k)} | {100*v['net']:+.3f}% | {interval(v,'primary')} | {interval(v,'joint')} |")
    print('\n每一项都是前者减后者，除以同一时点或同一合并口径下的不分裂基准。负数表示计入副本成本后前者的方差估计更低。两项主区间上端都低于零才判为通过。')
    a=s['multiplier']
    print(f"\n每个决策时点 16 个双卡批次，两卡先平均。分时点配对重抽 10,000 次，以标准误缩放的最大绝对偏差给出同时 95% 区间。主比较 2 项的倍数为 {a['primary']:.3f}，次要比较 58 项为 {a['secondary']:.3f}，全部 60 项为 {a['joint']:.3f}。前两组各自覆盖本组。")

def per(v,n):
    return f'{v/n:,.2f}' if n else '—'


def render(root):
    d=check(root)
    s=d['statistics']
    print('# 分裂名额有限时，扣除额外步数后再选源是否更好\n')
    inference(s)
    print('\n## 实际使用了多少名额和算力\n')
    q=d['desc']['all']
    print(f"冻结 72,000 轮的同一策略，两卡合计 {q['workers']*3840:,} 个开局，其中 {q['eligible']:,} 个首局持续到决策时刻。每种规则最多能选 {q['available_quota']:,} 个来源，五组去重后实测 {q['union']:,} 个。差值法只选正分，未用名额不补抽。全部规则的分母一致。")
    print('\n| 规则 | 实选 | 平均额外步数 | 每步节省量 | 额外步数占比 | 节省方差占比 | 计入成本后相对变化 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    m=s['averages'][-1]
    for i,k in enumerate(RULES):
        v=q['groups'][k]
        g=v['g']
        t=v['d']
        step=per(g,t)
        if s['defined']:
            cost=m[2+i]/m[0]
            gain=m[7+i]/m[1]
            net=(1+cost)*(1-gain)-1
            np.testing.assert_allclose(net,s['comparisons']['all'][k]['net'],atol=1.e-11)
            rest=f'{100*cost:.3f}% | {100*gain:.3f}% | {100*net:+.3f}%'
        else:
            rest='— | — | —'
        print(f"| {ARMS[k]} | {v['n']:,} | {per(t,v['n'])} | {step} | {rest} |")
    print(r"""
以 $C,V$ 表示不分裂参照的平均步数和梯度方差迹，$D,G$ 表示折算到每个开局的额外步数和梯度方差节省量。最后一列是 $(1+D/C)(1-G/V)-1$。选源时每步固定扣除 89.64052，事后评估用本次独立参照。合并时先分别平均四个量再代入公式。
""")
    print('## 新批次上预测是否偏高\n')
    print('每个来源节省量含权重平方，只乘一次。原预测和校准预测在同一名单上计算。每项均为实选来源的平均值。同格样本少指在独立校准表中该格少于 32 个来源。')
    print('\n| 名单 | 原节省预测 | 校准后 | 实测 | 原步数预测 | 校准后 | 实测 | 同格样本少 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for k,title in ARMS.items():
        v=q['groups'][k]
        row=[per(v[j],v['n']) for j in ('predicted','cal_gain','g','time','cal_time','d')]
        print(f"| {title} | "+' | '.join(row)+f" | {v['thin']:,} |")
    print('\n## 按两路最终成败分解\n')
    print('使用第一次终止，安全失败优先于成功，再判断纯超时。分组发生在结果产生后。两路都成功时策略梯度仍可能不同。')
    print('\n| 名单 | 终局 | 来源数 | 实际节省量合计 | 副本步数合计 | 每步节省量 |')
    print('|---|---|---:|---:|---:|---:|')
    for k,title in ARMS.items():
        for j,term in END.items():
            v=q['groups'][k]['end'][j]
            print(f"| {title} | {term} | {v['n']:,} | {v['g']:,.1f} | {v['d']:,.1f} | {per(v['g'],v['d'])} |")
    if s['defined']:
        print('\n## 其余 58 项比较\n')
        print('交互项为校准差值减原差值，再减去校准比值减原比值。各时点的主要指标也列为次要比较。')
        print('\n| 时点 | 比较 | 相对变化 | 次要区间 | 60 项同时区间 |')
        print('|---|---|---:|---:|---:|')
        for a in ('all',*AGES[:-1]):
            age='合并' if a=='all' else a+' 步'
            for k in NAMES:
                z=s['comparisons'][a][k]
                if z['family']=='primary':
                    continue
                print(f"| {age} | {name(k)} | {100*z['net']:+.3f}% | {interval(z,'secondary')} | {interval(z,'joint')} |")
    print('\n本次只测冻结策略的单次完整后缀，目标为未标准化的策略梯度。连续借道会影响后续开局，实际 PPO 训练还要标准化优势和更新策略。最终效果要看独立续训曲线。')
    print('\n[设计](FORK_NET_CN.md) · [校准与理论](FORK_PRICE_CN.md) · [逐批摘要](net76formal.json) · [复核](net_report.py) · [区间](net_analysis.py) · [边界测试](test_net_report.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
