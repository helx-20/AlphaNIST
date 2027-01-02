"""Finite-pool second moment vs. variance. Three direct L2 continuations, same frozen 113k starting file."""
import json,math,re,sys
from pathlib import Path
from bridge_note import ARMS,row,table,rate

WIDTH=4096*32
BATCH=WIDTH//4
S=2
TARG=(WIDTH-BATCH)/(WIDTH-1)
START='f8e2dbdf717b83c3d914daa2a2b1cc534670df9e1776dd260d346f1140b97fd5'
RISK='892f85b319d0e02f5b24e84b323f5da43a9123ca18567fdf0be1302635b88e49'


def validate(d,v,u):
    assert d['run']==f'CleanRows{v}GrowplainS96U{u}' and d['parent']==START
    assert d['method']=='rows' and d['score']==('-' if v=='fnhb' else RISK)
    assert d['steps']==WIDTH*S*u and d['updates']==u
    assert d['checkpoint']['iteration']==113000+u and d['checkpoint']['adam']==2260020+20*u
    assert re.fullmatch('[a-f0-9]{64}',d['checkpoint']['sha'])
    assert set(d['streams'])==set(d['seeds'])=={'96','97'}
    for key,r in d['seeds'].items():
        b=d['streams'][key]['noise']
        assert b['multiplier']==.4 and b['samples']==WIDTH
        assert abs(b['base4']*.4-b['effective4'])<1e-7
        assert r['counts']==list(map(sum,zip(*r['by_task'],strict=True)))
        assert r['counts'][0]==u*WIDTH
        assert r['failure_seen']<=r['counts'][2] and r['failure_seen']<=r['failure_draws']
        assert r['failure_in_halves']<=r['counts'][2]
        assert 0<r['unique_rows']<=u*WIDTH
        if v=='ffhb':
            f=r['fork']
            assert f['copies']==256*(u-1)==f['one_reset_only']+f['both_reset']+f['neither_reset']
        else:
            assert not r['fork'] and r['failure_in_halves']==0
    z=d['conditional']
    assert len(z['windows'])==(u+999)//1000
    for w in [z['all'],*z['windows']]:
        assert 0<w['ideal_ratio']<=w['weighted_ratio']+1e-10<=1+1.e-8
        assert math.isclose(w['weighted_ratio'],w['weighted_moment']/w['uniform_moment'],rel_tol=1e-9)
        assert w['proposal_min_relative']>=.0999 and w['inverse_max_error']<1.e-6
    if u%1000==0:
        for k in ['uniform_moment','weighted_moment','distinct_share','realized_mass','target_mass']:
            assert math.isclose(z['all'][k],sum(w[k] for w in z['windows'])/len(z['windows']),rel_tol=1.e-9)
    assert math.isclose(sum(r['unique_rows'] for r in d['seeds'].values())/d['steps'],z['all']['distinct_share'])


def pct(x):return f'{100*x:.3f}%'


def generate(d):
    u=7000
    for v,x in d.items():validate(x,v,u)
    assert set(d)==set(ARMS) and len({x['bank'] for x in d.values()})==1
    assert len({x['checkpoint']['sha'] for x in d.values()})==len(d)
    z={v:x['conditional']['all'] for v,x in d.items()}
    print('# 四成噪声续训到 120,000 轮，逐批重采样把波动降了多少？\n')
    low=min(1-r['weighted_ratio'] for r in z.values())
    high=max(1-r['weighted_ratio'] for r in z.values())
    print(f'在三个训练组各自实际走过的数据池和更新参数上，逐批二范数抽样的策略梯度单行二阶矩比同池均匀有放回抽样低 **{pct(low)} 到 {pct(high)}**。这只衡量给定数据池时抽哪些行引起的波动。训练是否提高成功率，要看五库配对结果。')
    print('\n三组都从 113,000 轮同一策略和优化器出发，使用原版仿真器和四成训练噪声。每组续训 7,000 轮，累计 1,835,008,000 个训练环境步，140,000 次双卡参数更新。每次更新前按当前各行带权策略梯度的二范数重新计算抽中概率，其中计入 PPO 截断和策略熵，保留一成均匀抽样。价值网络也使用同一份补权，表中方差只统计策略部分。')
    print('\n## 同一个池内，单行二阶矩和小批方差\n')
    table('训练设置','实际二阶矩比','理想二阶矩比','有放回方差降幅下界','无放回方差降幅下界')
    for v,t in ARMS.items():
        r=z[v]
        j=r['weighted_ratio']
        row(t,pct(j),pct(r['ideal_ratio']),pct(1-j),pct(1-j/TARG))
    print('\n前两列均以同池均匀抽行的单行二阶矩为分母。理想值允许按各行梯度范数精确分配全部抽样概率，实际保留了一成均匀份额。后两列的分子都是实际有放回方案，分别对比均匀有放回小批和单独均匀无放回小批。')
    print('\n令 M 是均匀抽行时的二阶矩，Q 是二范数抽行补权后的二阶矩，D 是共同均值的平方范数，三者都在相同的卡、池与更新位置上计算后等权平均。设每卡小批大小为 b，按向量协方差的迹衡量方差。')
    print('\n- 给定池、已有轨迹和当前参数，独立抽行的小批方差为 (Q−D)/b。均匀独立抽行时为 (M−D)/b。只要 Q≤M 且 M>D，方差比 (Q−D)/(M−D) ≤ Q/M。')
    print(f'- 每卡从 131,072 行中单独无放回抽 32,768 行，均匀参照的方差多乘 {TARG:.6f}。因此相对这项参照的降幅下界为 1−(Q/M)/{TARG:.6f}。双卡按相同比例平均、抽签独立时，合并方差也满足同一界。')
    print('- 这是同一池内的比较。它不包括重新采集整池的波动，也不适用于同一次打乱里已见过前几个小批后的剩余行。计算用理论逆概率权重，实训中的浮点误差另列。不能由此推出 Adam 更新或最终成功率的同幅改善。')
    print('\n## 每 1,000 轮的二阶矩比\n')
    table('训练轮次',*ARMS.values())
    for i in range(7):
        row(f'{113+i},001–{114+i},000',*(pct(x['conditional']['windows'][i]['weighted_ratio']) for x in d.values()))
    print('\n## 实际进入损失的权重\n')
    table('训练设置','目标平均权重','实抽平均权重','最大相对补权误差','抽到的不同数据行占比')
    for v,t in ARMS.items():
        r=z[v]
        row(t,f"{r['target_mass']:.7f}",f"{r['realized_mass']:.7f}",f"{r['inverse_max_error']:.3g}",pct(r['distinct_share']))
    print('\n目标平均权重由池内各行的初态比率和分裂份额决定。目标值可以小于或大于 1。每个小批独立抽样，实抽平均权重有波动，损失不再除以随机的权重和。最后一列统计每个 32 步池内，20 次更新合起来抽到过的不同数据行。')
    print('\n## 失败末行的抽样与补权\n')
    table('训练设置','失败末行','至少抽过一次','累计抽中次数','期望累计权重','实付累计权重')
    for v,t in ARMS.items():
        r=d[v]['seeds'].values()
        def total(k):return sum(q[k] for q in r)
        row(t,f"{sum(q['counts'][2] for q in r):,}",f"{total('failure_seen'):,}",f"{total('failure_draws'):,}",f"{total('expected_failure_paid'):,.1f}",f"{total('weighted_failure_seen'):,.1f}")
    f=list(d['ffhb']['seeds'].values())
    copies=sum(r['fork']['copies'] for r in f)
    split=sum(r['fork']['one_reset_only'] for r in f)
    print(f'\n每个失败末行是训练池中的一个动作。只统计末行不能代表整局的梯度。第三组共复制 {copies:,} 对续段，其中 {split:,} 对只有一路在段内重置。权重先按当前初态的目标概率除以抽样概率，两条续段各乘一半。首段每卡按 4,096 道计，从第二段起按 3,840 条原道计。每次抽行再按该行实际抽中概率补权。')
    print('\n## 对应模型\n')
    table('训练设置','终点轮次','Adam 步数','检查点 SHA-256 前 16 位')
    for v,t in ARMS.items():
        p=d[v]['checkpoint']
        row(t,f"{p['iteration']:,}",f"{p['adam']:,}",p['sha'][:16])


if __name__=='__main__':
    root=Path(sys.argv[1])
    generate({v:json.loads((root/f'normTrain143{v}.json').read_bytes()) for v in ARMS})
