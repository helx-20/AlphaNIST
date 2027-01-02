"""Read back the log-scale derivatives at fixed parameters and actual paired sampling weights."""
import numpy as np
from beta_motion import evidence,LOW,ZERO,LABEL,BETA,OPEN,BUILD,U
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
    assert d['method']=='rows' and d['score']==('-' if v.startswith('fn') else RISK)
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
        if v.startswith('ff'):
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


def validate_log(sec,b):
    assert sec['positions']>=1
    for c in ('first','all'):
        z={k:np.asarray(a,dtype='d') for k,a in sec[c].items()}
        assert len(z)==7 and all(v.shape==(8,) and np.isfinite(v).all() for v in z.values())
        assert ((z['active']>=0)&(z['active']<=1)).all()
        for prefix,out in [('', 'assigned'),('applied_', 'applied')]:
            assert np.min(z[prefix+'entropy'])>=0
            np.testing.assert_allclose(z[prefix+'policy']-b*z[prefix+'entropy'],z[out],rtol=0,atol=1.e-12)


def verify(v,d,run,path):
    b=float(BETA[v])
    t=U[v]
    validate(d,v,t)
    assert d['code']==BUILD[v] and d['sha_launch']==run['sha_launch']
    assert d['screen']==run['screen'] and d['checkpoint']['sha']==run['series'][-1]['sha']
    if v in OPEN:return
    p=d['pressure']
    assert p['coefficient']==b and p['initial']['positions']==1
    assert p['whole']['positions']==t*20 and len(p['windows'])==t//200
    assert p['initial']['first']==p['initial']['all']
    assert np.array_equal(p['initial']['scale_start'],path[0])
    assert p['whole']['scale_start']==p['initial']['scale_start']
    assert p['whole']['scale_last_before']==p['windows'][-1]['scale_last_before']
    for i,row_ in enumerate(p['windows']):
        assert row_['positions']==4000 and np.array_equal(row_['scale_start'],path[i])
        validate_log(row_,b)
    for k in ('initial','whole'):validate_log(p[k],b)
    for c in ('first','all'):
        for k,x in p['whole'][c].items():
            np.testing.assert_allclose(np.mean([r[c][k] for r in p['windows']],axis=0),x,atol=1.e-11,rtol=1.e-9)


def beta_local(s,c='all',j=3):
    h=s[c]['entropy'][j]
    if h<=0:return '—'
    return f"{s[c]['policy'][j]/h:+.6f}"


def generate(d,run,path):
    assert set(d)==set(LABEL) and len({r['bank'] for r in d.values()})==1
    for v,p in d.items():verify(v,p,run[v],path[v])
    for lines in zip(OPEN,LOW,ZERO,strict=True):
        for key in ('96','97'):
            for v in lines[1:]:
                for m in ('table','weight','first'):
                    assert d[v]['streams'][key][m]==d[lines[0]]['streams'][key][m]
    print('# 策略和熵各自把动作噪声往哪个方向推？\n')
    print('降低熵系数后，策略本身也可能推动噪声回升。下面对第四维单独列出导数，随后给出全部八维的局部抵消值。0.006 组在加装记录之前已经开跑，只比较模型读数和采样方差。\n')
    print('记 P 为策略损失对 log σ 的导数，H 为熵对 log σ 的导数，β 为熵系数。最小化的目标导数为 P − βH。**正值推动减噪，负值推动增噪**。H 大于零时，P/H 是让这两项恰好抵消的局部系数。若它为负，单靠降低非负的熵系数无法抵消策略项本身的增噪作用。')
    print('\n## 第四维在相同训练阶段的对照\n')
    print('导数按两卡平均，取自裁剪全局梯度和执行 Adam 之前。全池列按目标权重计算，实抽列含二范数抽样的逆概率补权。标准差是相应窗口末次更新后的实际值。\n')
    table('训练方法','熵系数','续训轮次','全池 P','全池 βH','全池合计','实抽合计','末次标准差')
    for both in zip(ZERO,LOW,strict=True):
        for v in both:
            w=d[v]['pressure']['windows']
            b=float(BETA[v])
            for begin,end in ([(0,1),(1,5)]+([(5,30),(30,35)] if len(w)==35 else [])):
                def avg(k):return np.mean([r['all'][k][3] for r in w[begin:end]])
                row(LABEL[v],BETA[v],f'{begin*200+1}–{end*200}',*(f'{x:+.6f}' for x in
                    (avg('policy'),b*avg('entropy'),avg('assigned'),avg('applied'))),f'{path[v][end,3]:.5f}')
    print('\n## 第四维的局部抵消系数随更新而变\n')
    table('训练方法','熵系数','起点首步','首 200 轮','最近 200 轮','全程每轮首步','全程所有步')
    for both in zip(ZERO,LOW,strict=True):
        for v in both:
            r=d[v]['pressure']
            row(LABEL[v],BETA[v],beta_local(r['initial']),beta_local(r['windows'][0]),beta_local(r['windows'][-1]),
                beta_local(r['whole'],'first'),beta_local(r['whole']))
    print('\n## 八维分别需要多大的熵系数才能抵消？\n')
    table('训练方法','熵系数',*(f'第{i+1}维' for i in range(8)))
    for both in zip(ZERO,LOW,strict=True):
        for v in both:
            r=d[v]['pressure']['windows'][-1]
            row(LABEL[v],BETA[v],*(beta_local(r,j=i) for i in range(8)))
    print('\n这张表取各自最后 200 轮。局部系数用导数总和相除，分母为零时留空。每轮固定一池数据和优势，20 次更新各自用当时的参数计算。优化器实际更新的是标准差参数，还受裁剪、动量和自适应步长影响。全程平均导数为零也不能推出标准差会保持不变。')
    print('\n## 相同种子编号，训练时真的走了同一条随机序列吗？\n')
    print('每个设置用两张卡，训练种子编号为 96、97。下表固定一种数据方法，对比两次正式训练，列出两张卡中有几张的记录完全相同。首批初态包括抽签数、槽号和权重。随机状态记录取自动作采样的前后，动作摘要则覆盖全部 32 步、每卡 4,096 条轨迹。\n')
    table('训练方法','对比系数','首批初态','首个动作前随机状态','32 步随机状态','32 步动作')
    for i,j in [(LOW,OPEN),(ZERO,OPEN),(ZERO,LOW)]:
        for v,w in zip(i,j,strict=True):
            def hit(*keys):
                return sum(all(d[v]['streams'][s][k]==d[w]['streams'][s][k] for k in keys) for s in ('96','97'))
            a=hit('first','table','weight')
            assert a==2
            row(LABEL[v],BETA[v]+' 与 '+BETA[w],a,hit('initial_rng'),hit('rng'),hit('actions'))
    print('\n随机状态在首个动作前就有差别时，两组在第一次参数更新前已不完全可比。即使随机状态相同，仿真状态变化也会改变动作均值。训练种子编号相同不足以证明两组共享相同的动作噪声。')
    from balance_at_point import details
    details(d,LOW,ZERO,LABEL,BETA)
    print('\n## 抽哪些行带来的梯度方差\n')
    table('采样方法','熵系数','轮数','二阶矩比','方差降幅下界','实际权重均值','目标权重均值')
    for group in zip(ZERO,LOW,OPEN,strict=True):
        for v in group:
            w=d[v]['conditional']['all']
            j=w['weighted_ratio']
            row(LABEL[v],BETA[v],U[v],pct(j),pct(1-j),f"{w['realized_mass']:.6f}",f"{w['target_mass']:.6f}")
    print('\n参照为在相同数据池、相同参数、相同熵系数下均匀有放回抽样。两者通过补权保持同一均值，扣掉相同的均值平方后，方差降幅至少达到单行二阶矩的降幅。这一比较只覆盖给定数据池后策略梯度的抽样方差，不含换池、换初态、优化器和评测噪声。改变熵系数改变了优化目标，不同系数组之间没有期望相同的保证。')


if __name__=='__main__':
    folder=Path(sys.argv[1])
    path,run=evidence(folder,'all')
    d={v:json.loads((folder/f'normTrain{143 if v in OPEN else 144}{v}.json').read_bytes()) for v in LABEL}
    generate(d,run,path)
