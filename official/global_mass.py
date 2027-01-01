"""The mass carried by rows with quota 20, including a centered-variance lower bound."""
from math import isclose
import numpy as np
from clean_more import HIGH, ORIGIN, BANK, RECIPES, CERT

N=131072
LAYOUT={
    'warm':[
        ('9.2 万轮起点',92000,84,2,'gsy',HIGH['f'][2],HIGH['f'][4][1]),
        ('11.3 万轮起点',113000,96,2,'gsx',HIGH['w'][2],HIGH['w'][4][1])],
    'original':[
        ('单池',84000,80,2,'gsb',ORIGIN,RECIPES[0]),
        ('双池',84000,80,4,'gdb',ORIGIN,RECIPES[1])],
}


def cap(r):
    assert r in (2,4)
    return (20/(2*r)-1)/19


def certificate(fraction,r):
    assert 0<=fraction<=1
    return max(0.,fraction-cap(r))


def check(z,meta,u=2000):
    label,start,seed,r,tag,sha,code=meta
    assert u in (8,2000)
    assert z['run']==f'CleanRows{tag}GrowplainS{seed}U{u}'
    assert z['method']=='rows' and z['updates']==u and z['parent']==sha and z['score']=='-'
    assert z['code']==code and z['bank']==BANK and z['screen']==CERT
    assert z['checkpoint']['iteration']==start+u and z['checkpoint']['adam']==(start+u+1)*20
    assert len(z['checkpoint']['sha'])==len(z['sha_launch'])==64 and 0<=z['checkpoint']['tail']<=350
    assert set(z['seeds'])==set(z['streams'])==set(str(seed+i) for i in range(r))
    a=z['conditional']
    assert a['ranks']==r and a['updates']==u and a['batch_rows']==65536 and a['rollout_rows']==r*N
    assert a['error_max']<=2.e-7 and sum(a['shifts'])==u*r
    w=list(z['seeds'].values())
    assert all(v['min_weight']==v['max_weight']==1 and v['mask_hits']==0 and v['unique_rows']==u*N for v in w)
    n=z['steps']
    assert n==r*u*N==sum(v['counts'][0] for v in w)
    h,f,e=[np.array(a[k]) for k in ('uses','failures','energy')]
    assert h.shape==f.shape==e.shape==(20,) and (h>=f).all() and (f>=0).all() and (e>=0).all()
    assert (h==h.astype('int64')).all() and (f==f.astype('int64')).all()
    assert np.isfinite(e).all() and e.sum()>0
    assert h.sum()==n and h@np.arange(1,21)==u*20*65536
    assert np.array_equal(f,np.sum([v['failure_multiplicity'] for v in w],0))
    assert f@np.arange(1,21)==sum(v['failure_draws'] for v in w)
    assert f.sum()==sum(v['counts'][2] for v in w)==sum(v['weighted_failures'] for v in w)>0
    assert all(isclose(v['sampled_weighted_failures'],v['weighted_failures'],rel_tol=2.e-7) for v in w)
    assert isclose(h[-1]/n,a['always_rows']) and a['always_rows']<=cap(r)
    assert isclose(e[-1]/e.sum(),a['always_energy'])
    left,right=a['uniform_bracket']
    assert 0<left<=right and isclose(right,e.sum()*(2*r-1)/(N*(N-1)*u*r*r))
    assert len(a['upper'])==5 and 0<=a['upper'][3]<1.e-17
    assert isclose(1-a['upper'][0]/left,a['reduction_lower'])
    t=a['blocks']
    assert [(b['start'],b['end']) for b in t]==[(i+1,min(i+100,u)) for i in range(0,u,100)]
    for field,key in [('bound','upper'),('reference','uniform_bracket')]:
        np.testing.assert_allclose(np.mean([b[field] for b in t],0),a[key],rtol=1.e-8,atol=1.e-15)
    return dict(name=label,steps=n,total=int(f.sum()),all=int(h[-1]),failed=int(f[-1]),
                rows=h[-1]/n,share=f[-1]/f.sum(),mass=e[-1]/e.sum(),
                centered=certificate(e[-1]/e.sum(),r),rank=r,lower=left,upper=a['upper'][0],
                improvement=a['reduction_lower'],check=z['checkpoint']['sha'][:12])


def report(scope,rows):
    warm=scope=='warm'
    title='从两份高分模型接着训' if warm else '从 8.4 万轮比较单池和双池'
    print(f'# {title}，哪些数据会在每个小批出现')
    print()
    for v in rows:
        print(f"- {v['name']}中，**{v['rows']:.2%}** 的行每批都用，占抽样前梯度平方和的 **{v['mass']:.2%}**。若按原方式在同一池均匀抽取，这部分行会贡献至少 **{v['centered']:.2%}** 的首批方差。")
    print()
    print('这些行在 20 个小批里每次都出现，按次数分摊总权重。给定这池数据、固定参数时，它们在新抽法下的直接抽样方差为零。换一批轨迹时，它们本身仍会变化。')
    print()
    print('| 训练组 | 采样行数 | 每批必选行 | 失败终止行 | 其中每批必选 | 占全部失败 |')
    print('|---|---:|---:|---:|---:|---:|')
    for v in rows:
        print(f"| {v['name']} | {v['steps']:,} | {v['all']:,} | {v['total']:,} | {v['failed']:,} | {v['share']:.2%} |")
    print()
    print('每行对应一次环境动作。失败只数该局的终止行，含安全失败和纯超时。选择次数来自每行策略梯度的大小，选样时没有要求失败必须优先。')
    print()
    print('## 首个小批的波动')
    print()
    print('| 训练组 | 均匀抽方差下界 | 整卡配额方差上界 | 至少降低 | 模型摘要 |')
    print('|---|---:|---:|---:|---|')
    for v in rows:
        print(f"| {v['name']} | {v['lower']:.6f} | {v['upper']:.6f} | {v['improvement']:.2%} | {v['check']} |")
    print()
    print('在各自的 2,000 轮训练数据上，按卡内均匀无放回的对照计算梯度协方差迹，再跨轮平均。对照用四行内积给出保守下界，配额组对同次数内的随机排列及随机起点给出上界。降幅按两个界的比得到。不同训练组的池不同，无法直接按绝对方差判断模型好坏。')
    print()
    print('固定参数时，每个指定小批的期望梯度等于当轮的原池平均梯度，整轮按次数校正后还可逐行还原。训练时参数逐批变化，不能据此保证最终参数位移的期望相同，也不能据此换算成功率。')
    print()
    print('## 为什么未中心化的平方和不能直接当方差')
    print()
    print('均匀抽样时，一行对方差的贡献正比于它的梯度减去这一卡当轮平均梯度后的长度平方。单看原始长度，所有行共同指向的部分也算进去了。可以用以下不等式在缺少完整向量时给出下界。')
    print()
    print('记每卡每轮中心化后的平方和合计为 V，所有行均值向量重复到对应行后的平方和合计为 M。原始平方和为 V + M。必选行的中心化平方和记为 A，原始平方和占比记为 e。每卡、每轮的必选行占比都不超过 p，所以这些行对应的均值向量平方和不超过 pM。')
    print()
    print('三角不等式和柯西不等式给出 e(V + M) ≤ (√A + √(pM))² ≤ (A/V + p)(V + M)，故 A/V ≥ e − p。各卡池大小和抽样数在本组保持相同，方差贡献比例里的有限总体校正因子相消。')
    print()
    rule='两卡训练时平均每行用五次，p 可取 4/19。'
    if not warm:
        rule+='四卡训练时平均每行用 2.5 次，p 可取 1.5/19。'
    print('每行至少进一次。要成为必选行，还要额外用 19 次。'+rule+'这里用逐卡逐轮都成立的上限，没有把全程平均比例误用为每一轮的上限。')
    print()
    source='、'.join(f'[{row[0]}](mass{row[4]}130.json)' for row in LAYOUT[scope])
    print(f'可复核的训练记录为{source}。计算见 [复算脚本](global_mass.py)。')


def main(root,scope):
    import json
    data=[]
    for spec in LAYOUT[scope]:
        path=root/('mass'+spec[4]+'130.json')
        data.append(check(json.loads(path.read_bytes()),spec))
    report(scope,data)
