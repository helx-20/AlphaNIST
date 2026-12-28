"""Render the preregistered 12 by 11 results only after all 56 checkpoints agree."""
from pathlib import Path
import sys,json
import numpy as np
import focus_panel as native
from focus_effects import ORDER,EFFECTS,METHODS,AGES,RESULTS,NAMES,decide,SEED
from focus_train_end import digest
from focus_ledger_note import ledger,summarize

from focus_time import render as runtime
from focus_drift_note import verified as early
IDS='APCEFGH'
TEXT=('A 风险','P 不分裂','C 风险加成败差','E 动作','F 动作加成败差','G 动作加线性项','H 风险加线性项')
TASKS=('大齿轮','16 毫米方销','12 毫米方销','8 毫米圆杆','RJ45')
HEAD=('E − A','G − E','G − P','H − A','G − H','F − E','F − C','线性项交互','成败差交互','E − P','F − P','H − P')
KEYS=('mean','slope','shift')
LINES=((3,0),(5,3),(5,1),(6,0),(5,6),(4,3),(4,2),(5,3),(4,3),(3,1),(4,1),(6,1))
LEGEND=(1,0,2,3,4,5,6)


def read(p):
    return json.loads(p.read_bytes())


def diffs(rates):
    assert rates.shape[:2]==(7,8)
    y=np.array([rates[i]-rates[j] for i,j in LINES])
    y[7]-=y[3]
    y[8]-=rates[2]-rates[0]
    return y


def check(stats):
    assert stats['seed']==SEED==89123 and stats['family']==132
    assert stats['draws']==5000 and stats['strata']==25
    assert tuple(map(tuple,stats['order']))==ORDER and tuple(stats['outcomes'])==RESULTS
    assert tuple(stats['items'])==NAMES and stats['decisions']==decide(stats['items'])
    c=np.asarray(stats['counts'])
    assert c.shape==(3,5,56) and c.dtype.kind in 'iu' and c.min()>=0 and (c.sum(0)==20480).all()
    c=c.reshape(3,5,7,8)
    rates=c[0].sum(0)/1024.
    delta=diffs(rates)
    np.testing.assert_allclose(delta[7],delta[4]-delta[0],atol=1.e-10,rtol=0.)
    np.testing.assert_allclose(delta[8],delta[6]-delta[0],atol=1.e-10,rtol=0.)
    assert tuple(EFFECTS)==('E_A','G_E','G_P','H_A','G_H','F_E','F_C','linear_interaction',
                            'pair_interaction','E_P','F_P','H_P')
    for i,m in enumerate(EFFECTS):
        d=delta[i]
        expect={str(a):q for a,q in zip(AGES,d,strict=True)}
        expect.update(mean=d.mean(),slope=np.polyfit(np.arange(8),d,1)[0],shift=d[4:].mean()-d[:4].mean())
        for name,val in expect.items():
            v=stats['items'][m+'_'+name]
            assert np.isfinite(val) and abs(val-v['pp'])<1.e-10 and 0<=v['se']<np.inf
            if v['se']>1.e-11:
                assert 0<stats['critical']<np.inf
                h=stats['critical']*v['se']
                lo,hi=v['joint']
                assert lo==v['pp']-h and hi==v['pp']+h
                tag='positive' if lo>0 else 'negative' if hi<0 else 'unresolved'
            else:
                tag='undefined'
                assert v['joint'] is None
            assert v['direction']==tag
    return c


def load(root):
    x=read(root/'focusFull80.json')
    stats=x['stats']
    c=check(stats)
    assert x['gate']==native.GATE and x['seal']==native.LOCK==digest(root/'FOCUS_TRAIN_CN.md')
    assert x['files'][native.PRIOR]==native.PREV==digest(root/native.PRIOR)
    assert len(x['files'])==9 and len(x['training'])==len(x['totals'])==56
    assert len({u['sha'] for u in x['training'].values()})==56
    assert set(x['files'])=={native.PRIOR,*(native.reference(a).name for a in AGES)}
    assert len(set(x['files'].values()))==9
    base=early(root)
    times=[]
    both=[ledger(root,s) for s in (74,76)]
    balance=summarize(both)
    for i,k in enumerate(AGES):
        path=root/native.reference(k)
        assert digest(path)==x['files'][path.name]
        d=read(path)
        assert d['gate']==x['gate'] and d['seal']==x['seal'] and d['machine']=='original'
        assert d['pairs']==x['pairs'][str(k)] and d['trials']==102400 and d['slots']==37530
        assert d['tasks']==list(native.TASKS) and len(d['records'])==5 and d['ages']==[k]
        assert d['start']==72000 and len(d['pairs'])==21
        assert all(len(r['logs'])==len(r['models'])==7 for r in d['records'])
        assert d['order']==[native.label(m,k) for m in METHODS]
        if k>76:
            assert d['files']['FOCUS_RETRY_CN.md']==native.retry.PLAN==digest(root/'FOCUS_RETRY_CN.md')
            native.link_retry(k,d['training'],read(root/native.reference(76)))
        z=read(root/f'redoMotion{k}.json')
        assert z['age']==k and z['samples']==9600 and set(z['rows'])==set(METHODS)
        assert z['code']==digest(root/'focus_motion.py')
        if times:
            assert all(times[0][name]==z[name] for name in ('code','inputs','initial','samples','origin','sd','seal','risk','head','limited'))
        times.append(z)
        for j,m in enumerate(METHODS):
            n=native.label(m,k)
            assert x['training'][n]==d['training'][n] and x['totals'][n]==d['totals'][n]
            row=x['totals'][n]
            t=d['training'][n]
            v=z['rows'][m]
            assert v['label']==n and row['sha']==v['sha']==t['sha']
            assert len(v['sd'])==8 and min(v['sd'])>0 and len(v['metrics'])==6
            obs=v['metrics'][0]
            assert abs(sum(q['executed7']['motion']**2/5 for q in v['metrics'][1:])-obs['executed7']['motion']**2)<1.e-9
            if i==0 and m in ('focuspair','riskmean'):
                assert base[IDS[j]][1][1000]['original']==obs
            assert row['success']==c[0,:,j,i].sum()
            for h,name in enumerate(('by_task','safety','timeout')):
                assert row[name]==c[h,:,j,i].tolist()
            if j>=3:
                rec=both[int(k>76)][1][m]
                assert t['parent']==rec['parent'] and t['age']==1000*k
                if k in (76,80):
                    assert row['sha']==rec['model']['sha']==t['sha']
            for l,other in enumerate(METHODS[:j]):
                for h,name in enumerate(RESULTS):
                    y=c[h,:,j,i]-c[h,:,l,i]
                    r=d['pairs'][m+'_'+other][name]
                    assert r['net']==y.sum()==sum(r['by_bank'])==r['increases']-r['decreases']
                    assert r['by_task']==y.tolist()
    return stats,balance,times


def cell(v,d=3):
    b=v['joint']
    ci=(f"[{b[0]:+.{d}f}, {b[1]:+.{d}f}]" if b is not None else '不可估')
    return f"{v['pp']:+.{d}f} {ci}"


def outcome(stats,m):
    v=stats['decisions'][m]
    d=stats['items'][m+'_mean']['direction']
    if v['accelerating']:
        return '达到加速条件'
    if v['average']:
        return '平均领先，未证实加速'
    if d=='negative':
        return '平均落后'
    if d=='undefined':
        return '平均差区间不可估'
    return '平均差未分清'


def line(*cols):
    print('| '+' | '.join(map(str,cols))+' |')


def frame(*fields):
    print()
    line(*fields)
    line('---',*['---:']*(len(fields)-1))


def averaged(c):
    z=diffs(np.moveaxis(c,(2,3),(0,1)).astype(float)).mean(1)
    assert z.shape==(12,3,5) and not np.any(z.sum(1))
    return z


def fork_delta(c):
    """Change of source with and without outcome contrast, then compare the full method with P."""
    assert c.shape==(3,5,7,8) and IDS=='APCEFGH'
    a,p,b,e,f,_,_=c[0].astype(np.int64).sum(-1).T
    v=np.stack([e-a,f-e,b-a,(f-e)-(b-a),f-b,f-p],axis=-1)
    np.testing.assert_array_equal(v[:,0]+v[:,3],v[:,4])
    m=averaged(c)
    np.testing.assert_array_equal(v[:,[0,1,3,4,5]],8*m[[0,5,8,6,10],0].T)
    return np.stack([v[-1],v[:-1].sum(0),v.sum(0)])


def distances(times):
    assert [z['age'] for z in times]==list(AGES)
    d=[]
    for ref in times:
        row=[]
        for k in METHODS:
            v=ref['rows'][k]
            o=v['metrics'][0]
            a=o['executed7']
            assert a['n']==9600 and abs(a['motion']**2*(1.-a['cosine']**2)-a['orthogonal']**2)<1.e-8
            assert abs(o['mean_kl']-.5*o['all8']['motion']**2)<1.e-8
            row.append([a['motion'],a['cosine']**2,o['clipped_after'],o['mean_kl'],o['scale_kl'],o['gripper_rms']])
        d.append(row)
    z=np.asarray(d)
    assert z.shape==(8,7,6) and np.isfinite(z).all() and z.min()>=0
    return z


def render(stats,book,times,root):
    c=check(stats)
    z=distances(times)
    totals=c.sum(1)
    rates=totals[0]/1024.
    ix=stats['items']
    net=averaged(c)
    p=print
    p('# 把动作信息用于分裂和训练，八千轮后成功率怎样？')
    p(f"""
**只换分裂位置，{outcome(stats,'E_A')}。** 按动作敏感度选源（E）与按风险选源（A）相比，八点平均成功率差为 {cell(ix['E_A_mean'],4)} 个百分点。与不分裂（P）相比，E 为 {cell(ix['E_P_mean'],4)} 个百分点。

**在相同选源规则下加入线性动作项，{outcome(stats,'G_E')}。** G 相对 E 的平均差为 {cell(ix['G_E_mean'],4)} 个百分点。整套 G 相对不分裂的平均差为 {cell(ix['G_P_mean'],4)} 个百分点，斜率差为 {cell(ix['G_P_slope'],4)} 个百分点每千轮。把线性项换成两路成败差后，F 相对 E 的平均差为 {cell(ix['F_E_mean'],4)} 个百分点。

所有组从同一个 72,000 轮模型继续开熵训练，各用 {book['E']['steps']:,} 个仿真步，分两段各 4,000 轮。每个模型复用同一批五库的 102,400 局，保留各自的动作噪声，七关节限幅 0.9，限时 15 秒。只算没有安全失败的成功。**没有把推理时的额外修正加到这些模型上。** 以下区间只涵盖测试初态抽样，无法反映更换训练种子的波动。

E、G 按[复跑规则](FOCUS_REDO_CN.md)各取一条从 72,000 轮开始的完整曲线。H 在 76,000 轮保留原父模型，四个后续点评测均来自[第二段复跑](FOCUS_RETRY_CN.md)。早期漂移和[限幅诊断](FOCUS_CAP_RESULT_CN.md)用的 E、G 是首次训练的模型，只用于查明原因。另见[训练中各任务的构成变化](FOCUS_MIX80_CN.md)。

![五库原始曲线和组间配对差](focus89.png)

## 分开看选源和更新

| 选源 | 只用原优势 | 分裂后前八步加成败差 | 每一步加线性动作项 |
|---|---|---|---|
| 不分裂，只重采样开局 | P | — | — |
| 风险，按 p(1−p) 排序 | A | C | H |
| 动作，按系数平方和排序 | E | F | G |

A、P、C 复用[原先的轨迹](ACTION_RESULT_CN.md)，E、F、G、H 是这次训练的。分裂后两路独立。成败差按两路各自的结局打分，段末还未结束就用模型估计。线性项把动作头在抽样之前给出的方向与实际高斯噪声做内积，再加到标准化的优势上。它可能改变策略更新的期望。组间的初始抽样表相同，此后每 2,000 轮各自刷新。不同策略会影响采集到的开局、时长、风险表和分裂次数。

## 每千轮的实测值""")
    frame('千轮',*(IDS[j] for j in LEGEND),'E − A，局','G − E，局','G − P，局')
    for i,k in enumerate(AGES):
        y=totals[0,:,i]
        line(f'[{k}](redoPoint{k}.json)',*(f'{q:.3f}%' for q in rates[list(LEGEND),i]),
             *(f'{y[a]-y[b]:+,}' for a,b in LINES[:3]))
    y=totals[0].mean(1)
    line('八点平均',*(f'{v:.4f}%' for v in rates[list(LEGEND)].mean(1)),*(f'{y[a]-y[b]:+.2f}' for a,b in LINES[:3]))
    p('\n## 比较结果')
    p('\n平均差、后半变化的单位为百分点。斜率差的单位为百分点每千轮，按含截距直线拟合，不含共同起点。后半变化为 77–80 千轮平均差减去 73–76 千轮平均差。按[登记规则](FOCUS_TRAIN_CN.md)，只有平均差下界大于零才算本次平均领先，斜率差和后半变化的下界也大于零才达到加速条件。起点之后曾大幅下降时，单独一项斜率为正也可能只是回升。')
    p('\n线性项交互为 (G−E)−(H−A)，成败差交互为 (F−E)−(C−A)。正值表示附加项在按动作选源时的相对效果更好。')
    frame('比较','平均差','斜率差','后半变化','八点判断')
    for i,m in enumerate(EFFECTS):
        line(HEAD[i],*(cell(ix[m+'_'+h],4) for h in KEYS),outcome(stats,m))
    from action_parts import report as parts
    parts(c,IDS,LEGEND,frame,line,diffs,stats,EFFECTS)
    p('\n## 加入成败差后，能否超过不分裂？')
    p('\n下表把八个点的成功局数差相加，同一批测试初态重复使用。E−A 和 F−C 分别是加入成败差之前和之后，按动作选源相对按风险选源的差距。两列的变化等于 (F−E)−(C−A)。最后一列与常规不分裂直接比较。各任务只作描述，整体判断看上方 F−P 的平均差区间。')
    frame('八点累计，局','E − A','F − E','C − A','成败差交互','F − C','F − P')
    for name,ar in zip(('RJ45','其余四项','五项合计'),fork_delta(c),strict=True):
        line(name,*(f'{v:+,}' for v in ar))
    p('\n## 失败发生在哪些任务')
    p('\n每格为八个检查点的平均局数差，负数表示减少。每个任务每个检查点有 20,480 局，安全失败优先于成功。右三列相加为零。这些分解只用于解释总量。')
    frame('比较','任务','成功','安全失败','纯超时')
    for i in (0,1,2,3,5,6,9,10):
        assert abs(net[i,0].sum()/1024.-ix[EFFECTS[i]+'_mean']['pp'])<1.e-10
        for j,name in enumerate(TASKS):
            line(HEAD[i],name,*(f'{v:+.3f}' for v in net[i,:,j]))
        line(HEAD[i],'五项合计',*(f'{v:+.3f}' for v in net[i].sum(1)))
    p('\n## 策略在固定输入上移动了多少')
    p('\n[前千轮重放](FOCUS_DRIFT_CN.md)显示，局部建议的长度有限，累积的策略位移可能很大。以下沿用相同 9,600 个历史输入，计算七关节限幅后的期望动作相对 72 千轮的改变。逐维按起点标准差折算，再取向量长度的均方根。它解释同一输入给出什么动作，未度量线上状态分布。')
    frame('千轮',*(IDS[j] for j in LEGEND))
    for i,k in enumerate(AGES):
        line(f'[{k}](redoMotion{k}.json)',*(f'{v:.3f}' for v in z[i,list(LEGEND),0]))
    p('\n80 千轮时的投影占比是上表距离平方中可由起点的一次建议乘统一系数解释的部分。限幅列给出七个关节至少一个触及限幅的模型概率。KL 散度按八维限幅前的当前高斯分布相对起点计算，拆成均值项和噪声尺度项，夹爪列为按起点标准差折算的均值改变量均方根。')
    frame('组别','投影占比','限幅概率','均值项','尺度项','夹爪')
    for j in LEGEND:
        _,a,b,r,t,u=z[-1,j]
        line(TEXT[j],f'{a:.2%}',f'{b:.2%}',f'{r:.4f}',f'{t:.4f}',f'{u:.3f}')
    p('\n[第 73 千轮执行限幅对照](FOCUS_CAP_RESULT_CN.md)说明了切换执行设置时 RJ45 失败类型的变化。[开局占比和刷新](FOCUS_MIX80_CN.md)解释训练曲线在刷新前后的跳变。[训练账](FOCUS_LEDGER80_CN.md)列出分裂发生次数、两路最终结局、更新时已知的成败和优势变号情况。这些数据包含不同开局和可用名额的影响，不宜把一成一败直接解释成某个动作造成的变化。\n')
    runtime(root,[74,76])
    p('\n## 逐点差与同时区间')
    p(f'\n每库每任务内按初态槽有放回重抽，保留槽内所有道，按重抽局数还原各层比率。25 层等权，37,530 个槽，各组和轮次共用同一次重抽。种子 89123，5,000 次，全部 132 项共用最大绝对标准化偏差的 95% 临界值 {stats["critical"]:.6f}。')
    for j in (0,4):
        frame('比较',*(f'{k} 千轮' for k in AGES[j:j+4]))
        for i,m in enumerate(EFFECTS):
            line(HEAD[i],*(cell(ix[f'{m}_{k}']) for k in AGES[j:j+4]))
    p('\n[逐局配对汇总](focusFull80.json) · [五库核验](focus_panel.py) · [统计计算](focus_effects.py) · [56 个模型复算](focus_full.py) · [报告](focus_note.py) · [绘图](focus_chart.py)')


if __name__=='__main__':
    assert len(sys.argv)==2
    root=Path(sys.argv[1])
    render(*load(root),root)
