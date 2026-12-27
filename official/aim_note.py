"""Render the preregistered 12 by 11 results only after all 56 checkpoints agree."""
from pathlib import Path
import sys,json
import numpy as np
import aim_panel as native
from aim_effects import ORDER,EFFECTS,METHODS,AGES,RESULTS,NAMES,decide,SEED
from aim_train_end import digest
from aim_ledger_note import ledger,summarize

from aim_time import render as runtime
IDS='PEGIJKL'
TEXT=('P 不分裂','E 仅选源','G 直接线性项','I 全维零目标','J 全维建议','K 方向零目标','L 方向建议')
TASKS=('大齿轮','16 毫米方销','12 毫米方销','8 毫米圆杆','RJ45')
HEAD=('J − I','L − K','J − P','L − P','I − E','K − E','J − E','L − E','J − G','L − G','J − L','两种反馈增益之差')
KEYS=('mean','slope','shift')
LINES=((4,3),(6,5),(4,0),(6,0),(3,1),(5,1),(4,1),(6,1),(4,2),(6,2),(4,6),(4,3))
LEGEND=(0,1,3,4,5,6,2)


def read(p):
    return json.loads(p.read_bytes())


def diffs(rates):
    assert rates.shape[:2]==(7,8)
    y=np.array([rates[i]-rates[j] for i,j in LINES])
    y[11]-=y[1]
    return y


def check(stats):
    assert stats['seed']==SEED==93123 and stats['family']==132
    assert stats['draws']==5000 and stats['strata']==25
    assert tuple(map(tuple,stats['order']))==ORDER and tuple(stats['outcomes'])==RESULTS
    assert tuple(stats['items'])==NAMES and stats['decisions']==decide(stats['items'])
    c=np.asarray(stats['counts'])
    assert c.shape==(3,5,56) and c.dtype.kind in 'iu' and c.min()>=0 and (c.sum(0)==20480).all()
    c=c.reshape(3,5,7,8)
    rates=c[0].sum(0)/1024.
    delta=diffs(rates)
    np.testing.assert_allclose(delta[11],delta[10]-(rates[3]-rates[5]),atol=1.e-10,rtol=0.)
    assert tuple(EFFECTS)==('J_I','L_K','J_P','L_P','I_E','K_E','J_E','L_E','J_G','L_G','J_L','interaction')
    for m,ctrl in (('J','I'),('L','K')):
        vals=[stats['items'][m+'_'+k+'_mean']['direction'] for k in (ctrl,'P','E')]
        expected=None if 'undefined' in vals else all(z=='positive' for z in vals)
        assert stats['gains'][m]==expected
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
    x=read(root/'aimFull80.json')
    stats=x['stats']
    c=check(stats)
    assert x['gate']==native.GATE and x['seal']==native.LOCK==digest(root/'AIM_TRAIN_CN.md')
    assert x['files'][native.PRIOR]==digest(root/native.PRIOR)
    assert x['files']['AIM_TRAIN_CN.md']==native.LOCK
    assert len(x['training'])==len(x['totals'])==56
    assert len({u['sha'] for u in x['training'].values()})==56
    assert set(x['files'])=={native.PRIOR,'AIM_TRAIN_CN.md',*(native.reference(a).name for a in AGES),
                             *(native.old.reference(a).name for a in AGES)}
    assert len(set(x['files'].values()))==18
    for key,h in x['files'].items():
        assert digest(root/key)==h
    prior=read(root/native.PRIOR)
    assert prior['seal']==native.old.LOCK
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
        z=read(root/f'aimMotion{k}.json')
        assert z['age']==k and z['samples']==9600 and set(z['rows'])==set(METHODS)
        assert z['code']==digest(root/'aim_motion.py')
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
            assert z['seal']==native.LOCK and len(v['axis'])==6
            if j<3:
                old=f'redoMotion{k}.json'
                assert z['files']=={old:digest(root/old)}
                assert {key:value for key,value in v.items() if key!='axis'}==read(root/old)['rows'][m]
                assert row==prior['totals'][n] and t==prior['training'][n]
            axis=v['axis']
            for a,q in zip(axis,v['metrics'],strict=True):
                assert a['n']==q['all8']['n'] and 0<=a['over']<=a['same']<=a['defined']<=a['n']
                np.testing.assert_allclose(a['motion2'],q['all8']['motion']**2,atol=1e-10,rtol=1e-12)
                np.testing.assert_allclose(a['motion2'],a['orthogonal2']+a['parallel2'],atol=1e-10,rtol=1e-12)
            for field,vv in axis[0].items():
                sub=sum(q[field] for q in axis[1:])
                expect=sub if field in ('n','defined','over','same') else sub/5
                np.testing.assert_allclose(vv,expect,rtol=1e-10,atol=1e-12)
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


def split_axis(record):
    """Orthogonal decomposition. The middle term allows input-specific signed multiples."""
    pooled=record['metrics'][0]['all8']['cosine']
    x=record['axis'][0]
    d=x['motion2']
    assert x['defined']>0 and d>0 and pooled is not None
    common=pooled**2
    flexible=x['parallel2']/d-common
    orth=x['orthogonal2']/d
    np.testing.assert_allclose(common+flexible+orth,1.,atol=1e-12,rtol=1e-11)
    assert min(common,flexible,orth)>=-1e-12
    return common,max(0.,flexible),orth,x['same']/x['defined'],x['over']/x['defined']


def verdict(stats,key,ctrl):
    if stats['gains'][key]:
        return '三个对照的八点平均差均为正，同时区间均排除了零'
    blocks=[k for k in (ctrl,'E','P') if not stats['decisions'][key+'_'+k]['average']]
    return '相对 '+'、'.join(blocks)+' 的八点平均优势未得到证实'


def render(stats,book,times,root):
    c=check(stats)
    z=distances(times)
    totals=c.sum(1)
    rates=totals[0]/1024.
    ix=stats['items']
    net=averaged(c)
    p=print
    p('# 给动作建议设定目标后，续训成功率怎样变化？')
    for name,key,ctrl in [('全维反馈','J','I'),('方向反馈','L','K')]:
        p(f"\n**{name}（{key}）**。{verdict(stats,key,ctrl)}。相对同类零目标（{ctrl}）、只按动作选源（E）、不分裂（P）的八点平均差依次为 "+'、'.join(cell(ix[key+'_'+b+'_mean'],4) for b in (ctrl,'E','P'))+' 个百分点。')
    p(f"""
从相同的 72,000 轮策略出发，开熵续训两段各 4,000 轮，每组 {book['I']['steps']:,} 个仿真步。每个检查点用相同五库的 102,400 局。保留策略自己的噪声，七关节限幅 0.9，要求 15 秒内成功且没有安全失败。测试时只使用训练得到的策略，未附加任何动作修正。区间只覆盖测试初态抽样，未覆盖训练种子的差异。

E 和 G 两个对照沿用[完整复跑曲线](FOCUS_REDO_CN.md)。

![原始成功率和同轮配对差](aim93.png)

## 两对对照各自回答什么

| 比较 | 零目标 | 有建议 | 含义 |
|---|---|---|---|
| 全维 | I | J | 在相同观测上，对八维动作均值的偏移给反馈 |
| 方向 | K | L | 只对沿起点建议轴的偏移给反馈 |

每次用当前观测重算 72 千轮策略的均值与建议。I、K 往该均值回拉，J、L 在它的基础上沿建议移动一步。四组与 E 的分裂规则相同，每次按当前策略估计的动作敏感度选源。两路后续动作独立。反馈在整段优势标准化后加入，长度限制约束的是附加向量，无法限制策略在 PPO 更新后的实际偏移。每组每 2,000 轮单独刷新风险抽样表。

复用[上轮对照](FOCUS_RESULT_CN.md)的 P、E、G。G 每步直接加入线性动作项，不根据距离回拉。单看超过 G 仍不能判定目标方向有益。按[预先登记的条件](AIM_TRAIN_CN.md)，只有正目标相对自己的零目标、E 和 P 三个八点平均差下界都大于零，才认为该方法在本次比较中带来收益且总成绩领先。对照已用于分析，固定测试库也已多次使用。

## 每千轮的五库安全成功率""")
    frame('千轮',*(IDS[j] for j in LEGEND),*(k+'，局' for k in HEAD[:4]))
    for i,k in enumerate(AGES):
        y=totals[0,:,i]
        line(f'[{k}](aimPoint{k}.json)',*(f'{q:.3f}%' for q in rates[list(LEGEND),i]),
             *(f'{y[a]-y[b]:+,}' for a,b in LINES[:4]))
    y=totals[0].mean(1)
    line('八点平均',*(f'{v:.4f}%' for v in rates[list(LEGEND)].mean(1)),*(f'{y[a]-y[b]:+.2f}' for a,b in LINES[:4]))
    p('\n## 成功率和提升速度')
    p('\n平均差、前后变化的单位为百分点。斜率差按含截距直线拟合，单位为百分点每千轮。前后变化为 77–80 千轮平均差减去 73–76 千轮平均差，不含共同起点。三项同时区间下界都大于零，才说这一对有加速的证据。最后一行计算 (J−I)−(L−K)，正值表示全维反馈下的建议增益较大。')
    frame('比较','平均差','斜率差','前后变化','判断')
    for i,m in enumerate(EFFECTS):
        result=outcome(stats,m) if m!='interaction' else '两对增益的比较'
        line(HEAD[i],*(cell(ix[m+'_'+h],4) for h in KEYS),result)
    from action_parts import report as parts
    parts(c,IDS,LEGEND,frame,line,diffs,stats,EFFECTS)
    if root is not None:
        from aim_switch import report as switches
        detail=read(root/'aimFull80.json')
        switches(detail['switches'],detail['pairs'],totals[0],frame,line)
    p('\n## 哪些任务改变了成功率')
    p('\n每格为八个检查点的平均局数差。每个任务每个检查点有 20,480 局，负值表示减少。安全失败优先，故右三列相加为零。下表只作描述。')
    frame('比较','任务','成功','安全失败','纯超时')
    for i in range(8):
        assert abs(net[i,0].sum()/1024.-ix[EFFECTS[i]+'_mean']['pp'])<1.e-10
        for j,name in enumerate(TASKS):
            line(HEAD[i],name,*(f'{v:+.3f}' for v in net[i,:,j]))
        line(HEAD[i],'五项合计',*(f'{v:+.3f}' for v in net[i].sum(1)))
    p('\n## 起点策略和训练后策略在同一输入上的差异')
    p('\n用原先的 9,600 个历史观测计算七关节限幅后期望动作相对起点的变化。按起点各关节标准差折算，再取向量长度的均方根。这里所有策略使用完全相同的输入。实际训练时访问的状态可能不同，另见[两段训练统计](AIM_LEDGER80_CN.md)。')
    frame('千轮',*(IDS[j] for j in LEGEND))
    for i,k in enumerate(AGES):
        line(f'[{k}](aimMotion{k}.json)',*(f'{v:.3f}' for v in z[i,list(LEGEND),0]))
    p('\n以下用限幅前八维均值位移的平方和作分母。统一倍率指所有输入用一个有符号倍率拟合建议向量。各自倍率增量指允许每个输入各拟合一个有符号倍率后，多解释的部分。正交部分与每个输入的建议轴垂直。前三项相加为 100%，沿轴的部分也包括反向位移。同向和超过单次建议两列是有方向的计数，分母仅含建议非零的输入。')
    frame('千轮','组别','统一倍率','各自倍率增量','正交部分','同向','超过单次建议')
    for i in (0,3,7):
        for j in LEGEND:
            row=times[i]['rows'][METHODS[j]]
            line(AGES[i],TEXT[j],*(f'{q:.2%}' for q in split_axis(row)))
    p('\n80 千轮时的限幅概率按模型计算，指七关节至少一个触及限幅。KL 散度按八维限幅前高斯分布相对起点计算，拆成均值项和噪声尺度项。夹爪列为均值变化按起点标准差折算后的均方根。')
    frame('组别','限幅概率','均值项','尺度项','夹爪')
    for j in LEGEND:
        _,_,b,r,t,u=z[-1,j]
        line(TEXT[j],f'{b:.2%}',f'{r:.4f}',f'{t:.4f}',f'{u:.3f}')
    p()
    runtime(root,[74,76])
    p('\n## 逐点差与同时区间')
    p(f'\n每库每任务内按初态槽有放回重抽，保留槽内所有道，按重抽局数还原各层比率。25 层等权，37,530 个槽，各组和轮次共用同一次重抽。种子 93123，5,000 次，全部 132 项共用最大绝对标准化偏差的 95% 临界值 {stats["critical"]:.6f}。')
    for j in (0,4):
        frame('比较',*(f'{k} 千轮' for k in AGES[j:j+4]))
        for i,m in enumerate(EFFECTS):
            line(HEAD[i],*(cell(ix[f'{m}_{k}']) for k in AGES[j:j+4]))
    p('\n同样的 9,600 个输入上，另核了[两组之差和正组本身离建议有多远](AIM_MATCH_CN.md)，并在起点噪声下[直接执行全维目标](AIM_TARGET_RESULT_CN.md)。')
    p('\n[逐局配对汇总](aimFull80.json) · [五库核验](aim_panel.py) · [统计计算](aim_effects.py) · [56 个模型复算](aim_full.py) · [报告](aim_note.py) · [绘图](aim_chart.py)')


if __name__=='__main__':
    assert len(sys.argv)==2
    root=Path(sys.argv[1])
    render(*load(root),root)
