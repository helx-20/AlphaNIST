"""Reconcile the five contrasts with task-stratified counts and the three-outcome transition table."""
from pathlib import Path
import sys,json
import numpy as np
from aim_reduced import NAMES,ORDER,AGES,SEED,PART,effects,reductions
import aim_reduced_source as src
from state_risk import digest
from fixed_five import TASKS,verify

METRIC=('常规原噪声下的网络差','相同六成噪声下的网络差','减小噪声后网络差的变化',
        '常规网络减小噪声的增量','回调网络减小噪声的增量')
OUT={'negative':'负','positive':'正','unresolved':'未分出'}


def reconcile(p,reps=5000):
    assert tuple(map(tuple,p['order']))==ORDER and tuple(p['ages'])==AGES
    assert p['seed']==SEED==93261228 and p['reps']==reps
    q=np.asarray(p['counts'])
    assert q.dtype.kind in 'ui' and q.shape==(3,5,16) and q.min()>=0 and (q.sum(0)==20480).all()
    transition=np.asarray(p['transition'])
    change=reductions(transition)
    assert change==p['change']
    np.testing.assert_array_equal(transition.sum(3),q[:,:,2::4].transpose(2,1,0))
    np.testing.assert_array_equal(transition.sum(2),q[:,:,3::4].transpose(2,1,0))
    data=effects(q.sum(1))
    np.testing.assert_array_equal(data['S'][0],p['change']['net'])
    z=p['stats']
    assert z['family']==5 and tuple(z['items'])==NAMES and 0<z['critical']<10
    for key,t in z['items'].items():
        assert (data[key].sum(0)==0).all()
        assert t['se']>0
        val=data[key][0].mean()/1024
        np.testing.assert_allclose(t['pp'],val,atol=1.e-12)
        ci=val+z['critical']*t['se']*np.array([-1.,1.])
        np.testing.assert_allclose(ci,t['joint'],atol=1.e-12)
        assert t['direction']==('positive' if ci[0]>0 else 'negative' if ci[1]<0 else 'unresolved')
    return q,data


def validate(root,d):
    verify(d)
    assert d['files']['aimReducedControls93.json']==PART and d['files'][src.CONTROL.name]==src.PIN
    assert d['files']['AIM_REDUCED_CN.md']==src.PLAN
    for f,h in d['files'].items():
        assert Path(f).name==f and digest(root/f)==h
    repeat=root/'aimReducedRepeat93.json'
    assert digest(repeat)=='7145be5d4880185dee45cabf53fdc5fe274a7bb67c3ff5d587134794764d640c'
    check=json.loads(repeat.read_bytes())
    assert check['controls']==src.PIN
    assert [(r['age'],r['different'],r['net']) for r in check['rows']]==[(74,881,3),(78,806,-16)]
    assert check['mean_shift']==-13/4096.
    assert all(r['main_success']==d['totals'][r['main']]['success'] for r in check['rows'])
    assert tuple(d['tasks'])==tuple(TASKS)
    q,_=reconcile(d['analysis'])
    old=json.loads((root/src.CONTROL).read_bytes())
    for i,a in enumerate(AGES):
        p=src.naming('p',a)[1]
        jp='m93jp'+str(a)
        u=src.BASES[a][0]
        v='c93j'+str(a)
        assert d['order'][4*i:4*i+4]==[p,jp,u,v]
        crossed=json.loads((root/f'aimNoiseCheck93x{a}.json').read_bytes())
        model=json.loads((root/src.metadata(a)).read_bytes())
        assert model['models'][v]['sha']==d['totals'][v]['sha']
        assert model['models'][v]['source']==crossed['training'][src.naming('j',a)[1]]['sha']
        assert model['models'][v]['donor']==u and model['models'][v]['donor_sha']==old['totals'][u]['sha']
        for key,file in ((p,crossed),(jp,crossed),(u,old)):
            assert d['totals'][key]==file['totals'][key]
            for b,c in zip(d['records'],file['records'],strict=True):
                assert all(b[n]==c[n] for n in ('seed','initial','slots','bank'))
                assert all(b[n][key]==c[n][key] for n in ('models','logs'))
    for j,k in enumerate(('by_task','safety','timeout')):
        assert [d['totals'][name][k] for name in d['order']]==q[j].T.tolist()
    assert all([r['logs'][k]['gpu'] for r in d['records']]==src.CARDS for k in d['order'])


def render(p,reps=5000):
    q,data=reconcile(p,reps)
    stats=p['stats']
    z=stats['items']
    statement={'positive':'相同六成噪声下，全维回调组仍领先常规组。','negative':'相同六成噪声下，全维回调组落后常规组。',
               'unresolved':'相同六成噪声下，两组成功率未分出高低。'}[z['S']['direction']]
    interaction={'positive':'减小噪声后，两组的有符号差值增大。','negative':'减小噪声后，两组的有符号差值缩小。',
                 'unresolved':'未确认减小噪声改变了两组差距。'}[z['S_N']['direction']]
    def fmt(t):
        lo,hi=t['joint']
        return f"{t['pp']:+.4f} [{lo:+.4f}, {hi:+.4f}]"
    lines=['# 推理噪声已经调小时，训练回调还有多少收益？','',
           f"**{statement}** 四点平均每 102,400 局相差 {np.mean(data['S'][0]):+.2f} 局。{interaction}",'',
           '常规组不分裂。回调组按动作敏感度分裂，并向起点策略给出的建议位置回调。每个检查点把同轮常规组的八维标准差交给两个网络，分别用原值和逐维乘 0.6 的结果。网络包含观测归一化。两组在同一列比较时用完全相同的噪声。','',
           '## 四点平均','',
           '网络差取全维回调减常规，单位为百分点。区间对五项比较同时覆盖 95%。','',
           '| 比较 | 估计与区间 | 方向 |','|---|---:|---|']
    for k,n in zip(NAMES,METRIC,strict=True):
        lines.append(f"| {n} | {fmt(z[k])} | {OUT[z[k]['direction']]} |")
    lines+=['','## 各点成功率和六成噪声下的得失','',
            '挽回指常规失败而回调成功，丢失指常规成功而回调失败。按同局配对。','',
            '| 千轮 | 常规原档 | 回调共用原档 | 常规六成 | 回调共用六成 | 挽回 | 丢失 | 净增 |',
            '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for i,a in enumerate(AGES):
        cells=q[0].sum(0).reshape(4,4)[i]
        line=' | '.join(f'{r/1024:.3f}%' for r in cells)
        line+=' | '+' | '.join(str(p['change'][k][i]) for k in ('saved','lost','net'))
        lines.append(f'| {a} | {line} |')
    lines+=['','## 五项任务的变化','',
            '每项 20,480 局，取四点平均。表内均为回调减常规的局数，后面三列逐行相加为零。','',
            '| 任务 | 原档成功差 | 六成成功差 | 六成安全失败差 | 六成纯超时差 |',
            '|---|---:|---:|---:|---:|']
    e=effects(q)
    assert tuple(TASKS)==('gear_mesh_large','peg_insert_16mm','peg_insert_12mm','rod_insert_8mm','rj45')
    for i,name in enumerate(('大齿轮','16 毫米方销','12 毫米方销','8 毫米圆杆','RJ45')):
        values=[e['N'][0,i],*e['S'][:,i]]
        lines.append(f'| {name} | '+' | '.join(f'{np.mean(v):+.2f}' for v in values)+' |')
    lines+=['',f"按[事前方案](AIM_REDUCED_CN.md)复用常规组四份既有结果，新增四个回调模型的小噪声评测。固定五库共 37,530 个初态槽，按库与任务分层，槽内保留所有道和所有模型，配对重抽 {reps:,} 次。临界倍数为 {stats['critical']:.5f}。七关节 0.9 限幅，15 秒内成功且无安全失败。",'',
            '两次执行相同策略，个别局也会改变。第 74、78 千轮另有两份常规组旧记录，逐张量、初态、随机种子和卡序均相同，结局分别有 881、806 局不同。相互抵消后只差 +3、−16 局（主表减另一份）。若同时换用这两份旧记录，六成网络差的四点均值会移动 −0.0032 个百分点。此项仅解释复现误差，主表沿用事前指定原件。[逐局复查](aimReducedRepeat93.json)','',
            '沿用反复使用的测试库。区间只反映初态抽样差异，不计训练和仿真重复误差。这是两套完整方法的比较，无法单独归因于分裂，也不用于选择噪声倍率。','',
            '[五库记录与统计](aimReduced93.json) · [常规组复核](aimReducedControls93.json) · [统计代码](aim_reduced.py)']
    return '\n'.join(lines)


if __name__=='__main__':
    root=Path(sys.argv[1])
    data=json.loads((root/'aimReduced93.json').read_bytes())
    validate(root,data)
    print(render(data['analysis']))
