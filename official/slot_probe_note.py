"""Read only manifests and reconstructed five-bank counts for the noise appendix."""
import sys,json
from pathlib import Path
import numpy as np
from state_risk import digest
from fixed_five import verify
from probe_note import cell,load as dynamic,COLS,TEXT
from probe_stats import ORDER as OLD
from slot_probe_stats import (AGES,ORDER,PRIMARY,BRIDGE,PRIOR,GROUPS,RESULTS,ARMS,
                              LEVELS,curves,seven,recover)
from slot_probe import METHODS,KEY,FULL,CONTROL,PIN,native,extra


def validate(a):
    assert a['draws']==5000 and a['seed']==7341 and a['strata']==25
    assert tuple(map(tuple,a['order']))==ORDER and tuple(a['outcomes'])==RESULTS
    z=np.asarray(a['counts'])
    assert z.shape==(3,5,64) and z.dtype.kind in 'iu' and (z>=0).all() and (z.sum(0)==20480).all()
    lines=curves(z[0]*100./20480)
    x=seven(lines)
    assert len(x)==14 and set(x)==set(a['overview'])
    for k,y in lines.items():
        row=a['overview'][k]
        v=np.asarray(row['series'])
        assert v.shape==(8,)
        np.testing.assert_allclose(v,y,rtol=0,atol=1e-10)
        np.testing.assert_allclose([row['first7'],row['mean']],[x[k],y.mean()],rtol=0,atol=1e-10)
    for family,names in [('primary',PRIMARY),('bridge',BRIDGE),('prior',PRIOR)]:
        b=a[family]
        assert set(names)==set(b['items']) and len(names)==b['family']
        q=b['critical']
        assert (q is not None)==any(v['se']>1e-11 for v in b['items'].values())
        assert q is None or (np.isfinite(q) and q>0.)
        for k,row in b['items'].items():
            v,s=row['pp'],row['se']
            assert np.isfinite(s) and s>=0.
            np.testing.assert_allclose(x[k],v,rtol=0,atol=1e-10)
            if s<=1.e-11:
                assert row['joint'] is None and row['direction']=='undefined'
            else:
                lo,hi=v-q*s,v+q*s
                assert np.asarray(row['joint']).shape==(2,)
                np.testing.assert_allclose(row['joint'],[lo,hi],rtol=0,atol=1e-10)
                assert row['direction']==('positive' if lo>0 else 'negative' if hi<0 else 'unresolved')
    return z


def load(root):
    get=lambda f:json.loads((root/f).read_bytes())
    d=get('slotProbe80.json')
    names=[KEY[m,t] for m in METHODS for t in AGES]
    assert d['order']==names and d['multiplier']==extra.MULT==.6
    assert d['devices']==extra.CARDS and d['machine']=='original' and d['gate']==extra.GATE
    assert set(d['files'])=={FULL,CONTROL,*(extra.metadata(s).name for s in extra.STAGES)}
    assert d['files'][CONTROL]==PIN and all(digest(root/f)==h for f,h in d['files'].items())
    prior,counts=dynamic(root)
    native_full=get(FULL)
    assert verify(d)==verify(native_full)==verify(get(CONTROL))
    assert native_full['gate']==d['gate'] and native_full['ages']==list(AGES)
    assert len(native_full['order'])==16 and native_full['stats']['family']==11
    a=d['stats']
    z=validate(a)
    recover(a['prior'],prior['primary'])
    jobs={}
    for stage,ids in extra.STAGES.items():
        op=get(extra.metadata(stage))
        assert op['n']==9600 and op['stage']==stage and op['seeds']==list(extra.SEEDS)
        assert op['program']==digest(root/'slot_scale.py') and op['base']==extra.EVAL
        assert op['gate']==d['gate'] and set(op['models'])==set(ids)
        assert set(op['original'])=={native.reference(extra.ACTIVE[k][1]).name for k in ids}
        assert all(h==native_full['files'][f]==digest(root/f) for f,h in op['original'].items())
        for k,y in op['models'].items():
            assert k not in jobs
            jobs[k]=y
            b=op['probe'][k]
            assert b['native']['mean']==b['changed']['mean']
            u=np.asarray(b['sigma'],np.float32)
            assert u.shape==(8,) and (u>0).all()
            np.testing.assert_array_equal(u*np.float32(.6),b['scaled'])
    assert set(jobs)==set(names)
    for i,(table,level,m,t) in enumerate(ORDER):
        if table=='dynamic':
            idx=OLD.index((level,'plain' if m=='plain' else 'sprint',t))
            np.testing.assert_array_equal(z[...,i],counts.reshape(3,5,48)[...,idx])
            continue
        key=(METHODS[ARMS.index(m)],t)
        k=KEY[key]
        n=native.label(*key)
        v=native_full['totals'][n]
        y=jobs[k]
        row=d['totals'][k]
        assert y==dict(key=k,name=n,source=v['sha'],sha=row['sha'],gpu=extra.CARDS,multiplier=.6)
        for j,c in enumerate(COLS):
            np.testing.assert_array_equal(z[j,:,i],(row if level=='scaled' else v)[c])
        for j,b in enumerate(d['records']):
            log=b['logs'][k]
            assert b['seed']==extra.SEEDS[j] and log['gpu']==extra.CARDS[j]
            assert all(len(log[f])==64 for f in ('log','summary'))
    return a,z.reshape(3,5,2,2,2,8)


def interpretation(a):
    rows=a['primary']['items']
    state=rows['fixed_rj45_interaction']['direction']
    other=rows['fixed_overall_scaled']['direction']
    return dict(positive='RJ45 上，降低执行噪声后分裂的相对表现再次改善。',
                negative='RJ45 上，降低执行噪声后分裂的相对表现变差，与动态表的结果方向相反。',
                unresolved='固定表上，尚未重现动态表中 RJ45 降噪后的相对改善。',
                undefined='RJ45 的交互项区间退化，未作复现判断。')[state]+dict(
                positive='六成噪声下，前七点五项平均是分裂组领先。',
                negative='六成噪声下，前七点五项平均是分裂组落后。',
                unresolved='六成噪声下，前七点五项平均未分出高低。',
                undefined='六成噪声下五项平均的区间退化。')[other]


def show(a,z):
    assert z.shape==(3,5,2,2,2,8)
    rows=a['primary']['items']
    print('# 固定开局表下，降低动作噪声对分裂效果的影响')
    print()
    print('**'+interpretation(a)+'**')
    print()
    print('两组都从第 72,000 轮开熵续训。这里把各自的动作标准差乘 0.6，均值网络和归一化不变。'
          '每组每点都是相同五库 102,400 局，RJ45 为其中 20,480 局。'
          '所有差值都用成功率的百分点表示，正数表示分裂组更高，或分裂组的相对表现改善。')
    print()
    print('![固定抽样表下原噪声与六成噪声的八点差值及前七点区间](slotProbe80.png)')
    print()
    print('## 73 至 79 千轮的四项主比较')
    print()
    print('第 80 千轮的动态表成绩促成了这项补测，所以沿用相同的前七点窗口。'
          '最后一点和全八点均值只在下文列出。原噪声一列为描述，后两列给出四项同时 95% 区间。')
    print()
    print('| 任务 | 原噪声下分裂差 | 六成噪声下分裂差 | 六成减原噪声 |')
    print('|---|---:|---:|---:|')
    for g in GROUPS:
        k='fixed_'+g+'_'
        print(f"| {TEXT[g]} | {a['overview'][k+'native']['first7']:+.4f} | {cell(rows[k+'scaled'])} | {cell(rows[k+'interaction'])} |")
    print()
    print('## 降噪后分裂效果的变化是否取决于抽样方案')
    print()
    print('对每种开局方案，先用六成噪声下的分裂差减去原噪声下的分裂差。'
          '最后一列再对两套方案相减，单独构造两项同时 95% 区间。两组已同时对齐至各自原生模型。')
    print()
    print('| 任务 | 固定表的变化 | 动态表的变化 | 固定减动态 | 判断 |')
    print('|---|---:|---:|---:|---|')
    for g in GROUPS:
        x,y=[a['overview'][f'{t}_{g}_interaction']['first7'] for t in ('fixed','dynamic')]
        v=a['bridge']['items']['change_'+g]
        judge=dict(positive='固定表更大',negative='固定表更小',unresolved='未分出',undefined='退化')[v['direction']]
        print(f'| {TEXT[g]} | {x:+.4f} | {y:+.4f} | {cell(v)} | {judge} |')
    print()
    print('## 固定表各点')
    for g in GROUPS:
        print()
        print('### '+TEXT[g])
        print()
        print('| 千轮 | 原噪声不分裂 | 原噪声分裂 | 差 | 六成不分裂 | 六成分裂 | 差 |')
        print('|---|---:|---:|---:|---:|---:|---:|')
        y=z[0,:,0]
        success=(y.mean(0) if g=='overall' else y[4])*100./20480
        for i,t in enumerate((*AGES,'八点平均')):
            row=success[...,i] if i<8 else success.mean(-1)
            line=f'| {t} |'
            for p,s in row:
                line+=f' {p:.3f}% | {s:.3f}% | {s-p:+.4f} |'
            print(line)
    print()
    print('## 口径与限制')
    print()
    print('从每份策略文件重建八维噪声，在 9,600 份输入上核对均值。'
          '固定表的两组、两档、八点共 160 份逐局文件都逐槽核对，并复算了动态表的四项主比较。'
          '每库每任务内按初态槽共同重抽 5,000 次，每层按实际抽中局数计比例，再等权。'
          '四项与两项分别控制组内误差。区间只反映测试初态的不确定性。')
    print()
    print('相同倍率保留了模型间绝对噪声的差异。每条轨迹只训练一次，测试库有复用。'
          '这些对照不能区分训练波动与开局表的单独作用，也不用于选择训练时点或判定学习速度。')
    print()
    print('[事前约定](FIXED_PROBE_CN.md) · [原噪声实训](FIXED_RESULT_CN.md) · '
          '[原动态表](SPRINT_PROBE_RESULT_CN.md) · [计数和区间](slotProbe80.json)')


if __name__=='__main__':
    show(*load(Path(sys.argv[1])))
