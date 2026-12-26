"""Cross-check all three native-noise arms and the conservative 22-contrast report."""
from pathlib import Path
import sys,json
from state_risk import digest
from opposed_native import (FLOOR,NAMES,ORDER,RESULTS,FILES,native,REF,NEW,AGES,
                            contrast,decide,np)
from opposed_note import cell

TEXT={'sprint':'独立分裂','plain':'不分裂','opposed':'反向配对'}
TASKS=('大齿轮','16 毫米销','12 毫米销','8 毫米杆','RJ45')
METRICS=('mean','slope','shift')


def check(a):
    assert tuple(map(tuple,a['order']))==ORDER and tuple(a['outcomes'])==RESULTS
    assert (a['draws'],a['seed'],a['strata'],a['checked'])==(5000,7341,25,11)
    assert a['normal_floor']==FLOOR and a['critical']==max(FLOOR,a['max_z'] or 0.)
    assert a['family']==22 and a['registered']==44 and tuple(a['items'])==NAMES
    c=np.asarray(a['counts'])
    assert c.shape==(3,5,24) and c.dtype.kind in 'iu' and c.min()>=0 and (c.sum(0)==20480).all()
    point,prev=contrast(c[0].sum(0)/1024.)
    for k,v in a['items'].items():
        assert abs(v['pp']-point[k])<1.e-10 and 0.<=v['se']<np.inf
        d='undefined'
        if v['joint'] is not None:
            lo,hi=v['joint']
            h=a['critical']*v['se']
            assert v['se']>1.e-11 and lo==v['pp']-h and hi==v['pp']+h
            d='positive' if lo>0 else 'negative' if hi<0 else 'unresolved'
        else:
            assert v['se']<=1.e-11
        assert v['direction']==d
    assert a['decisions']==decide(a['items'])
    return c.reshape(3,5,3,8)


def load(root):
    x=json.loads((root/'opposedFull80.json').read_bytes())
    stats=x['stats']
    c=check(stats)
    assert x['gate']==native.GATE and x['seal']==native.LOCK
    assert x['files'][native.PRIOR]==FILES[native.PRIOR]==digest(root/native.PRIOR)
    assert len(x['files'])==9 and len(x['training'])==len(x['totals'])==24
    for i,k in enumerate(AGES):
        path=root/native.reference(k)
        assert digest(path)==x['files'][path.name]
        d=json.loads(path.read_bytes())
        assert d['gate']==x['gate'] and d['seal']==x['seal']
        assert d['pairs']==x['pairs'][str(k)] and d['trials']==102400 and d['slots']==37530
        assert d['tasks']==list(native.TASKS) and len(d['records'])==5
        assert all(len(r['logs'])==len(r['models'])==3 for r in d['records'])
        for j,m in enumerate(native.ARMS):
            n=native.label(m,k)
            assert x['training'][n]==d['training'][n] and x['totals'][n]==d['totals'][n]
            row=x['totals'][n]
            assert row['success']==c[0,:,j,i].sum()
            for h,name in enumerate(('by_task','safety','timeout')):
                assert row[name]==c[h,:,j,i].tolist()
    return stats


def conclusion(a,m):
    v=a['decisions'][m]
    gap=a['items'][m+'_mean']
    if v['accelerating']:
        s='反向配对在这条曲线上达到加速条件'
    elif v['average']:
        s='反向配对的平均成功率较高，尚未检出加速'
    elif gap['direction']=='negative':
        s='反向配对的平均成功率较低'
    else:
        s='平均成功率未分出高低，也未检出加速'
    return '与'+TEXT[m]+'相比，'+s+'。'


def render(a):
    c=check(a)
    s=c[0].sum(0)/1024.
    y=a['items']
    print('# 两路动作噪声一正一反，训练表现如何')
    print()
    print('**'+''.join(conclusion(a,m) for m in REF)+'**')
    print()
    print('三个策略从同一份 72,000 轮模型开熵续训。各组动态更新初态抽样概率，若开启分裂，从局龄 8 步起选，每卡每次最多 40 份。'
          '反向配对让两路分别根据自己的观测计算动作均值和标准差，标准高斯扰动一正一反。任一路结束后解除配对。'
          '每组每千轮都用 262,144,000 个仿真步，副本占用计入预算。测试使用各检查点自身的动作噪声。')
    print()
    print('![八个检查点的成功率、两组对照和配对区间](opposedFull80.png)')
    print()
    print('## 先看是否涨得更快')
    print()
    print('差值为反向配对减去同列对照，单位为百分点，斜率按每千轮计。后四点相对前四点的变化看两组间的差距是否扩大。')
    print()
    print('| 对照 | 八点平均差 | 斜率差 | 后四点差减前四点差 |')
    print('|---|---:|---:|---:|')
    for m in REF:
        print('| '+TEXT[m]+' | '+' | '.join(cell(y[m+'_'+k]) for k in METRICS)+' |')
    print()
    print('## 每点五库共 102,400 局')
    print()
    print('| 轮次 | 反向配对 | 独立分裂 | 不分裂 | 反向减独立 | 反向减不分裂 |')
    print('|---|---:|---:|---:|---:|---:|')
    for i,k in enumerate(AGES):
        print(f'| {k},000 | {s[2,i]:.3f}% | {s[0,i]:.3f}% | {s[1,i]:.3f}% | '+
              ' | '.join(cell(y[f'{m}_{k}'],3) for m in REF)+' |')
    print(f'| 八点平均 | {s[2].mean():.3f}% | {s[0].mean():.3f}% | {s[1].mean():.3f}% | | |')
    print()
    print('各任务每点 20,480 局。下表按八点相加，只描述成败变化的来源。每个对照中，成功、安全失败和纯超时的差相加为零。')
    print()
    print('| 任务 | 比独立多成功 | 安全失败差 | 纯超时差 | 比不分裂多成功 | 安全失败差 | 纯超时差 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    diff=(c[:,:,2:,:]-c[:,:,:2,:]).sum(-1)
    assert (diff.sum(0)==0).all()
    for key,col in zip([*TASKS,'合计'],[*diff.transpose(1,2,0),diff.sum(1).T],strict=True):
        print('| '+key+' | '+' | '.join(f'{u:+,d}' for u in col.ravel())+' |')
    print()
    print('## 计算口径与限制')
    print()
    print('各对照都要求平均差、斜率差和后四点相对前四点的变化三个区间的下端均大于零，才称为加速。斜率含截距，共同起点未纳入。'
          '按五库五任务分层，对 37,530 个初态槽配对重抽 5,000 次，种子 7341。一个槽的所有道、检查点和方法一起抽。')
    print()
    print(f'已查看第 73,000 轮原噪声结果后，按要求取消了六成噪声补测。保留原噪声的 22 项，'
          f'95% 同时区间取最大标准化偏差临界值 {a["max_z"]:.5f} 和原定 44 项的双侧 Bonferroni 正态临界值 {FLOOR:.5f} 中较大者。'
          '每组只训练一次。区间反映测试初态的抽样变化，不含重训或仿真重跑的波动。')
    print()
    print('[试验设计](MIRROR_TRAIN_CN.md) · [缩减说明](FAILURE_OPT_CN.md) · [分裂步数](MIRROR_LEDGER_CN.md) · [汇总数据](opposedFull80.json)')


if __name__=='__main__':
    render(load(Path(sys.argv[1])))
