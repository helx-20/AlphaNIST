"""Reconcile the original and reduced-noise official runs before updating the results index."""
from pathlib import Path
import json,sys
import numpy as np
from fixed_five import verify
from stride_scale_report import (AGES,ORDER,CARDS,MULT,TYPES,ORIGINAL,PROOF,PIN,
                                 key,filename,limits,digest,torch)


def check_delta(r,one,two):
    for name,col in [('clean','by_task'),('safety','safety'),('timeout','timeout')]:
        x=r[name]
        assert x['net']==x['increases']-x['decreases']==sum(x['by_bank'])==sum(x['by_task'])
        assert x['by_task']==[i-j for i,j in zip(one[col],two[col],strict=True)]
        assert x['increases']<=min(sum(one[col]),102400-sum(two[col]))
        assert x['decreases']<=min(sum(two[col]),102400-sum(one[col]))
    for k in ('net','by_bank','by_task'):
        assert not np.any(sum(np.asarray(r[n][k]) for n in ('clean','safety','timeout')))


def validate(folder,z):
    assert tuple(z['order'])==ORDER and tuple(z['cards'])==CARDS and z['machine']=='original'
    base=verify(z)
    files=z['files']
    assert files['noiseGrid78full.json']==ORIGINAL and files['noiseGrid78.json']==PROOF
    for f,h in files.items():
        assert f==Path(f).name and digest(folder/f)==h
    previous=json.loads((folder/'noiseGrid78full.json').read_bytes())
    refs=json.loads((folder/'noiseGrid78.json').read_bytes())
    assert verify(previous)==base
    assert digest(folder/'stride_scale.py')==PIN
    for k,v in z['totals'].items():
        assert [r['logs'][k]['gpu'] for r in z['records']]==list(CARDS)
    s=z['stats']
    assert (s['family'],s['draws'],s['seed'])==(9,5000,7341)
    values=limits(np.asarray([z['totals'][n]['success']/1024 for n in ORDER]))
    for i,a in enumerate(AGES):
        p=z['paired'][str(a)]
        u,v=[key(a,m) for m in (False,True)]
        x,y=[z['totals'][k] for k in (u,v)]
        old=json.loads((folder/f'stride{a+1}ppo{a}.json').read_bytes())
        assert verify(old)==base and old['totals'][u]==x
        for r,b in zip(z['records'],old['records'],strict=True):
            assert all(r[n][u]==b[n][u] for n in ('models','logs'))
        std=z['scales'][str(a)]
        raw=torch.tensor(std['native'],dtype=torch.float32)
        assert list(raw.shape)==[8] and (raw>0).all() and torch.isfinite(raw).all()
        assert (raw*MULT).tolist()==std['scaled']
        check_delta(p['gain'],y,x)
        if i==0:
            assert previous['totals'][u]==x and previous['totals'][v]==y
            assert refs['probe'][v]['action_std_before_cap']==std['scaled']
            assert refs['probe'][u]['std']==std['native']
            for r,b in zip(z['records'],previous['records'],strict=True):
                assert all(r[n][v]==b[n][v] for n in ('models','logs'))
            continue
        h=json.loads((folder/filename(a)).read_bytes())
        assert h['program']==PIN and h['sha']==y['sha'] and h['source']==x['sha']
        assert std['native']==h['probe']['sigma'] and std['scaled']==h['probe']['scaled']
        check_delta(p['native'],x,z['totals'][key(84,False)])
        check_delta(p['scaled'],y,z['totals'][key(84)])
        for j,t in enumerate(TYPES):
            r=s['rows'][str(a)][t]
            e=values[i-1,j]
            assert abs(e-r['pp'])<1.e-9
            if r['se']>1.e-11:
                width=r['se']*s['critical']
                np.testing.assert_allclose(r['joint'],[e-width,e+width],rtol=0,atol=1.e-9)
            else:
                assert r['joint'] is r['single'] is None


def ci(r):
    t=r['joint']
    suffix=f"[{t[0]:+.3f}, {t[1]:+.3f}]" if t is not None else '未判定'
    return f"{r['pp']:+.3f} {suffix}"


def report(z):
    s=z['stats']
    q=s['rows']['96']
    suffix=q['interaction']['joint']
    effect='未分出减噪收益是否改变'
    if suffix and suffix[0]>0:
        effect='减噪收益上升'
    if suffix and suffix[1]<0:
        effect='减噪收益下降'
    lines=['# 官方开熵续训，按相同比例减小推理噪声','',
           f"**84,000 至 96,000 轮，原噪声下成功率变化 {q['native']['pp']:+.3f} 个百分点，六成噪声下变化 {q['scaled']['pp']:+.3f} 个百分点。** 两个变化相减为 {ci(q['interaction'])} 个百分点，按九项同时区间，{effect}。",'',
           '四个检查点来自同一条开熵训练。每次都将该模型的八维动作标准差分别乘 0.6，保留均值网络和观测归一化。按相同倍率缩放不等于实际噪声相同。这组对照无法把曲线变化单独归因于均值网络。','',
           '## 同轮减噪前后','',
           '每格为固定五个测试库、每项任务 20,480 局、总计 102,400 局。推理限幅 0.9，15 秒。差值均为六成噪声减原噪声。','',
           '| 千轮 | 原噪声 | 六成噪声 | 仅减噪后成功 | 仅原噪声成功 | 成功净差 | 安全失败差 | 纯超时差 |',
           '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a in AGES:
        t=[z['totals'][key(a,m)] for m in (False,True)]
        r=z['paired'][str(a)]['gain']
        counts=' | '.join(f"{v['macro']:.3%}（{v['success']:,}）" for v in t)
        net=' | '.join(f"{r[k]['net']:+,}" for k in ('clean','safety','timeout'))
        lines.append(f"| {a} | {counts} | {r['clean']['increases']:,} | {r['clean']['decreases']:,} | {net} |")
    lines.extend(['','## 各点相对 84 千轮的变化','',
                  '单位为百分点，方括号为九项同时 95% 区间。最右列是六成噪声下的变化减去原噪声下的变化，也等于本轮减噪收益减去 84 千轮减噪收益。','',
                  '| 千轮 | 原噪声变化 | 六成噪声变化 | 减噪收益变化 |','|---:|---|---|---|'])
    for a in AGES[1:]:
        lines.append(f'| {a} | '+' | '.join(ci(s['rows'][str(a)][t]) for t in TYPES)+' |')
    lines.extend(['','## 动作标准差','',
                  '按模型输出顺序，首行是 84 千轮限幅前的原始值，其余行是相对首行的百分比变化。','',
                  '| 千轮 | '+' | '.join(f'第 {i} 维' for i in range(1,9))+' |','|'+'---:|'*9])
    base=np.asarray(z['scales']['84']['native'])
    for a in AGES:
        t=np.asarray(z['scales'][str(a)]['native'])
        values=[f'{x:.4f}' for x in t] if a==84 else [f'{x:+.2%}' for x in (t/base-1)]
        lines.append(f'| {a} | '+' | '.join(values)+' |')
    lines.extend(['','按测试库和任务分层，37,530 个初态槽配对重抽 5,000 次，全程共用槽号。同槽内所有局一起取。第 84 千轮沿用噪声搜索时的原件，后续三点按[方案](STRIDE_SCALE_CN.md)补测。只训练了一次，区间未计入训练波动和先前选择倍率、轮次的影响。主曲线仍用原噪声。','',
                  '[逐项区间与计数](strideScaleResult96.json) · [抽样与核对](stride_scale.py) · [联合统计](stride_scale_report.py)'])
    return '\n'.join(lines)


if __name__=='__main__':
    root=Path(sys.argv[1])
    z=json.loads((root/'strideScaleResult96.json').read_bytes())
    validate(root,z)
    print(report(z))
