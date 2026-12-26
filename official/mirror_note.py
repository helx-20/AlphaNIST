"""Rebuild three-way comparisons and explicitly charge time to each source task."""
from pathlib import Path
import json,sys
from hashlib import sha256

import numpy as np

from stream_note import digest,match,TASKS
from stream_read import PIN as POLICY_PIN,LAW,RISK,NETS,POLICY,FIT_LOG,PRIOR
from mirror_report import FIRST,STOP,CHECK,END,CLOCK,FORMAL,PILOT,NAMES,CENTER,LOG,CODE,FITTED,HOLD,signed_record
from mirror_stats import inference,breakdown,SEED

PIN='8fc39ccbd098bc354e31af653f437e89cdedb2fe27ace21436072d48aec8fff8'


def verify_detail(x,d):
    count=d['union']
    steps=np.asarray(d['duration'])
    assert count>0 and steps.shape==(3,) and (steps>=count).all()
    cross=np.asarray(d['cross'])
    tasks=np.asarray(d['task_outcomes'])
    assert cross.shape==(3,3,3) and tasks.shape==(5,3,3)
    for a in (cross,tasks):
        assert (a>=0).all() and np.issubdtype(a.dtype,np.integer)
    assert (cross.sum((1,2))==count).all()
    for k,(i,j) in enumerate(((0,1),(0,2),(1,2))):
        np.testing.assert_array_equal(cross[k].sum(1),tasks[:,i].sum(0))
        np.testing.assert_array_equal(cross[k].sum(0),tasks[:,j].sum(0))
        np.testing.assert_array_equal(tasks[:,i].sum(1),tasks[:,j].sum(1))
    a=np.asarray(d['task_inputs'])
    b=np.asarray(d['band_inputs'])
    assert a.shape==(5,3,3) and b.shape==(3,4,2)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert (a[:,:,0]>=tasks.sum(2)).all()
    np.testing.assert_allclose(a.sum(0).ravel(),x[5:],rtol=1.e-12,atol=1.e-6)
    np.testing.assert_allclose(b.sum(1),a.sum(0)[:,1:],rtol=1.e-12,atol=1.e-6)
    for k,q in breakdown(x,a,b).items():
        match(q,d[k if k!='methods' else 'contribution'])
    u=np.asarray(d['moments'])
    assert u.shape==(16,8) and np.isfinite(u).all()
    assert (u[0]==u[0,0]).all() and count<=u[0,0]<=d['common']
    for i,j,s in [(1,2,-1),(4,5,1),(4,7,-1),(8,9,-1)]:
        np.testing.assert_array_equal(u[i],s*u[j])
    assert (u[[4,6,11,13,15]]>=0.).all()
    np.testing.assert_allclose(u[:10]/u[0],d['synchronous'],rtol=1.e-12,atol=1.e-12)
    np.testing.assert_allclose(u[10::2]/steps[:,None],d['means'],rtol=1.e-12,atol=1.e-12)
    np.testing.assert_allclose(u[11::2]/steps[:,None],d['seconds'],rtol=1.e-12,atol=1.e-12)
    assert (u[11::2]*steps[:,None]>=u[10::2]**2-1.e-5).all()


def verify(z):
    pilot=z['mode']=='pilot'
    assert z['mode'] in ('pilot','formal') and z['count']==(4 if pilot else 288)
    assert z['version']==CODE and z['decision']==PIN and z['head']==FITTED and z['early']==8
    assert z['source']=='new8' and z['refit']==LOG and z['holdout']==HOLD
    assert z['reference_window']==[FIRST,STOP]
    assert z['checks']==len(CHECK) and z['center']['sha']==CENTER
    assert z['times']==list(CLOCK) and z['window']==[FIRST,STOP] and z['horizon']==END
    assert tuple(z['arms'])==NAMES
    d=z['detail']
    records=z['records']
    ids=list(range(PILOT,PILOT+4)) if pilot else [t for _,n in FORMAL for t in range(n,n+96)]
    assert [(v['index'],v['rank']) for v in records]==[(t,j) for t in ids for j in (0,1)]
    for key in ('initial','rng','file'):
        assert len({r[key] for r in records})==len(records)
    assert z['policy']==POLICY and z['risk']==RISK and z['table']==LAW
    assert z['fit']==FIT_LOG and z['pin']==POLICY_PIN and z['prior']==PRIOR
    match(z['nets'],json.loads(json.dumps(NETS)))
    assert tuple(d['methods'])==NAMES
    assert 0<=z['max_copy']<1.e-5 and z['max_forecast']>=0 and z['max_rounding']>=0
    for k,h in [('openings','new'),('reference','reference'),('union','union'),('quota','quota'),('common','common')]:
        assert d[k]==sum(r[h] for r in records)
    data=np.array(z['measure'])
    assert data.shape==(len(ids),14) and np.isfinite(data).all()
    t=np.array([r['lengths'] for r in records])
    assert t.shape==(len(records),3) and np.issubdtype(t.dtype,np.integer)
    for r,b in zip(records,t,strict=True):
        n=r['union']
        assert r['counts']==[n]*3 and 0<=n<=r['quota']<=32*len(CLOCK)
        assert n<=r['common']<=min(b[:2]) and (b>=n).all() and (b<=342*n).all()
        assert 0<r['new']<=r['draws'] and 0<=r['reference']
    for col,k in [(0,'reference'),(4,'new')]:
        np.testing.assert_array_equal(data[:,col],np.array([r[k] for r in records]).reshape(-1,2).sum(1))
    np.testing.assert_array_equal(t.sum(0),d['duration'])
    a,b,c=t.reshape(-1,2,3).sum(1).T
    for j,x in enumerate(((a+b)/2,(a+b+2*c)/4,(a+c)/2)):
        np.testing.assert_array_equal(data[:,5+3*j],x)
    verify_detail(data.sum(0),d)
    if pilot:
        # At Adam-scaled totals near 3e14, regrouped sums can differ by fractions of one unit.
        # Bind every bit of the source replay in addition to the numerical reconciliation.
        frozen=(json.dumps(z,indent=1,allow_nan=False)+'\n').encode()
        assert sha256(frozen).hexdigest()=='cff3cab0294c722487b0196a029b7fd780909f1928622183fd716809f734531d'
        assert z['max_gap']<.001 and z['stats'] is None
        look={(r['index'],r['rank']):r for r in records}
        for u in z['proofs']:
            assert (u['index'],u['rank']) in look
            r=look[u['index'],u['rank']]
            assert u['gpu']==r['gpu'] and signed_record({k:v for k,v in u.items() if k not in ('index','rank','gpu')},r)==u
        assert len({(g['index'],g['rank'],g['t']) for g in z['proofs']})==len(z['proofs'])
        assert {(g['index'],g['rank']) for g in z['proofs'] if not g['both_zero']}==set(look)
        assert max(g['full_relative'] for g in z['proofs'] if not g['both_zero'])==z['max_gap']
    else:
        stats=inference(data.reshape(3,96,14))
        match(stats,z['stats'])
        assert stats['family']==8 and stats['seed']==SEED and stats['reps']==10000
        assert not z['proofs'] and z['max_gap'] is None
    return d


def pct(v):
    return f'{100*v:+.3f}%'.replace('-','−')


def fmt(u):
    left,right=u['joint']
    return f"{pct(u['value'])} [{pct(left)}, {pct(right)}]"


def render(z,pilot):
    d=verify(z)
    v=verify(pilot)
    sta=z['stats']
    raw,adam=(sta['scales'][k] for k in ('raw','adam'))
    t=d['duration']
    n=d['union']
    c,g,h=d['reference_mean']
    print('# 两路高斯噪声方向相反，能否多省梯度方差')
    print()
    if sta['passed']:
        verdict='反向扰动通过了额外收益判据。'
    elif raw['difference']['joint'][0]>0.:
        verdict='反向扰动的原始梯度方差高于独立二分。'
    elif raw['difference']['joint'][1]<0.:
        verdict='反向扰动相对独立二分降低了原始梯度方差，未满足全部判据。'
    else:
        verdict='原始梯度下，未能分出反向扰动与独立二分的高低。'
    print(f"**{verdict}** 反向减独立的差值为 {fmt(raw['difference'])}，"
          f"换用固定 Adam 分母后为 {fmt(adam['difference'])}。两项都以不分裂时的方差为分母。")
    print()
    print("冻结第 72,000 轮策略，沿用原风险开局表和新版分裂头。每 8 步在可用道中挑最多 32 个开局，每局只分一次。"
          "每个入选状态实跑 A、B、C 三路。A 和 B 使用方向相反的高斯扰动，C 独立采样。"
          "A、B 任一路结束后，仍在跑的另一路从下一步恢复独立扰动。各道根据自己的观测计算策略分布。")
    print()
    print('## 固定仿真步数')
    print()
    print('| 比较 | 原始梯度 | 固定 Adam 分母 |')
    print('|---|---:|---:|')
    for k,l in [('opposite','反向 AB 减不分裂'),('independent','独立二分减不分裂'),
                ('difference','反向减独立二分'),('vs_ac','反向减只用 AC')]:
        print(f'| {l} | {fmt(raw[k])} | {fmt(adam[k])} |')
    print()
    print(f"主对照对 AC、BC 的步数与节省量分别取平均，再合并计费。共同使用 {d['reference']:,} 个参照开局，"
          f"平均 {c:.2f} 步。{d['openings']:,} 个候选新开局对应 {d['quota']:,} 个可用名额，实际选中 {n:,} 次。"
          "两两对照都只计一个额外副本。负值代表在同样步数下波动较小。"
          f"288 个双卡批按三段配对重抽一万次，八项同时 95% 区间的临界倍数为 {sta['critical']:.4f}。")
    print()
    print('## 时间成本和各段节省量')
    print()
    print("下表每行加回该方法相对不分裂的总变化。成本列是副本新增步数除以未分裂步数。"
          "其余四列将各段梯度差与全程梯度差取内积，包含段间交叉项，也包含成本与节省量的乘积。"
          "共同前缀仅指受到当前两路后续影响的段内优势，不重复收费。")
    print()
    print('| 尺度与用法 | 步数成本 | 共同前缀 | 1–8 步 | 9–32 步 | 33 步起 | 合计 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for j,label in enumerate(('原始','固定分母')):
        for i,name in enumerate(('反向','独立','只用 AC')):
            parts=np.array(d['credit'])[i,:,j]
            print(f'| {label}，{name} | '+' | '.join(map(pct,[d['cost'][i],*parts,d['total'][i][j]]))+' |')
    print()
    print('## 成败与副本来自哪些任务')
    print()
    print('| 来源 | 入选次数 | A 失败 | B 失败 | C 失败 | 反向，原始 | 独立，原始 | 反向，固定分母 | 独立，固定分母 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for i,name in enumerate(TASKS):
        outcomes=np.asarray(d['task_outcomes'][i])
        total=outcomes[0].sum()
        lost=outcomes[:,1:].sum(1)
        amount=np.asarray(d['per_task'])[i,:2].T.ravel()
        print(f'| {name} | '+ ' | '.join([*(f'{k:,}' for k in (total,*lost)),*map(pct,amount)])+' |')
    print()
    print("五项按来源任务分摊额外步数，每项计该任务新增步数除以全体基准步数，再扣去同一来源节省的方差。"
          "五项合计为总体变化。此前按原方差份额分摊成本的分任务表用的是另一种分法，单项不能直接比较。"
          "失败包括安全失败和纯超时。")
    print()
    print('| 路径 | 平均后续步数 | 成功 | 安全失败 | 纯超时 | 八维最大绝对噪声均值 | 最大二阶矩偏差 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for i,l in enumerate('ABC'):
        good,bad,late=np.array(d['task_outcomes'])[:,i].sum(0)
        gap=max(abs(np.array(d['seconds'][i])-1.))
        mean=max(abs(np.array(d['means'][i])))
        print(f'| {l} | {t[i]/n:.3f} | {good:,} | {bad:,} | {late:,} | {mean:.5f} | {gap:.5f} |')
    print()
    print('| 两路 | 一成一败 | 两路失败 | 两路成功 |')
    print('|---|---:|---:|---:|')
    for l,x in zip(('AB','AC','BC'),np.asarray(d['cross']),strict=True):
        print(f'| {l} | {x[0,1:].sum()+x[1:,0].sum():,} | {x[1:,1:].sum():,} | {x[0,0]:,} |')
    print()
    sync=np.array(d['synchronous'])
    print(f"A 与 B 同时在首局的步数为 {d['common']:,}，三路都存活时共 {int(d['moments'][0][0]):,} 步。"
          f"三路共同步内，AB 的逐维扰动乘积和等于 A 的平方和取负，AC 的逐维平均乘积绝对值最大为 {max(abs(sync[8])):.5f}。"
          "这些是分布核对，成败不同本身不代表梯度差异足够大。")
    print()
    print('## 核验与限制')
    print()
    print(f"另取四个双卡批短测，{v['union']:,} 个来源。逐项反传与整批反传的最大相对误差为 {pilot['max_gap']:.3g}。"
          f"正式组起始时两路从浮点动作反推扰动后的最大反号误差为 {z['max_rounding']:.3g}。"
          "运行时从每次采样前的随机状态重建标准高斯，直接核验改动的动作、首次终止、采样分布和对数概率。"
          "状态复制后仍可能有接触求解和浮点差异。步数换算忽略不同开局间协方差，不能据此推算多次优化后的成功率或墙钟速度。")
    print()
    print('[事前方案](FORK_MIRROR_CN.md) · [高斯采样](mirror_noise.py) · [计费](mirror_stats.py) · '
          '[短测](mirror76pilot.json) · [正式组](mirror76formal.json)')


def run(root):
    pilot=root/'mirror76pilot.json'
    z=json.loads((root/'mirror76formal.json').read_bytes())
    assert z['mode']=='formal' and digest(pilot)==z['trial']
    p=json.loads(pilot.read_bytes())
    assert p['mode']=='pilot' and p['trial'] is None
    for key in ('policy','head','pin','risk','table','nets','fit','material','center','decision','version'):
        assert z[key]==p[key]
    assert not {r['rng'] for r in z['records']}&{r['rng'] for r in p['records']}
    assert digest(root/'trial76formal.json')==PIN
    render(z,p)


if __name__=='__main__':
    run(Path(sys.argv[1]))
