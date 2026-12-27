"""Check the locked head, holdout cohorts and joint intervals using only the public block summaries."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np
from hermite_stats import inference,old,calibration,KEYS
from hermite_runtime import FIRST,SECOND,THIRD,POLICY,CODE,split
from hermite_fit import choose,WIDTHS,EPOCHS
from variance_note import match,read,LABEL,SCALE,ci,pct,stamps,NAMES,METRICS


def lock_sha(r):
    return sha256(json.dumps(r,sort_keys=True,indent=1,allow_nan=False).encode()).hexdigest()


def verify(d,ref,pin,reps=10000):
    assert d['mode']==ref['mode']=='formal' and d['count']==192 and ref['count']==288
    assert d['reference']==pin and d['held_out']==[SECOND,THIRD+96]
    lock=d['locked']
    assert lock_sha(lock)==d['lock'] and lock['pilot'] is False
    assert lock['policy']==d['policy']==ref['policy']==POLICY
    assert lock['version']==ref['version']==CODE and lock['center']==ref['center']['sha']
    assert tuple(ref['arms'])==NAMES
    assert len(ref['records'])==576
    units={(p['index'],p['rank']):p['rows']['reference'] for p in ref['records']}
    full=[(i,j) for i in range(FIRST,THIRD+96) for j in (0,1)]
    assert list(units)==full
    prep,cal=lock['preparation'],lock['calibration']
    assert [(v['index'],v['rank']) for v in prep+cal]+[tuple(p[:2]) for p in d['checks']]==full
    assert len(prep)==160 and len(cal)==32 and len(d['checks'])==384
    for v in prep+cal:
        u=units[v['index'],v['rank']]
        assert all(u[q]==v[q] for q in ('sha','rows','paths'))
    assert all(v['role']==split(v['index']) for v in prep)
    assert all(split(v['index'])=='calibrate' for v in cal)
    assert all(split(i)=='test' for i,j,a,b in d['checks'])
    errors=[e for i,j,a,b in d['checks'] for e in (a,b)]+[v['replay'] for v in prep+cal]
    assert min(errors)>=0 and max(errors)==d['max_replay']<.001
    assert d['max_projection']==max(v['projection'] for v in prep)<.001
    h=lock['training']
    assert sum(v['rows'] for v in prep[:128])==h['scale']['rows']
    assert sum(v['rows'] for v in prep[128:])==h['validation']
    pairs=[(v['width'],v['epoch']) for v in h['history']]
    assert sorted(pairs)==sorted((i,j+1) for i in WIDTHS for j in range(EPOCHS))
    assert choose(h['history'])==h['selected']
    alpha=calibration(np.array([v['sum'] for v in cal]))
    assert alpha==lock['alpha']
    x=np.asarray(d['measure'])
    assert x.shape==(192,38)
    np.testing.assert_allclose(old(x),np.asarray(ref['measure'])[96:],rtol=1.e-11,atol=1.e-8)
    rows=inference(x.reshape(2,96,-1),alpha,reps)
    match(d['stats'],rows)
    for k,m in enumerate(METRICS):
        v,b,w,a=rows['moments'][k]
        table=rows['scales'][m]
        rel=table['control']['value']
        rho=table['rho']['value']
        match(rel,(alpha-b/w)**2*w/v-rho**2)
        match(rows['diagnostics'][m]['alignment'],rho/np.sqrt(1+a/v))
        for i,name in enumerate(NAMES):
            f=table['fork_given_'+name]['value']
            match((1+rel)*(1+f)-1,table['combined_'+name]['value'])
            g=rows['gain'][k][i]
            cost=rows['added'][i]/rows['duration']
            saving=(g[0]-2*alpha*g[1]+alpha**2*g[2])/(v*(1+rel))
            match(f,cost-(1+cost)*saving)
    return rows


NICK={'control':'单独逐步校正',**{'combined_'+n:'校正加'+LABEL[n]+'分裂' for n in NAMES}}


def headline(t):
    passed=[s for k,s in NICK.items() if t[k]['upper']<-.5]
    if passed:
        return '、'.join(passed)+'通过方差降幅超过 50% 的判据。'
    if all(t[k]['lower']>-.5 for k in NICK):
        return '四种方案的区间都排除了降幅过半。'
    return '尚不能确认有方案把方差降低一半以上。'


def answer(stats,m):
    s=stats['scales'][m]
    solo=s['control']
    plus=[LABEL[n] for n in NAMES if s['fork_given_'+n]['upper']<0]
    if plus:
        extra='校正后再分裂，'+'、'.join(plus)+'名单仍有额外节省。'
    else:
        extra='校正后再分裂，三份名单都没能确认另有节省。'
    return f"**{SCALE[m]}**单独校正的等步数方差变化为 {pct(solo['value'])}，同时区间 [{pct(solo['lower'])}, {pct(solo['upper'])}]。"+headline(s)+extra


def render(d,links):
    stats=d['stats']
    p=d['locked']
    fit=p['training']
    v=fit['selected']
    alpha=stats['alpha']
    lines=['# 在单条轨迹的每一步降噪，能把方差减半吗？','',
           answer(stats,'raw'),'',answer(stats,'adam'),'',
           *([f"**留出检验的是重新拟合的状态基线。** 选中模型只根据动作之前的信息预测一个数 cₜ，随状态变化。动作一次、二次系数和解析补回项均为零。实际未分裂估计为 Σ w Sₜ(Aₜ − {alpha:.6f} cₜ)。含动作项的两个候选在选型批没胜出，未用留出批评价。",''] if v['width']==1 else []),
           f"在 72,000 轮策略上锁定一个逐步校正模型。用 {stats['reference']:,} 个完整参照局估计整局波动，另按 {stats['openings']:,} 个新开局折算分裂成本。所有方案复用[同一批冻结实验](FOCUS_VARIANCE_RESULT_CN.md)后两段，不为校正追加仿真。负数表示波动减小。这里不测续训成功率。",'',
           '![原始梯度和固定 Adam 分母下的方差变化与区间](hermite95.png)','','## 同样仿真步数的总效果','',
           '下表统一相对未校正、不分裂。分裂的额外步数已计入。主判据看原始梯度同时区间的上端是否低于 −50%。','',
           '| 方案 | 原始梯度（%） | 固定 Adam 分母（%） |','|---|---:|---:|']
    def pair(key):
        return ' | '.join(ci(stats['scales'][k][key]) for k in METRICS)
    for k,title in NICK.items():
        lines.append(f'| {title} | {pair(k)} |')
    lines+=['','## 两个改动分别贡献多少','',
            '“加校正”以同一份未校正的分裂名单为分母。“加分裂”以只做逐步校正为分母。与上表对照时，先把百分比换成倍数再相乘。','',
            '| 变化 | 名单 | 原始梯度（%） | 固定 Adam 分母（%） |','|---|---|---:|---:|']
    for heading,key in [('加校正','control_given_'),('加分裂','fork_given_')]:
        for n in NAMES:
            lines.append(f'| {heading} | {LABEL[n]} | {pair(key+n)} |')
    lines+=['','## 逐步校正能解释多少整局波动','',
            '对当前状态的随机动作，减去预测的梯度贡献，再解析补回该状态下的期望。按原始梯度在独立校准集锁定一次系数 α，两种尺度和全部名单共用。下表把单独校正的效果拆成两部分。给定这个校正方向，将系数调到留出样本的最优值时，降幅为 ρ²。事先锁定的 α 与该值不同时，要扣除 (α − B/W)² W/V。两项仅用于解释，未用留出数据调参。','',
            '| 尺度 | ρ 和同时区间 | ρ² | 锁定系数损失 | 用平均中心算的对齐度 |','|---|---:|---:|---:|---:|']
    for j,m in enumerate(METRICS):
        r=stats['scales'][m]['rho']
        a,b,w,adj=stats['moments'][j]
        lines.append(f"| {SCALE[m]} | {ci(r,1.,5)} | {r['value']**2:.4%} | {(alpha-b/w)**2*w/a:.4%} | {stats['diagnostics'][m]['alignment']:+.6f} |")
    lines+=['','V 用两份独立中心分别中心化后做内积，B 为原始量与校正量的内积，W 为校正量平方范数，均按同一开局权重平方计。ρ = B/√(VW)。V 比平均中心下的平方范数少一项中心差，因此有限样本的 ρ 可能越过 ±1，原值保留。','',
            '| 尺度 | V | B | W | 中心差项 / V |','|---|---:|---:|---:|---:|']
    for j,m in enumerate(METRICS):
        a,b,w,adj=stats['moments'][j]
        lines.append(f'| {SCALE[m]} | {a:.7g} | {b:.7g} | {w:.7g} | {adj/a:.5%} |')
    lines+=['','## 选型与复算','',
            f"首段 64 个双卡批、{fit['scale']['rows']:,} 条动作拟合。另 16 批、{fit['validation']:,} 条动作选型，随后 16 批校准。验证选中 {v['width']} 个输出的第 {v['epoch']} 轮，锁定 α = {alpha:.8g}。",'',
            '| 网络预测内容 | 输出数 | 最佳轮次 | 验证集投影平方 / 预测二阶矩 |','|---|---:|---:|---:|']
    for width,name in [(1,'状态基线'),(9,'基线和一次项'),(45,'基线、一次项和二次项')]:
        valid=[z for z in fit['history'] if z['width']==width and z['score'] is not None]
        if valid:
            best=choose(valid)
            lines.append(f"| {name} | {width} | {best['epoch']} | {best['score']:.7g} |")
        else:
            lines.append(f'| {name} | {width} | — | 无非零输出 |')
    lines+=['',f"留出 52,196–52,387 共 192 个双卡批，分两段各 96 批配对重抽 {stats['reps']:,} 次。两列共 22 项同时 95% 区间，临界倍数 {stats['critical']:.5f}。区间只反映给定策略、中心、模型、系数后的新批次波动。短测四批仅核对实现。",'',
            f"逐局反传复算的最大相对误差为 {d['max_replay']:.3g}。双路比较保留分裂影响的同段前缀优势，共用前缀的逐步校正相消。计费未含离线计算，也未模拟多轮 PPO 的重新标准化、截断和参数变化。",'',
            '见[推导与预先登记](HERMITE_CN.md)、[重算脚本](hermite_note.py)。在 official 目录运行 python hermite_note.py . 可复现本页。','',
            '、'.join(stamps(*z) for z in links)+'。']
    return '\n'.join(lines)


def report(root):
    names=['hermite95formal.json','hermite95pilot.json','fv94formal.json']
    entries=[read(root/n) for n in names]
    (dig,d),(trial,p),(pin,ref)=entries
    assert p['mode']=='pilot' and p['count']==4 and p['stats'] is None and p['measure'] is None
    assert p['reference']==ref['trial'] and p['policy']==d['policy']
    assert p['lock']==lock_sha(p['locked']) and p['locked']['pilot'] is True
    verify(d,ref,pin)
    return render(d,[(n,item[0]) for n,item in zip(names,entries,strict=True)])


if __name__=='__main__':
    print(report(Path(sys.argv[1])))
