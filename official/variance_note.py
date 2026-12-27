"""Validate the published block ledger and render the paired frozen-policy comparison."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np
from variance_stats import inference,normalize,ratios,KEYS,PAIRS
from variance_order import NAMES,FORMAL,PILOT,CLOCK,CHECK,LIMIT
from stream_evidence import METRICS
from variance_report import CODE,BUNDLE

LABEL={'action':'动作','risk':'风险','net':'净收益','none':'不分裂'}
SCALE={'raw':'原始梯度','adam':'固定 Adam 分母'}


def match(a,b):
    if isinstance(b,dict):
        assert set(a)==set(b)
        for k in b:
            match(a[k],b[k])
    elif isinstance(b,(list,tuple)):
        assert len(a)==len(b)
        for s,t in zip(a,b,strict=True):
            match(s,t)
    elif isinstance(b,(float,np.floating)):
        assert np.isfinite(a) and np.isfinite(b)
        np.testing.assert_allclose(a,b,atol=1.e-12,rtol=1.e-10)
    else:
        assert a==b,(a,b)


def read(path):
    raw=path.read_bytes()
    return sha256(raw).hexdigest(),json.loads(raw)


def verify(d,reps=10000):
    assert d['version']==CODE and d['sensor']==BUNDLE and d['mode']=='formal'
    assert tuple(d['arms'])==NAMES and list(CLOCK)==d['times']
    assert (d['count'],d['window'],d['reference_window'],d['checks'])==(288,[352,384],[352,416],47)
    blocks=np.asarray(d['measure'])
    assert blocks.shape==(288,14)
    stats=inference(blocks.reshape(3,96,14),reps)
    match(d['stats'],stats)
    md=d['detail']
    total=blocks.sum(0)
    y=normalize(total)
    match(md['mean'],y.tolist())
    c,g,r,b=ratios(y)
    rec=d['records']
    assert [(q['index'],q['rank']) for q in rec]==[(i,j) for _,s in FORMAL for i in range(s,s+96) for j in (0,1)]
    assert len({q['initial'] for q in rec})==len(rec)
    assert md['possible']==LIMIT*len(CLOCK)*len(rec)
    for name,key in [('reference','reference'),('openings','new'),('union','union'),('quota_bound','quota')]:
        assert md[name]==sum(q[key] for q in rec)
    for q in rec:
        assert 0<=q['quota']<=160 and q['union']<=480
        assert q['rows']['pairs']['paths']==2*q['union']
        assert q['rows']['reference']['paths']==q['reference']
        assert q['blocked'][:2]==[0,0]
        for i in range(3):
            assert q['counts'][i]+q['short'][i]+q['blocked'][i]==q['quota']
            assert 0<=q['counts'][i]<=q['eligible'][i]
            assert min(q['short'][i],q['blocked'][i],q['ties'][i])>=0
        assert max(q['counts'])<=q['union']<=sum(q['counts'])
    for key,col in [('reference',0),('new',4)]:
        np.testing.assert_array_equal(blocks[:,col],np.array([q[key] for q in rec]).reshape(-1,2).sum(1))
    m=np.array(md['overlap'])
    assert m.shape==(3,3) and (m==m.T).all() and (m>=0).all()
    triple=int(md['union']-np.trace(m)+np.triu(m,1).sum())
    assert 0<=triple<=min(m[0,1],m[1,2],m[0,2])
    assert (2*m.diagonal()-m.sum(0)+triple>=0).all()
    for i,name in enumerate(NAMES):
        row=md['methods'][name]
        for k in ['short','blocked','ties','eligible','counts']:
            assert row['selected' if k=='counts' else k]==sum(a[k][i] for a in rec)
        assert row['selected']==m[i,i]
        assert sum(row['steps'])==2*total[5+3*i]
        if row['selected']:
            match(row['average_remaining'],total[5+3*i]/row['selected'])
        else:
            assert row['average_remaining'] is None
        match(row['cost'],c[i])
        for h,z in enumerate(METRICS):
            match(row['scales'][z],dict(gross=g[h,i],net=r[h,i],conditional=b[h,i]))
    return triple


def pct(x):
    return f'{100*x:+.3f}%'.replace('-','−')


def ci(x,scale=100.,digits=3):
    def val(a):
        return f'{scale*x[a]:+.{digits}f}'.replace('-','−')
    return f"{val('value')} [{val('lower')}, {val('upper')}]"


def stamps(name,fp):
    return f'[{name}]({name})（{fp[:12]}）'


def verdict(stats,key):
    s=stats['scales'][key]
    lines=[]
    for k,vs in zip(KEYS[:2],['不分裂','按风险选源'],strict=True):
        item=s[k]
        effect='更低' if item['upper']<0. else '更高' if item['lower']>0. else '差异尚未分清'
        lines.append(f"与{vs}相比{effect}（{pct(item['value'])}）")
    return '，'.join(lines)


def render(x,triple,links):
    md=x['detail']
    stats=x['stats']
    possible,n=md['possible'],md['quota_bound']
    m=md['overlap']
    assert n>0
    lines=['# 每局最多二分一次，按动作敏感度选源省了多少方差？','',
           '按动作选源时，**原始梯度方差**'+verdict(stats,'raw')+'。',
           '','按动作选源时，**固定 Adam 分母下的方差**'+verdict(stats,'adam')+'。',
           '',f'冻结 72,000 轮开熵模型，在同一张开局表上比较。所有变化共用同表不分裂作分母，负数表示等仿真步数下梯度波动较小。这里测的是按独立开局折算的策略梯度方差迹，真实多步更新和续训成功率要另看。','',
           '## 同步数下的净变化','',
           '| 比较 | 原始梯度（%） | 固定 Adam 分母（%） |','|---|---:|---:|']
    for k,(i,j) in zip(KEYS,PAIRS,strict=True):
        right='none' if j<0 else NAMES[j]
        lines.append('| '+LABEL[NAMES[i]]+' 减 '+LABEL[right]+' | '+' | '.join(ci(stats['scales'][s][k]) for s in METRICS)+' |')
    lines+=['',f"前两行是主比较。两列共 12 项同时 95% 区间，按三段各 96 个双卡批配对重抽 {stats['reps']:,} 次，临界倍数 {stats['critical']:.5f}。判定用未四舍五入的区间端点。后两行直接对同批净变化做差。",
            '','## 多走多少步，省下多少波动','',
            f"参照局 {md['reference']:,} 个，平均 {md['mean'][0]:.2f} 步。原始和固定分母下的参照方差迹分别为 {md['mean'][1]:.7g}、{md['mean'][2]:.7g}。候选池在 32 步窗口新开 {md['openings']:,} 局。额外步数按每对两路各自走到首次终止的剩余长度取平均，跨段照计。",'',
            '| 名单 | 入选对数 | 使用可借名额 | 每对额外步 | 每百开局多走步数 | 步数增加 |','|---|---:|---:|---:|---:|']
    for i,name in enumerate(NAMES):
        v=md['methods'][name]
        rem='—' if v['average_remaining'] is None else f"{v['average_remaining']:.2f}"
        lines.append(f"| {LABEL[name]} | {v['selected']:,} | {v['selected']/n:.2%} | {rem} | {100*md['mean'][3+3*i]:.2f} | {v['cost']:.3%} |")
    lines+=['','| 尺度 | 名单 | 毛节省 G/V | 可触及份额估计 2G/V | 扣成本后变化 | 假设消去全部可触及波动后的变化 |','|---|---|---:|---:|---:|---:|']
    for s in METRICS:
        for name in NAMES:
            v=md['methods'][name]['scales'][s]
            lines.append(f"| {SCALE[s]} | {LABEL[name]} | {v['gross']:.3%} | {2*v['gross']:.3%} | {pct(v['net'])} | {pct(v['conditional'])} |")
    lines+=['','**为什么仅靠独立二分无法把总方差减半？** 固定分裂前历史，平均两条条件独立、同分布的后续只会把这段条件方差减半。选中之前已确定的波动仍在。设可触及条件方差占比为 f，额外步数相对占比为 d。按全方差公式，理想独立开局下 0 ≤ f ≤ 1，净节省为 (1+d)f/2 − d，至多 (1−d)/2。只要 d > 0，就无法靠这样的二分把总方差减半。负相关配对、改变开局表或逐步校正要另算。',
            '','可触及份额由不同窗口的入选与参照数据估计，有限样本不裁剪。表末列假设成本不变且所选后续波动全消失，仅用于看名单覆盖。三个方案共享原道，估算未包含长期占道改变以后的重置机会，也未计离线计算时间。','',
            '## 名额去了哪里','',
            f"576 个单卡批各检查 4 次，每次上限 40 对。每组最多 {possible:,} 对，因可借重置道不足少 {possible-n:,} 对，余 {n:,} 对。下表缺额按名额计，同分按检查次数计。",'',
            '| 名单 | 候选不足 | 净分非正 | 边界同分 | 只出现在这份名单 |','|---|---:|---:|---:|---:|']
    for i,name in enumerate(NAMES):
        v=md['methods'][name]
        sole=2*m[i][i]-sum(m[i])+triple
        lines.append(f"| {LABEL[name]} | {v['short']:,} | {v['blocked']:,} | {v['ties']:,} | {sole:,} |")
    lines+=['',f"按单卡批、原道、检查时刻去重后共 {md['union']:,} 对。动作与风险重合 {m[0][1]:,} 对，动作与净收益重合 {m[0][2]:,} 对，风险与净收益重合 {m[1][2]:,} 对，其中三者共有 {triple:,} 对。不同检查时刻单列。",'',
            '## 复算','',
            '见[预先登记](FOCUS_VARIANCE_CN.md)、[逐批汇总与输入摘要]('+links[0][0]+') 和[复算脚本](variance_note.py)。在 official 目录运行 python variance_note.py . 可重生成本页。短测仅核实现。','',
            '短测同精度重放包含 4 批 × 2 卡 × 47 时刻 × 4,096 道，共 1,540,096 行全道打分输入。按道的用途分，候选池占 1,251,328 行、独立参照占 96,256 行、备用占 192,512 行。候选池还要按局龄、是否分过和分数筛选。每批只有最后四个检查时点实际开副本。','',
            '、'.join(stamps(*p) for p in links)+'。']
    return '\n'.join(lines)


def report(root):
    names=['fv94formal.json','fv94pilot.json','fv94exact.json']
    entries=[read(root/n) for n in names]
    (digest,d),(trial,p),(exact,x)=entries
    assert (d['trial'],d['exact'])==(trial,exact)
    assert p['mode']=='pilot' and p['count']==4 and p['stats'] is None
    assert x['inputs']==[[q['index'],q['rank'],q['file']] for q in p['records']]
    assert x['code']==p['version']==d['version'] and x['sensor']==p['sensor']==d['sensor']
    assert x['total']==4096*47*8 and p['max_gap']<.001
    for k in ('table','policy','center','source','decision','arms'):
        assert d[k]==p[k]
    triple=verify(d)
    return render(d,triple,[(n,entry[0]) for n,entry in zip(names,entries,strict=True)])


if __name__=='__main__':
    print(report(Path(sys.argv[1])))
