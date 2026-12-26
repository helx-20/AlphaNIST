"""Validate each paired timing cohort and rebuild the ten simultaneous comparisons."""
from pathlib import Path
import json,sys
import numpy as np
from stream_note import digest,match,interval,pct,fraction,cell,CATEGORIES,TASKS
from stream_stats import normalize,tag,AGES,METRICS,GROUPS
from stream_order import END,FIRST,STOP
from loan_report import CENTER,CODE,FITTED,HOLD,LOG,FORMAL,signed_record,CLOCK,CHECK,LAST,PILOT
from stream_read import PIN as POLICY_PIN,LAW,RISK,NETS,POLICY,FIT_LOG,PRIOR
from loan_stats import NEST,BANDS,bands,PAIRS,PHASE,NAMES,attribute,inference


LABEL=('A，8 步半借 32','B，8 步全借 32','C，4 步半借 16','D，8 步全借 64','不分裂')
PIN='8fc39ccbd098bc354e31af653f437e89cdedb2fe27ace21436072d48aec8fff8'


def allocation(d,records):
    assert d['columns']==['offered','space','short','blocked','used','steps']
    a=np.asarray([r['allocation'] for r in records])
    assert a.shape==(len(records),8,4,6) and a.min()>=0 and np.issubdtype(a.dtype,np.integer)
    np.testing.assert_array_equal(a[:,:,:,0],a[:,:,:,1:5].sum(3))
    assert (a[:,::2,:,0]==[32,32,16,64]).all() and (a[:,1::2,:,0]==[0,0,16,0]).all()
    assert (a[:,:,:,5]<=342*a[:,:,:,4]).all() and (a[:,:,:,5]>=a[:,:,:,4]).all()
    free=a[:,:,:,0]-a[:,:,:,1]
    granted=free[:,::2,3]
    for j,x in enumerate([granted//2,np.minimum(32,granted),np.minimum(16,granted//2)]):
        np.testing.assert_array_equal(free[:,::2,j],x)
    h=np.array([r['history'] for r in records])
    assert h.shape==(len(records),3,7) and h.min()>=0 and np.issubdtype(h.dtype,np.integer)
    assert not h[:,:,4].any()
    for k,r in enumerate(records):
        assert 0<r['new']<=r['full']<=r['draws']
        assert max(r['counts'])<=r['union']<=min(sum(r['counts']),640)
        np.testing.assert_array_equal(r['counts'],a[k,:,:,4].sum(0))
        # At odd checks only floor(fresh/2) capped at 16 is observed.
        lo=int(granted[k].sum()+2*free[k,1::2,2].sum())
        hi=int(granted[k].sum()+np.where(free[k,1::2,2]<16,2*free[k,1::2,2]+1,64).sum())
        assert lo<=r['quota']<=hi
        for m,(i,j) in enumerate(NEST):
            before,after,same,early,late,left,right=h[k,m]
            assert after-before==left-right and before>=right
            assert same+early+left==r['counts'][i] and same+early+right==r['counts'][j]
        np.testing.assert_array_equal(h[k,2,:2],h[k,0,:2]+h[k,1,:2])
    slots=a.sum(0)
    np.testing.assert_array_equal(slots,d['slots'])
    np.testing.assert_array_equal(slots.reshape(4,2,4,6).sum(1),d['windows'])
    return slots,h.sum(0),a[:,:,3,4]


def verify(z):
    pilot=z['mode']=='pilot'
    assert z['mode'] in ('pilot','formal') and z['count']==(4 if pilot else 288)
    assert z['version']==CODE and z['decision']==PIN and z['head']==FITTED and z['early']==8
    assert z['source']=='new8' and z['refit']==LOG and z['holdout']==HOLD
    assert z['policy']==POLICY and z['risk']==RISK and z['table']==LAW
    assert z['fit']==FIT_LOG and z['pin']==POLICY_PIN and z['prior']==PRIOR
    match(z['nets'],json.loads(json.dumps(NETS)))
    assert 0<=z['max_copy']<1.e-5 and 0<=z['max_forecast']<.1
    assert z['reference_window']==[FIRST,STOP]
    assert z['checks']==len(CHECK) and z['center']['sha']==CENTER
    assert z['times']==list(CLOCK) and z['window']==[FIRST,LAST] and z['horizon']==END
    assert tuple(z['arms'])==NAMES
    d=z['detail']
    assert tuple(d['groups'])==GROUPS and tuple(d['ages'])==AGES and tuple(d['phase'])==PHASE
    assert d['parts']==['suffix','prefix','cross']
    records=z['records']
    ids=list(range(PILOT,PILOT+4)) if pilot else [t for _,n in FORMAL for t in range(n,n+96)]
    assert [(v['index'],v['rank']) for v in records]==[(t,j) for t in ids for j in (0,1)]
    for key in ('initial','rng','file'):
        assert len({r[key] for r in records})==len(records)
    for k,h in [('reference','reference'),('openings','new'),('union','union'),('quota_bound','quota')]:
        assert d[k]==sum(r[h] for r in records)
    assert 0<d['quota_bound']<=len(records)*64*len(CLOCK)
    data=np.array(z['measure'])
    assert data.shape==(len(ids),17)
    y=normalize(data.sum(0))
    np.testing.assert_allclose(y,d['mean'],rtol=1.e-9,atol=1.e-10)
    assert np.isfinite(y).all() and y[0]>0
    for j in range(len(ids)):
        for col,k in [(0,'reference'),(4,'new')]:
            assert data[j,col]==sum(u[k] for u in records[j*2:j*2+2])
    slots,hist,nominated=allocation(d,records)
    entries=d['schedules']
    diag=np.diag(d['overlap'])
    parts={'by_phase':len(PHASE),'by_task':len(TASKS),'by_age':len(AGES)-1}
    for i,m in enumerate(NAMES):
        s=entries[m]
        assert s['n']+s['short']+s['blocked']==s['capacity']<=s['nominal']==len(records)*(256 if i==3 else 128)
        for name,c in [('plan',0),('space',1),('short',2),('blocked',3),('n',4)]:
            assert s[name]==slots[:,i,c].sum()
        assert s['checks']==(4,4,8,4)[i] and s['steps'][1]==slots[:,i,5].sum()
        assert s['plan']==s['space']+s['capacity']
        assert s['plan']==s['nominal']
        for key in ('eligible','ties'):
            assert s[key]==sum(r[key][i] for r in records)
        assert all(0<=t['counts'][i]<=(256 if i==3 else 128) for t in records)
        assert s['n']==diag[i]==sum(t['counts'][i] for t in records)
        np.testing.assert_allclose(np.array(s['real'])/d['openings'],y[3+3*i:6+3*i])
        for key,n in parts.items():
            assert len(s[key])==n and sum(u['n'] for u in s[key])==s['n']
            for v in ('steps','real','pred','parts'):
                np.testing.assert_allclose(np.sum([q[v] for q in s[key]],0),s[v],rtol=1.e-9,atol=1.e-5)
            for k,r in enumerate(s[key]):
                assert r['real'][0]==sum(r['steps'])/2
                np.testing.assert_allclose(np.sum(r['parts'],1),r['real'][1:],rtol=1.e-9,atol=1.e-6)
                if key=='by_phase' and PHASE[k]%(8,8,4,8)[i]!=0:
                    assert r['n']==0
                if key=='by_phase' and k==0:
                    np.testing.assert_allclose(np.array(r['parts'])[:,1:],0,atol=1.e-6)
    for i,j in PAIRS:
        delta=d['changes'][tag(NAMES,i,j)]
        for key in parts:
            b=np.array([[v['real'] for v in entries[m][key]] for m in NAMES])
            match(delta[key],attribute(y,i,j,(b[i]-(b[j] if j>=0 else 0.))/d['openings']))
        if j>=0:
            a=np.array(delta['movement'])
            assert a.shape==(5,8) and a[0,0]==d['overlap'][i][j]==d['overlap'][j][i]
            np.testing.assert_array_equal(a[0,2:5],a[0,5:])
            np.testing.assert_array_equal(a[:3,0],a[:3,1])
            assert a[3,1]==a[4,0]==0 and a[:,0].sum()==diag[i] and a[:,1].sum()==diag[j]
            for col,idx in ((2,i),(5,j)):
                np.testing.assert_allclose(a[:,col:col+3].sum(0),entries[NAMES[idx]]['real'],rtol=1.e-9,atol=1.e-5)
            if (i,j) in NEST:
                h=hist[NEST.index((i,j))]
                np.testing.assert_array_equal(h,delta['history'])
                np.testing.assert_array_equal(h[2:],a[[0,1,2,3,4],[0,0,0,0,1]])
                assert not a[2].any()
            match(delta['by_group'],attribute(y,i,j,(a[:,2:5]-a[:,5:])/d['openings']))
    b=d['band_detail']
    np.testing.assert_array_equal(BANDS,d['band_names'])
    for (lo,hi),r in zip(BANDS,b,strict=True):
        assert r['n']==np.clip(nominated-lo+1,0,hi-lo+1).sum()
        assert r['real'][0]==sum(r['steps'])/2
        np.testing.assert_allclose(np.sum(r['parts'],1),r['real'][1:],rtol=1.e-9,atol=1.e-6)
    for k in ('n','steps','w','pred','real','parts'):
        np.testing.assert_allclose(np.sum([r[k] for r in b],0),entries[NAMES[3]][k],rtol=1.e-9,atol=1.e-5)
    match(d['by_band'],bands(y,np.array([r['real'] for r in b])/d['openings']))
    if pilot:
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
        stats=inference(data.reshape(3,96,17))
        match(stats,z['stats'])
        assert stats['family']==10 and stats['seed']==7625135
        assert not z['proofs'] and z['max_gap'] is None
    return d


def allowance(mean,fast,slow,axis):
    """Permitted wall-time increase per simulator step on a point-estimated cost frontier."""
    assert axis in (1,2) and 0<=slow<4 and 0<=fast<4 and fast!=slow
    def j(i):
        a=3+3*i
        return (mean[0]+mean[a])*(mean[axis]-mean[a+axis])
    x,y=j(fast),j(slow)
    if not np.isfinite([x,y]).all() or min(x,y)<=0.:
        return None
    return y/x-1.


def render(z,pilot):
    d=verify(z)
    v=verify(pilot)
    s=z['stats']
    table=d['schedules']
    mean=d['mean']
    def ci(i,j,m='raw'):
        return interval(s['scales'].get(m,{}).get('differences',{}).get(tag(NAMES,i,j),{}))
    print('# 刚重置的环境能否全部借给分裂')
    print()
    outcome={-1:'有利',1:'不利',0:'未达联合判据'}
    def direction(i,j):
        key=tag(NAMES,i,j)
        if not s['direction']:
            return '无法判定'
        if not s['direction'][key]:
            a,b=(s['scales'][m]['differences'][key]['joint'] for m in ('raw','adam'))
            if a and b and (a[1]<0.<b[0] or b[1]<0.<a[0]):
                return '两尺度方向相反'
        return outcome[s['direction'][key]]
    passed={True:'通过',False:'未通过',None:'无法判定'}[s['expanded']]
    print(f"**放开可借比例、把每次上限从 32 加到 64，{passed}预先登记的进一步节省判据。** "
          f"每 8 步查一次，主比较 D 减 A 为 {ci(3,0)}，固定 Adam 分母为 {ci(3,0,'adam')}。"
          "负数表示在相同仿真步数下估算的方差较低。")
    print()
    print(f"保持每 8 步至多 32 份，允许一次借完和分两次各借一半相比，"
          f"原始梯度差为 {ci(1,2)}，固定分母为 {ci(1,2,'adam')}。"
          "各组都只从刚重置且尚未行动的道借用名额，按预测净收益从高到低选，非正分不取。")
    print()
    print('## 同一批开局上的十项比较')
    print()
    print('差值以不分裂组为分母。原始梯度和固定 Adam 分母各自给十项同时 95% 区间。'
          '每段 96 个双卡批，三段分别配对重抽 10,000 次，共用索引。'
          '原始梯度上端小于零且固定分母下端不大于零，才判有利。反向同理。D 相对 A 和不分裂均有利，才判扩容通过。')
    print()
    print('|左组减右组|原始梯度|固定 Adam 分母|判定|')
    print('|---|---:|---:|---|')
    for i,j in PAIRS:
        print(f'|{LABEL[i]} − {LABEL[j]}|{ci(i,j)}|{ci(i,j,"adam")}|{direction(i,j)}|')
    print()
    print('## 同样时间下的打平条件')
    print()
    print('按点估计，想在相同时间内保持优势，新规则的每步总耗时最多可变动 $J_{原}/J_{新}-1$。'
          '负数表示还须提速。这里的 $J=(C+D)(V-G)$ 用完整成本，不能直接用两个降幅相除。'
          '这只是敏感性分析。是否省时要另测完整训练每步耗时，不能只看打分耗时。')
    print()
    print('|切换|原始梯度允许耗时变化|固定 Adam 分母允许耗时变化|')
    print('|---|---:|---:|')
    for i,j in ((3,0),(1,0),(3,1),(1,2)):
        print(f'|{LABEL[j]} → {LABEL[i]}|{pct(allowance(mean,i,j,1))}|{pct(allowance(mean,i,j,2))}|')
    print()
    print('## 开局、名额和实际步数')
    print()
    print(f"冻结第 72,000 轮策略和新版分裂头，局龄 8 至 128 步可选。"
          f"第 352 至 383 步共有 {d['openings']:,} 个候选新开局，每张卡的 3,328 道提供候选，128 道提供参照，640 道实测副本。"
          f"同一开局同刻入选只采一次，共实测 {d['union']:,} 份。第 352 至 415 步另有 {d['reference']:,} 个参照新开局。")
    print()
    print('|组别|分配名额|重置不足|候选不足|非正分未取|实际份数|实际副本步数|每份步数|成本 D/C|节省 G/V|')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for i,m in enumerate(NAMES):
        row=table[m]
        n=row['n']
        steps=row['steps'][1]
        print(f"|{LABEL[i]}|{row['plan']:,}|{row['space']:,}|{row['short']:,}|{row['blocked']:,}|{n:,}|{steps:,}|"
              f"{cell(fraction(steps,n))}|{pct(fraction(mean[3+i*3],mean[0]))}|{pct(fraction(mean[4+i*3],mean[1]))}|")
    print()
    print('实际副本步数只计到首次终止。净变化按 $(1+D/C)(1-G/V)-1$ 计算，额外成本 D 取原道和副本剩余步数的均值。'
          '节省量 G 含当段共同前缀的贡献，和 D 一起按候选新开局数摊薄。C、V 用参照新开局估计。')
    print()
    print('## D 组各名次付出的步数和带来的收益')
    print()
    print('净节省按每万个副本折算为参照方差的百分比，正数有利。按档平摊成本和节省的乘积。'
          '最后两列用实际名单去掉一档且不补位，列出该档存在时少掉的方差。这个量含交互，不能逐档相加。')
    print()
    print('|名次|份数|副本步数|平均后缀步数|原始节省 G/V|固定分母节省 G/V|原始净省/万份|固定分母净省/万份|原始去档对照|固定分母去档对照|')
    print('|---'+'|---:'*9+'|')
    for h,((lo,hi),b) in enumerate(zip(BANDS,d['band_detail'],strict=True)):
        n=b['n']
        def scale(k):
            return pct(fraction(b['real'][k],d['openings']*mean[k]))
        def share(key,axis,f):
            part=d['by_band'][key][axis]
            return pct(-part[h]*f) if part and n else '—'
        print(f"|{lo}–{hi}|{n:,}|{b['steps'][1]:,}|{cell(fraction(b['real'][0],n))}|{scale(1)}|{scale(2)}|"
              +'|'.join(share('shared',m,10000./max(n,1)) for m in METRICS)+'|'
              +'|'.join(share('drop',m,1.) for m in METRICS)+'|')
    print()
    print('## 是同一开局改了时机，还是选了别的开局')
    print()
    print('|左组减右组|同刻选中|左组更早|左组更晚|仅左组|仅右组|同一局改时机的贡献|换开局的贡献|')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for i,j in PAIRS:
        if j<0:
            continue
        r=d['changes'][tag(NAMES,i,j)]
        a=np.asarray(r['movement'])
        pieces=r['by_group']['raw']
        timing=pct(sum(pieces[1:3])) if pieces else '未定义'
        swap=pct(sum(pieces[3:])) if pieces else '未定义'
        print(f'|{LABEL[i]} − {LABEL[j]}|'+'|'.join(f'{int(u):,}' for u in np.max(a[:,:2],axis=1))+f'|{timing}|{swap}|')
    print()
    print('按同卡批、原道、出生时刻配对。最后两列用两组成本和节省量的中点展开乘积差，按来源精确相加。'
          '同一时刻的实测量逐项抵消。分项仅作描述。')
    print()
    r=d['changes'][tag(NAMES,3,1)]
    before,after,same,early,late,left,right=r['history']
    print(f'扩大每次名额时，D 比 B 累计多选的开局由预跑末的 {before:,} 变成窗口末的 {after:,}。'
          f'同一开局上 D 提早了 {early:,} 次，从未更晚。窗口内只有 B 选中的 {right:,} 个开局全部已由 D 在预跑中选过。'
          '因此第 33–64 名不能单独代表扩容后的变化。')
    print()
    print('|D 减 B|左减右的后缀步数|原始节省量差|固定分母节省量差|原始净变化|固定分母净变化|')
    print('|---|---:|---:|---:|---:|---:|')
    for h,(name,row) in enumerate(zip(('同刻','D 提前','B 提前','仅 D','仅 B'),r['movement'],strict=True)):
        cost,raw,adam=np.array(row[2:5])-np.array(row[5:])
        x=[r['by_group'][m] for m in METRICS]
        print(f'|{name}|{cost:+,.1f}|{raw:+.5g}|{adam:+.5g}|'
              +'|'.join(pct(q[h]) if q else '—' for q in x)+'|')
    print()
    print('## 适用范围')
    print()
    print(f"短测四个双卡批单列，真实副本 {v['union']:,} 份。整批反传与逐项求和最大相对误差 "
          f"{pilot['max_gap']:.3g}，正式组段内前缀优势误差最大 {z['max_copy']:.3g}。"
          "本试验只比较冻结策略下按独立开局折算的梯度方差，训练中借走全部空道会改变后续空道数，冻结对照中候选始终来自同一批未分裂的轨迹。未计额外排位与复制时间。"
          "实际训练的成功率和斜率单独检验。")
    print()
    print('[方案](LOAN_CN.md) · [时钟](loan_order.py) · [回放](loan_check.py) · '
          '[区间](loan_stats.py) · [短测](loan76pilot.json) · [正式](loan76formal.json)')


def run(root):
    pilot=root/'loan76pilot.json'
    z=json.loads((root/'loan76formal.json').read_bytes())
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
