"""Validate each paired timing cohort and rebuild the ten simultaneous comparisons."""
from pathlib import Path
import json,sys
import numpy as np
from stream_note import digest,match,interval,pct,fraction,cell,CATEGORIES,TASKS
from stream_stats import normalize,tag,AGES,METRICS,GROUPS
from stream_order import END,FIRST,STOP
from pace_report import CENTER,CODE,FITTED,HOLD,LOG,FORMAL,signed_record,CLOCK,CHECK,LAST,PILOT
from pace_stats import PAIRS,PHASE,NAMES,attribute,inference


LABEL=('A，每 8 步','B，分用 A 名额','C，每 4 步','D，每 2 步','不分裂')
PIN='8fc39ccbd098bc354e31af653f437e89cdedb2fe27ace21436072d48aec8fff8'


def allocation(d,records):
    assert d['columns']==['offered','space','short','blocked','used','steps']
    slots=np.asarray(d['slots'])
    assert slots.shape==(16,4,6) and np.issubdtype(slots.dtype,np.integer) and slots.min()>=0
    np.testing.assert_array_equal(slots[:,:,0],slots[:,:,1:5].sum(2))
    windows=slots.reshape(4,4,4,6).sum(1)
    np.testing.assert_array_equal(windows,d['windows'])
    assert (windows[:,[0,2,3],0]==32*len(records)).all()
    np.testing.assert_array_equal(windows[:,0,4],windows[:,1,0])
    assert (windows[:,1,4]<=windows[:,0,4]).all()
    assert (slots[:,1,0]<=slots[:,2,0]).all()
    assert (slots[:,:,5]<=342*slots[:,:,4]).all() and (slots[:,:,5]>=slots[:,:,4]).all()
    a=np.array([r['allocation'] for r in records])
    assert a.shape==(len(records),4,16) and a.min()>=0 and np.issubdtype(a.dtype,np.integer)
    assert all(0<r['new']<=r['full'] for r in records)
    assert (a[:,:,0]<=32).all()
    b=a[:,:,1:13].reshape(len(records),4,2,6)
    np.testing.assert_array_equal(b[:,:,:,0].sum(2),a[:,:,0])
    np.testing.assert_array_equal(b[:,:,:,0],b[:,:,:,1:5].sum(3))
    assert not b[:,:,0,1].any() and (b[:,:,:,4]<=16).all()
    for i,r in enumerate(records):
        assert r['counts'][0]==a[i,:,0].sum()
        assert r['counts'][1]==b[i,:,:,4].sum()
        for j in range(4):
            odd=(r['rank']+r['index']+FIRST//8+j)%2
            assert b[i,j,0,0]==(a[i,j,0]+odd)//2
    miss=a[:,:,0]-b[:,:,:,4].sum(2)
    np.testing.assert_array_equal(np.bincount(miss.ravel(),minlength=33),d['mismatch'])
    np.testing.assert_array_equal(b.sum(0),slots[::2,1].reshape(4,2,6))
    np.testing.assert_array_equal(a[:,:,0].sum(0),windows[:,0,4])
    np.testing.assert_array_equal(a[:,:,13:].sum(0),windows[:,[0,2,3],5])
    return slots,int(a[:,:,0].sum())


def verify(z):
    pilot=z['mode']=='pilot'
    assert z['mode'] in ('pilot','formal') and z['count']==(4 if pilot else 288)
    assert z['version']==CODE and z['decision']==PIN and z['head']==FITTED and z['early']==8
    assert z['source']=='new8' and z['refit']==LOG and z['holdout']==HOLD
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
    assert 0<d['quota_bound']<=len(records)*32*len(CLOCK)
    assert d['nominal']==128*len(records)
    data=np.array(z['measure'])
    assert data.shape==(len(ids),17)
    y=normalize(data.sum(0))
    np.testing.assert_allclose(y,d['mean'],rtol=1.e-9,atol=1.e-10)
    assert np.isfinite(y).all() and y[0]>0
    for j in range(len(ids)):
        for col,k in [(0,'reference'),(4,'new')]:
            assert data[j,col]==sum(u[k] for u in records[j*2:j*2+2])
    slots,count_a=allocation(d,records)
    entries=d['schedules']
    diag=np.diag(d['overlap'])
    parts={'by_phase':len(PHASE),'by_task':len(TASKS),'by_age':len(AGES)-1}
    for i,m in enumerate(NAMES):
        s=entries[m]
        assert s['n']+s['short']+s['blocked']==s['capacity']<=s['nominal']==d['nominal']
        for name,c in [('plan',0),('space',1),('short',2),('blocked',3),('n',4)]:
            assert s[name]==slots[:,i,c].sum()
        assert s['checks']==(4,8,8,16)[i] and s['steps'][1]==slots[:,i,5].sum()
        assert s['plan']==s['space']+s['capacity']
        assert s['plan']==(count_a if i==1 else d['nominal'])
        assert all(0<=t['counts'][i]<=128 for t in records)
        assert s['n']==diag[i]==sum(t['counts'][i] for t in records)
        np.testing.assert_allclose(np.array(s['real'])/d['openings'],y[3+3*i:6+3*i])
        for key,n in parts.items():
            assert len(s[key])==n and sum(u['n'] for u in s[key])==s['n']
            for v in ('steps','real','pred','parts'):
                np.testing.assert_allclose(np.sum([q[v] for q in s[key]],0),s[v],rtol=1.e-9,atol=1.e-5)
            for k,r in enumerate(s[key]):
                assert r['real'][0]==sum(r['steps'])/2
                np.testing.assert_allclose(np.sum(r['parts'],1),r['real'][1:],rtol=1.e-9,atol=1.e-6)
                if key=='by_phase' and PHASE[k]%(8,4,4,2)[i]!=0:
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
            if (i,j)==(2,1):
                assert a[2,0]==0 and a[4,1]==sum(r['c_before'] for r in records)
                assert all(0<=r['c_before']<=r['counts'][1] for r in records)
            match(delta['by_group'],attribute(y,i,j,(a[:,2:5]-a[:,5:])/d['openings']))
    if pilot:
        assert z['max_gap']<.001 and z['stats'] is None
        look={(r['index'],r['rank']):r for r in records}
        for u in z['proofs']:
            r=look[u['index'],u['rank']]
            assert u['gpu']==r['gpu'] and signed_record({k:v for k,v in u.items() if k not in ('index','rank','gpu')},r)==u
        assert len({(g['index'],g['rank'],g['t']) for g in z['proofs']})==len(z['proofs'])
        assert {(g['index'],g['rank']) for g in z['proofs'] if not g['both_zero']}==set(look)
        assert max(g['full_relative'] for g in z['proofs'] if not g['both_zero'])==z['max_gap']
    else:
        stats=inference(data.reshape(3,96,17))
        match(stats,z['stats'])
        assert stats['family']==10 and stats['seed']==76301225
    return d


def allowance(mean,fast,slow,axis):
    """Permitted wall-time increase per simulator step on a point-estimated cost frontier."""
    assert axis in (1,2) and 0<=slow<fast<4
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
    print('# 新版分裂头下，缩短检查间隔能省多少方差')
    print()
    outcome={-1:'有利',1:'不利',0:'未分出方向'}
    def direction(i,j):
        return outcome[s['direction'][tag(NAMES,i,j)]] if s['direction'] else '无法判定'
    print(f"**主比较为每 4 步检查一次减每 8 步一次，按预定判据{direction(2,0)}。** "
          f"原始梯度的差为 {ci(2,0)}，固定 Adam 分母时为 {ci(2,0,'adam')}。"
          f"进一步改为每 2 步一次，相对每 4 步为 {ci(3,2)}。负数表示按同样仿真步数折算后方差较低。")
    print()
    print('A 每 8 步最多 32 份。B 将 A 实际选到的名额分两次用，分别在当刻和 4 步后重新排名。'
          'C 每 4 步最多 16 份，D 每 2 步最多 8 份。各组都只取正净分，且每次最多借用一半刚重置的道。')
    print()
    print(f"把主比较逐次拆开，B 减 A 是 {ci(1,0)}，C 减 B 是 {ci(2,1)}。"
          '前者改变选取时机，也可能换掉开局或减少实际份数。后者放开名额，还会改变后续竞争。'
          '两项点估计相加等于主比较，区间不能直接相加。')
    print()
    print('## 同一批开局上的十项比较')
    print()
    print('差值以不分裂组为分母。原始梯度和固定 Adam 分母各自给十项同时 95% 区间。'
          '每段 96 个双卡批，三段分别配对重抽 10,000 次，共用索引。'
          '原始梯度上端小于零且固定分母下端不大于零，才判有利。反向同理。')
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
    for i,j in ((1,0),(2,0),(3,0),(3,2)):
        print(f'|{LABEL[j]} → {LABEL[i]}|{pct(allowance(mean,i,j,1))}|{pct(allowance(mean,i,j,2))}|')
    print()
    print('## 开局、名额和实际步数')
    print()
    print(f"冻结第 72,000 轮策略和新版分裂头，局龄 8 至 128 步可选。"
          f"第 352 至 383 步共有 {d['openings']:,} 个候选新开局，每组上限 {d['nominal']:,} 份。"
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
    print('### B 组实际用掉了多少名额')
    print()
    print('|窗口起点|A 实取|B 前半名额|前半使用|B 后半名额|后半使用|缺重置|缺候选|非正分|B 步数|A 步数|C 步数|D 步数|')
    print('|---'+'|---:'*12+'|')
    for j,t in enumerate(CLOCK[::4]):
        block=np.array(d['windows'][j])
        first,last=np.array(d['slots'])[[4*j,4*j+2],1]
        nums=[block[0,4],first[0],first[4],last[0],last[4],*block[1,1:4],*block[[1,0,2,3],5]]
        print(f'|{t}|'+'|'.join(f'{u:,}' for u in nums)+'|')
    print()
    losses=d['mismatch']
    total=sum(losses)
    lost=sum(i*n for i,n in enumerate(losses))
    assert total==4*len(z['records']) and lost==table[NAMES[0]]['n']-table[NAMES[1]]['n']
    print(f"逐卡共 {total:,} 个窗口，B 有 {total-losses[0]:,} 个窗口少于 A，合计少 {lost:,} 份。"
          "每次都受当时可借道数限制，缺额不补。")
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
    c_before=sum(r['c_before'] for r in z['records'])
    print(f"共同入选的开局中，C 的选择时刻均不晚于 B。正式窗口内仅由 B 选中的 {c_before:,} 个开局，"
          '逐个核回后均已由 C 在预跑中选过。')
    print()
    print('## 适用范围')
    print()
    print(f"短测四个双卡批单列，真实副本 {v['union']:,} 份。整批反传与逐项求和最大相对误差 "
          f"{pilot['max_gap']:.3g}，正式组段内前缀优势误差最大 {z['max_copy']:.3g}。"
          "本试验只比较冻结策略下按独立开局折算的梯度方差，未计频繁打分增加的墙钟时间。"
          "实际训练的成功率和斜率单独检验。")
    print()
    print('[方案](PACE_CN.md) · [时钟](pace_order.py) · [回放](pace_check.py) · '
          '[区间](pace_stats.py) · [短测](pace76pilot.json) · [正式](pace76formal.json)')


def run(root):
    pilot=root/'pace76pilot.json'
    z=json.loads((root/'pace76formal.json').read_bytes())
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
