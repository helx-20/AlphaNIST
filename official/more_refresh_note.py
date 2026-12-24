"""Check the 64k-to-69k update lineage against the old run and each card's reset counters."""
from pathlib import Path
import sys
from grow_refresh_note import ARMS,TASKS,check_against_train,near,pair,read,validate
from more_plan import PARENTS,REFERENCE,PILOT,UPDATES


def previous(folder,m):
    entry=PARENTS[m]
    x=read(folder,f'verify{m}u7000r3.json')
    assert x['method']==m and x['ends']==[64000,128000,192000]
    old=x['models'][-1]
    assert old['fit']['at']==192000 and old['fit']['reference']==REFERENCE
    assert old['sha']==entry['risk'] and old['fit']['current']==entry['model']
    record=read(folder,entry['job']+'.json')
    assert record['refresh']==x['models'] and record['age']==65000
    check_against_train(record,x['models'],x['offsets'])
    return old


def pilot_record(folder,m,old):
    e=PARENTS[m]
    audit=read(folder,f'Search{m.capitalize()}S70U{PILOT}.json')
    ref=audit['reference']
    assert audit['method']==m and audit['updates']==PILOT and audit['age']==64000+PILOT
    assert audit['start']==audit['parent']==e['actor'] and not audit['solver_faults']
    assert ref['sha']==REFERENCE
    for k in ('table','ratio','risk','model'):
        assert ref[k]==e[k]
    assert ref['q']==old['q']
    near(ref['expected_reset_ess'],old['ess'])
    offsets=[[event['offsets'][j] for event in audit['changes']] for j in range(2)]
    check_against_train(audit,audit['refresh'],offsets,2)
    prior=e['model']
    for i,event in enumerate(audit['refresh'],1):
        validate(event,prior,512*i,True,320000)
        assert event['fit']['reference']==REFERENCE
        prior=event['fit']['current']
    return audit


def collect(folder,m,rounds,complete):
    assert m in ARMS and rounds in (0,1,2) and (not complete or rounds==2)
    old=previous(folder,m)
    pilot=pilot_record(folder,m,old)
    rows=[(64000,m,old,None)]
    prior=old['fit']['current']
    seen={prior}
    prefix=[]
    offsets=[[],[]]
    for j in range(1,rounds+1):
        r=read(folder,f'moreVerify{m}u5000r{j}.json')
        assert r['method']==m and r['ends']==[64000*k for k in range(1,j+1)]
        assert len(r['models'])==j and r['models'][:-1]==prefix
        assert [x[:-1] for x in r['offsets']]==offsets
        prefix,offsets=r['models'],r['offsets']
        for v in offsets:
            assert len(v)==j and all(b>a for a,b in zip([4096]+v,v))
        event=prefix[-1]
        paths=validate(event,prior,j*64000,False,320000)
        f=event['fit']
        assert f['reference']==REFERENCE and f['current'] not in seen
        seen.add(f['current'])
        prior=f['current']
        rows.append((64000+2000*j,m,event,paths))
    if complete:
        train=read(folder,f'Search{m.capitalize()}S70U{UPDATES}.json')
        assert train['age']==69000 and train['updates']==5000 and not train['solver_faults']
        assert train['entropy_on']==4000 and train['entropy_off']==1000
        for field in ('parent','method','initial','first','reference','start'):
            assert train[field]==pilot[field]
        check_against_train(train,prefix,offsets,2)
    return rows


def render(folder,a,b,closed):
    assert 1<=a<=2 and 1<=b<=2
    data=sorted(collect(folder,'growplain',a,closed)+collect(folder,'growtree',b,closed))
    print('# 延训到 69,000 轮期间的风险模型更新\n')
    print('两条策略各自继承第 64,000 轮的分类器和开局概率表，在第 66,000、68,000 轮重训。'
          '每次按开局时刻取 450 轮拟合、紧接着 50 轮留出，并在更新前留足 350 步来观察结局。'
          '首帧和途中均匀抽取的一帧共用整条路径的成败标签。按开局及分支的权重校正，同一初态可能多次出现。\n')
    print('## 同一批留出路径，更新前后对比\n')
    print('分别在每个任务内按总风险取权重最高的 1%，再合并计算命中失败的权重占比。'
          'Brier 分数为预测失败概率的加权均方误差，越小越好。覆盖率和误差描述预测质量，策略成功率单独评测。\n')
    print('| 轮次 | 方法 | 拟合路径 | 留出路径 | 首帧覆盖 | 随机帧覆盖 | 首帧 Brier | 随机帧 Brier |')
    print('|---:|---|---:|---:|---:|---:|---:|---:|')
    for t,m,e,v in data:
        if v is None:
            continue
        cols=[pair(e['fit'],frame,stat) for stat in ('coverage','failure_brier') for frame in ('initial','uniform')]
        print(f"| {t:,} | {ARMS[m]} | {v['train']:,} | {v['held']:,} | "+' | '.join(cols)+' |')
    print('\n## 全库重采时的开局份额\n')
    print('训练时在 262,144 个槽中统一抽取，每个槽由两卡的首帧风险均值打分。均匀抽取和风险比例抽取各占一半。'
          '分任务份额由这张全库概率表相加得到。总变差是相邻两版逐槽概率差的绝对值之和的一半。'
          '有效比例为 $1/\\sum_i p_i^2/q_i$，只描述开局权重的集中程度。\n')
    print('| 轮次 | 方法 | '+' | '.join(TASKS)+' | 总变差 | 有效比例 |')
    print('|---:|---|'+'---:|'*7)
    for t,m,e,v in data:
        tv='起点' if not v else f"{100*e['tv']:.2f}%"
        print(f"| {t:,} | {ARMS[m]} | "+' | '.join(f'{100*q:.2f}%' for q in e['q'])+f" | {tv} | {100*e['ess']:.2f}% |")
    print('\n已在 CPU 重训并重建两卡换表记录。'+('两条正式训练的换表序号与训练终点记录相符。' if closed else '仅列已经独立重建的更新。'))
    print('\n[设计](MORE_CN.md) · [此前三次更新](GROW_REFRESH_CN.md) · [更新核验](flow_proof.py) · [制表](more_refresh_note.py)\n')
    print(' · '.join(f'[{t:,} 轮{ARMS[m]}](moreVerify{m}u5000r{(t-64000)//2000}.json)' for t,m,e,v in data if v))


if __name__=='__main__':
    assert len(sys.argv)==5 and sys.argv[4] in ('open','closed')
    render(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]=='closed')
