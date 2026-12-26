"""Reconcile training counts, opportunities/actual copies and branch costs for both fixed-table arms."""
from pathlib import Path
import sys,json
import numpy as np

from fixed_ledger import AGES,TASKS,close,digest,combine,binary
from fixed_draw import TAGS,CAP,ORIGIN,admitted
from stream_note import match

LABEL=('不分裂','分裂')
TABLE={'slot':'逐槽表','ten':'十档表'}


def verify(row,z,u,first,n,i):
    shadow=i==0
    assert (z['fixed_tag'],z['updates'],z['arm'])==(TAGS[i],n,'tree')
    assert z['stem']==f'Renew{TAGS[i].capitalize()}S{first}U{n}'
    assert len(z['first'])==len(z['ranks'])==2
    for hdr,rank in zip(z['first'],z['ranks'],strict=True):
        assert len(hdr)==3 and hdr[1]==rank['batch0']
        assert all(isinstance(h,str) and len(h)==64 and int(h,16)>=0 for h in hdr)
    assert (z['restart']['shadow'],z['limit'])==(shadow,CAP)
    assert z['solver_faults']==0 and n==z['entropy_on'] and z['entropy_off']==0
    assert row['start']==z['start']==z['parent'] and (row['start']==ORIGIN)==(first==74)
    assert row['model']==z['model'] and z['code']==row['code']
    assert z['age']==(72000 if first==74 else 76000)+n
    assert [r['fit']['at'] for r in z['refresh']]==([512,1152] if n==36 else [64000,128000])
    assert all(r['tv']==0 for r in z['refresh'])
    assert [r['seed'] for r in z['ranks']]==[first,first+1]
    assert sum(r['total_draws'] for r in z['ranks'])==row['draws']
    close(row,shadow,n)
    all_steps=row['total']
    match(all_steps,combine(row['by_task']))
    assert all_steps['total_steps']==z['total']['steps']==8192*32*n
    assert all_steps['raw']==z['total']['failed'] and all_steps['safety']==z['total']['safety']
    assert all_steps['roots']==z['total']['unique_failed_starts']
    match(row['mature'],binary.finish(binary.total(row['tasks'])))
    assert len(row['by_task'])==len(row['tasks'])==5
    for k,t in enumerate(row['by_task']):
        assert t['selected']==sum(r['branches']['by_task'][k] for r in z['ranks'])
        for field,col in [('raw',2),('safety',3),('total_steps',0)]:
            assert t[field]==sum(r['by_task'][k][col] for r in z['ranks'])
    b=row['opportunities']
    assert 0<=b['possible_full']<=b['checks']-b['possible_empty']<=b['checks']
    assert 0<=b['actual_full']<=b['checks']-b['actual_empty']<=b['checks']
    assert b['actual']==sum(x['copies'][i] for x in u)
    assert b['possible']==sum(x['potential'][i] for x in u)
    assert all_steps['steps']==sum(x['extra_steps'][i] for x in u)
    for rec,peer in zip(z['ranks'],u,strict=True):
        x=rec['branches']
        assert rec['seed']==peer['seed'] and 4096<=peer['resets']<=rec['total_draws']
        assert x['copies']==peer['copies'][i] and x['potential']==peer['potential'][i]
        assert x['second']['steps']==peer['extra_steps'][i]
    if n==36:
        assert 'time' not in row
        return
    t=row['time']
    for k in ('stem','log','model','parent'):
        assert t[k]==z[k]
    assert t['proof']==row['input'] and len(t['training'])==2 and min(t['training'])>0
    for k in ('learn','collect'):
        assert abs(t[k]-sum(x[k] for x in t['rows']))<.005
    assert len(t['rows'])==4 and [r['end'] for r in t['rows']]==list(range(z['age']-3000,z['age']+1,1000))
    assert t['rows'][-1]['cumulative']==t['seconds'] and abs(t['collect']+t['learn']-t['seconds'])<1.201


def load_pair(root,first,n):
    p=root/'fixedGate80.json'
    g=json.loads(p.read_bytes())
    law=admitted(g)
    pin=digest(p)
    name=f'S{first}U{n}.json'
    x=root/('fixedCompare'+name)
    m=json.loads(x.read_bytes())
    a=json.loads((root/('fixedLedger'+name)).read_bytes())
    assert a['comparison']==digest(x) and a['tasks']==TASKS
    assert a['bands']==list(map(list,AGES)) and a['maturity']==350 and a['split_margin']==342
    assert list(a['arms'])==list(TAGS)
    for v in (a,m):
        assert (v['first'],v['updates'],v['gate'],v['law'])==(first,n,pin,g['selected'])
    u=m['comparison']
    assert [r['seed'] for r in u]==[first,first+1]
    assert len(m['arms'])==len(m['inputs'])==2
    reports=[]
    for i,tag in enumerate(TAGS):
        row=a['arms'][tag]
        stem='Renew'+tag.capitalize()+name[:-5]
        assert m['arms'][i]==stem and row['code']==m['code']
        path=root/(stem+'.json')
        assert digest(path)==row['input']==m['inputs'][i]
        z=json.loads(path.read_bytes())
        assert z['stem']==stem and z['fixed_gate']==pin and z['fixed_law']==g['law']
        assert z['fit']==g['fit'] and len(z['buffers'])==4
        assert all(z['reference'][k]==law[k] for k in ('table','ratio'))
        verify(row,z,u,first,n,i)
        reports.append(z)
    assert all(reports[0][k]==reports[1][k] for k in ('sim','code','bank','initial','center','rule','ticks'))
    if first==74:
        assert reports[0]['initial_lr']==reports[1]['initial_lr']
    shared=[]
    for j,peer in enumerate(u):
        assert peer['resets']==min(z['ranks'][j]['total_draws'] for z in reports)
        assert peer['resets']<=peer['generated'] and peer['generated']%65536==0
        left,right=[z['actions'][j] for z in reports]
        for field in ('before','after','actions'):
            assert sum(a1==a2 for a1,a2 in zip(left[field],right[field],strict=True))==peer['shared_actions'][field]
        assert all(len(left[field])==len(right[field])==32 for field in ('before','after','actions'))
        shared.append([peer['shared_actions'][k] for k in ('before','after','actions')]+
                      [int(left['actions'][0]==right['actions'][0])])
    a['shared']=shared
    a['matched']=[v['resets'] for v in u]
    return a


def cohort(root,first):
    p,z=[load_pair(root,first,n) for n in (36,4000)]
    for key in ('law','first','gate'):
        assert p[key]==z[key]
    for name in TAGS:
        left,right=p['arms'][name],z['arms'][name]
        assert left['start']==right['start'] and left['code']==right['code']
        assert left['input']!=right['input']
    z['short_shared']=p['shared']
    return z


def combine_legs(rows):
    out={}
    for k in TAGS:
        entries=[z['arms'][k] for z in rows]
        totals=combine([t['total'] for t in entries])
        o=combine([t['opportunities'] for t in entries])
        counts=binary.total([binary.total(t['tasks']) for t in entries])
        time=[t['time'] for t in entries]
        assert totals['total_steps']==len(rows)*1048576000
        out[k]=dict(total=totals,opportunities=o,mature=binary.finish(counts),
                    tasks=[combine(v) for v in zip(*(t['by_task'] for t in entries),strict=True)],
                    seconds=sum(max(t['training']) for t in time),card_hours=sum(sum(t['training']) for t in time)/3600)
    return out


def check_transition(before,after):
    assert before['first']==74 and after['first']==76
    assert before['gate']==after['gate'] and before['law']==after['law']
    for tag in TAGS:
        m=before['arms'][tag]['model']
        arm=after['arms'][tag]
        assert isinstance(m,dict) and isinstance(m['sha'],str)
        assert len(m['sha'])==64 and int(m['sha'],16)>=0
        assert m['sha']==arm['start']
        assert m['optimizer_steps']==1520020 and arm['model']['optimizer_steps']==1600020


def verify_replay(record):
    item=record['refresh'][0]
    assert item['sha']=='49ed1c106b88b182fc73a2843a43ed850506af7b973be6fe16598350e959e34d'
    assert item['fit']['current']=='b6e61371dced0c6601637ab6e103b71990b58e025e6afa26e5869aa37acad214'
    assert item['fit']['at']==64000 and item['tv']==0.
    assert record['refresh'][1]['fit']['previous']==item['fit']['current']


def show(root,first):
    assert first in (74,76)
    rows=[cohort(root,f) for f in range(74,first+1,2)]
    assert len({z['gate'] for z in rows})==1
    if len(rows)==2:
        check_transition(*rows)
    summary=combine_legs(rows)
    steps=summary[TAGS[0]]['total']['total_steps']
    def difference(key,s):
        b,a=[summary[k][key][s] for k in TAGS]
        return a-b
    delta=summary[TAGS[1]]['seconds']/summary[TAGS[0]]['seconds']-1
    fork=summary[TAGS[1]]['total']
    print('# 开局表固定时，分裂如何改变训练样本')
    print()
    print(f"从 72,000 到 {76000 if first==74 else 80000:,} 轮，两组用同一张{TABLE[rows[0]['law']]}，各跑 {steps:,} 步。"
          f"**分裂组实用 {fork['selected']:,} 份副本，消耗 {fork['steps']/steps:.3%} 的步数。** "
          f"相比不分裂，失败路径数变化 {difference('total','raw'):+,}，至少有一路失败的开局数变化 {difference('total','roots'):+,}。"
          f"按各段较慢进程计，训练用时变化 {delta:+.2%}。")
    print()
    print('两组均保留熵奖励和风险重拟合。每次重拟合时核对开局抽样表不变。'
          '下表的训练步数包含所有副本，排除每段先跑的 36 轮检查。')
    if first==76:
        record=json.loads((root/'RenewFixedplainS76U4000.json').read_bytes())
        verify_replay(record)
        print()
        print('不分裂组第 78,000 轮的风险模型，训练后首次 CPU 复算没有逐位重现拟合摘要。'
              '在新进程中用原数据、相同代码和参数复算通过，风险文件摘要以 49ed1c10 开头，模型参数摘要以 b6e61371 开头。'
              '这里没有记录首次分歧的具体字段，无法断定成因。风险刷新只作记录，'
              '两组在各次刷新前后实际使用的开局表完全相同。[以往的复算对照](REFRESH_REPEAT_CN.md)')
    print()
    print('## 抽样记录和耗时')
    print()
    print('|阶段终点|组别|抽取总数|末步后重置|让给副本|实际行动的开局|副本步数|越过首段的副本步数|训练用时（小时）|卡时|')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for r in rows:
        for tag,name in zip(TAGS,LABEL,strict=True):
            z=r['arms'][tag]
            u=z['total']
            t=z['time']['training']
            print(f"|{76000 if r['first']==74 else 80000:,}|{name}|{z['draws']:,}|{z['post_final']:,}|"
                  f"{u['replaced']:,}|{u['acted']:,}|{u['steps']:,}|{u['cross_steps']:,}|{max(t)/3600:.3f}|{sum(t)/3600:.3f}|")
    print()
    matched=sum(sum(r['matched']) for r in rows)
    print(f'逐卡按抽取序号对齐，两组在共同的 {matched:,} 次重置上用到的随机数和开局编号全部一致。'
          '各自的重置时刻和总数可能不同。跨段只计超出分裂所在 32 步采集段的部分。卡时按两进程各自用时求和，不含测试和排队。')
    print()
    print('### 首轮动作随机数与执行动作')
    print()
    print('首段两组来自同一模型。第二段若已开始，则分别沿用上一段各自的模型。每次对齐首轮 32 步，比较采样前后的随机状态和实际动作的整批摘要。初始状态和随机数相同，仍可能在首次分裂前出现轨迹差异。')
    print()
    print('|起点（千轮）|记录|种子|采样前相同|采样后相同|动作相同|第 1 步动作相同|')
    print('|---:|---|---:|---:|---:|---:|---|')
    for r in rows:
        for tag,k in [('短测','short_shared'),('正式','shared')]:
            for j,(a,b,c,same) in enumerate(r[k]):
                print(f"|{72 if r['first']==74 else 76}|{tag}|{r['first']+j}|{a}|{b}|{c}|{'是' if same else '否'}|")
    print()
    print('## 借道和复制')
    print()
    print('|组别|检查次数|名额上限合计|年龄或已分裂限制|空道不足|分数非正|合格名额|实际副本|无合格名额的次数|合格满额次数|未复制次数|复制满额次数|')
    print('|---'+'|---:'*11+'|')
    for tag,name in zip(TAGS,LABEL,strict=True):
        q=summary[tag]['opportunities']
        fields=['checks','nominal','limited_by_age_or_history','limited_by_space','vetoes','possible','actual',
                'possible_empty','possible_full','actual_empty','actual_full']
        print(f'|{name}|'+'|'.join(f'{q[k]:,}' for k in fields)+'|')
    print()
    print('两组每 8 步都打分，局龄 8–128 步可选，合格名额受 40 份和一半空道限制。'
          '不分裂组只记录机会，下一次仍可能选到同一开局。分裂组每个原开局最多复制一次，两个分支分别取原权重的一半。')
    print()
    print('## 失败记录')
    print()
    print('|任务|组别|实际行动的开局|副本|副本步数|自然失败路径|涉及失败的开局|同一开局额外失败|安全失败路径|')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|')
    for j,task in enumerate([*TASKS,'合计']):
        for tag,name in zip(TAGS,LABEL,strict=True):
            q=summary[tag]
            z=q['tasks'][j] if j<5 else q['total']
            print(f'|{task}|{name}|'+'|'.join(f'{z[k]:,}' for k in ('acted','selected','steps','raw','roots','extra','safety'))+'|')
    print()
    print('这里以实际抽取的一局为单位。同一库槽被重复抽中按多次开局计。到训练结束仍未终止的路径不记失败。')
    print()
    print('## 留足 350 步的开局')
    print()
    print('|组别|完整开局|其中分裂|一成一败|均失败|失败路径|用开局权重还原的失败率|')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for tag,name in zip(TAGS,LABEL,strict=True):
        b=summary[tag]['mature']
        print(f'|{name}|'+'|'.join(f'{b[k]:,}' for k in ('roots','split','opposite','both','raw'))+f"|{b['plain']['mean']:.4%}|")
    print()
    print('逐段排除最后 349 步才出生的开局。失败率用开局目标概率除以实际抽样概率加权，分裂后对两路取平均，再除以完整开局数。'
          '这是策略不断更新时的训练统计，五库成功率和加速判据单独计算。')
    print()
    print('[试验设计](FIXED_SPLIT_CN.md) · [抽样对照](fixed_compare.py) · [训练统计](fixed_ledger.py)')
    for z in rows:
        print()
        f=z['first']
        print(f"第 {1 if f==74 else 2} 段的[短测](fixedLedgerS{f}U36.json)、[正式记录](fixedLedgerS{f}U4000.json)和[逐卡对齐](fixedCompareS{f}U4000.json)。")


if __name__=='__main__':
    show(Path(sys.argv[1]),int(sys.argv[2]))
