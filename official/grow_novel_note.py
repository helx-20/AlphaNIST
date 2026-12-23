"""Check the train-only failure inventory and print the three extensions and matched restarts."""
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

from global_diversity import TITLES,check
from finish_lock import expand,ORIGINS,TRIALS,spec,source

ALL=(*ORIGINS,'flatplain')
NAMES=dict(zip(ALL,('不分裂','加分裂','均匀 PPO'),strict=True))
ABC='ABC'
SIZE=262144
LANES=8192
STEPS=32000*LANES
LABELS=('not_drawn','displaced_only','unfinished','terminated')


def stamp(path):
    return sha256(path.read_bytes()).hexdigest()


def get(folder,file):
    return json.loads((folder/file).read_bytes())


def verify_mask(x):
    assert re.fullmatch('[0-9a-f]{64}',x['sha'])
    assert len(x['by_task'])==5 and min(x['by_task'])>=0
    assert sum(x['by_task'])==x['total']<=SIZE


def measure(v,tree,steps):
    check(v,tree)
    verify_mask(v['novel'])
    assert v['novel']['total']+v['repeated']==v['slots']
    assert 0<=v['from_earlier_only']<=v['novel']['total']
    assert v['last_terminal']+1-v['first_terminal']==steps//LANES
    assert all(x<=y for x,y in zip(v['novel']['by_task'],v['by_slot'],strict=True))
    for k,x in v['per_10k'].items():
        expected=v[k] if k!='novel' else v['novel']['total']
        assert math.isclose(expected*10000/steps,x,rel_tol=1.e-10)


def extension(folder,m,n=7000):
    assert m in ALL and n in (60,7000)
    r=get(folder,f'newSlots65{m}u{n}.json')
    assert (r['method'],r['stem'],r['updates'])==(m,f'Search{m.capitalize()}S68U{n}',n)
    assert r['source']==stamp(folder/(r['stem']+'.json'))
    h=r['history']
    assert h['stem']==f"Search{m.replace('grow','flow').capitalize()}S66U5000"
    assert h['audit']==stamp(folder/(h['stem']+'.json'))
    verify_mask(h['prior'])
    verify_mask(r['end'])
    d=get(folder,r['stem']+'.json')
    assert d['stem']==r['stem'] and d['updates']==n and not d['solver_faults']
    assert r['steps']==n*32*LANES==d['total']['steps']
    full=r['full']
    assert full['paths']==d['total']['failed'] and full['roots']==d['total']['unique_failed_starts']
    assert full['safety']==d['total']['safety'] and full['timeout']==d['total']['timeout']
    tree=m=='growtree'
    measure(full,tree,r['steps'])
    w=r['windows']
    assert len(w)==(7 if n==7000 else 1)
    for i,z in enumerate(w):
        size=STEPS if n==7000 else r['steps']
        measure(z,tree,size)
        assert z['first_terminal']==i*(size//LANES)
        if n==7000:
            assert z['prior']==(h['prior'] if i==0 else w[i-1]['through'])
            verify_mask(z['through'])
            for j in range(5):
                assert z['through']['by_task'][j]==z['prior']['by_task'][j]+z['novel']['by_task'][j]
            if i==6:
                assert z['through']==r['end']
        eligible=z['resolved']
        check(eligible,tree)
        assert eligible['first_birth']==z['first_terminal']+int(i>0)
        assert eligible['last_birth']==z['last_terminal']-349
        assert eligible['paths']<=z['paths'] and eligible['roots']<=z['roots']
    for k in ('paths','safety','timeout'):
        assert full[k]==sum(z[k] for z in w)
    for i,x in enumerate(full['novel']['by_task']):
        assert x==sum(z['novel']['by_task'][i] for z in w)
        assert x+h['prior']['by_task'][i]==r['end']['by_task'][i]
    return r


def valid_overlap(x,common):
    sizes=x['limits']
    assert len(sizes)==3 and min(k for p in sizes for k in p)>0 and all(len(p)==2 for p in sizes)
    if common:
        assert sizes[0]==sizes[1]==sizes[2]
    assert set(x['cells'])=={'A','B','C','AB','AC','BC','ABC'}
    for z in [*x['cells'].values(),x['union']]:
        verify_mask(z)
    for j in range(5):
        assert sum(v['by_task'][j] for v in x['cells'].values())==x['union']['by_task'][j]
    for k,lim in zip(ABC,sizes,strict=True):
        v=x['arms'][k]
        assert sum(lim)==v['draws']==v['ended']+v['displaced_only']+v['pending_only']
        assert 0<=v['failed_roots']<=min(v['ended'],v['failed_paths'])
        assert v['novel']['total']<=v['failed']['total']<=v['failed_roots']
        assert v['failed']['total']<=v['status'][3]
        assert sum(v['status'])==SIZE and min(v['status'])>=0
        if k!='C':
            assert v['displaced_only']==0 and v['failed_roots']==v['failed_paths']
        if common:
            assert v['pending_only']==v['status'][2]==0
        verify_mask(v['failed'])
        verify_mask(v['novel'])
        for j in range(5):
            assert sum(z['by_task'][j] for label,z in x['cells'].items() if k in label)==v['novel']['by_task'][j]
        ex=x['exclusive'][k]
        assert ex['others']==[name for name in ABC if name!=k]
        b=ex['matrix']
        assert len(b)==4 and all(len(r)==4 and min(r)>=0 for r in b)
        assert sum(sum(r) for r in b)==x['cells'][k]['total']
        if common:
            assert not any(b[2]) and not any(row[2] for row in b)
            if k in 'BC':
                assert not any(row[0] for row in b)
            if k=='C':
                assert not any(row[1] for row in b)
    if common:
        assert x['arms']['B']['status'][0]==x['arms']['C']['status'][0]


def trio(folder,m,prev,n=1000):
    assert m in ORIGINS and n in (40,1000)
    v=get(folder,f'newSlots65{m}ABCu{n}.json')
    stamp_file='finishParents65.json'
    e=expand(get(folder,stamp_file))
    assert v['anchor']==stamp(folder/stamp_file) and v['parent']==prev['source']
    assert v['origin']==m and v['updates']==n and v['history']==prev['history']
    assert v['order']==[k for k in TRIALS if source(k)==m] and v['status']==list(LABELS)
    verify_mask(v['inherited'])
    assert v['inherited']==prev['windows'][-1]['prior']==prev['windows'][-2]['through']
    for i,num in enumerate(v['inherited']['by_task']):
        assert num==prev['end']['by_task'][i]-prev['windows'][-1]['novel']['by_task'][i]
    valid_overlap(v['full'],False)
    valid_overlap(v['common'],True)
    streams=get(folder,f'finishStreams65{m}u{n}.json')
    assert streams['source']==m and streams['order']==v['order'] and streams['updates']==n
    for j,key in enumerate(v['order']):
        r=v['reports'][key]
        assert e[key]['audit']==v['parent']
        assert r['stem']==spec(key,n)[0]
        assert r['source']==stamp(folder/(r['stem']+'.json'))==streams['audits'][key]
        z=get(folder,r['stem']+'.json')
        y=z['total']
        assert z['updates']==n and not z['solver_faults'] and z['anchors']==v['anchor']
        assert z['start']==e[key]['actor'] and z['classifier']==e[key]['model']
        assert z['ratio']==e[key]['ratio'] and z['table']==e[key]['table']
        full=v['full']['arms'][ABC[j]]
        small=v['common']['arms'][ABC[j]]
        assert v['full']['limits'][j]==[s['lengths'][j] for s in streams['ranks']]
        assert all(a<=b for a,b in zip(v['common']['limits'][j],v['full']['limits'][j],strict=True))
        assert full['draws']==y['completed']+LANES and full['novel']['total']>=small['novel']['total']
        assert full['displaced_only']==sum(rank['branches']['copies'] if rank['branches'] else 0 for rank in z['ranks'])
        measure(r['summary'],j==2,n*32*LANES)
        for a,b,c in [('paths','failed','failed_paths'),('roots','unique_failed_starts','failed_roots')]:
            assert r['summary'][a]==y[b]==full[c]
        assert r['summary']['novel']==full['novel']
    return v


def intensity(label,v):
    d=v['per_10k']
    print('| '+label+' | '+' | '.join(f'{d[k]:.3f}' for k in ('paths','roots','slots','novel','root_ess','loss_root_ess'))+' |')


def show(d,panels):
    print('# 同样的仿真步数下，有多少失败来自此前没有失败记录的初态？\n')
    print('每条训练从自己的官方 54,000 轮起点开始累计。把 262,144 个初态按全局槽号去重。'
          '下文“新增”指沿该条训练历史、第一次在这个槽上记录到失败。'
          '同一个槽可以先成功很多次，失败也可能来自不同的随机动作。'
          '这是训练端的覆盖统计，不能替代固定五库的成功率比较。\n')
    print('## 58,000 至 65,000 轮的连续训练\n')
    print('| 训练 | 58,000 前已失败槽 | 续训失败路径 | 续训失败开局 | 续训失败槽 | 其中新增 | 65,000 累计 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for m,r in d.items():
        v=r['full']
        print('| '+NAMES[m]+' | '+' | '.join(f'{x:,}' for x in (r['history']['prior']['total'],v['paths'],v['roots'],
                                                 v['slots'],v['novel']['total'],r['end']['total']))+' |')
    print('\n一次重置算一个开局。一个开局可能分出多条路径，同一初态也会多次被抽到。'
          '按终止时间归入各段，开局标识区分训练段和进程。两卡在同一段首次失败的相同槽只算一次。'
          '58,000 轮后重启，原先那条直接关熵到 59,000 轮的记录不进入延训历史。\n')
    print('## 每万仿真步的训练收获\n')
    print('| 训练与轮次 | 失败路径 | 失败开局 | 失败槽 | 新增失败槽 | 开局 ESS | 终止行 ESS |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for m,r in d.items():
        for j,x in enumerate(r['windows']):
            intensity(f'{NAMES[m]}，{58+j}–{59+j} 千',x)
        intensity(f'{NAMES[m]}，全段',r['full'])
    print('\n每一千轮为 262,144,000 步。每段按该段实际仿真步数折算，全段先去重、合并权重再折算。'
          '跨段的分支可能在多段都有失败。同槽重复开局会在每段“失败槽”里重新计数，新增只计第一次。'
          '每个失败开局先合计其所有失败分支的权重，再用权重总和的平方除以各开局权重平方和得到有效样本量（ESS）。'
          '开局 ESS 使用初态校正权重乘分支权重，终止行 ESS 使用 PPO 归一化后的实际损失权重，仍按开局合并。'
          '两项都只反映终止权重的集中程度，未计入轨迹相关性和其他步的梯度。\n')
    print('### 关熵的最后一千轮\n')
    print('| 训练 | 新增失败槽 | 仅由早先开局带来 | '+' | '.join(TITLES)+' |')
    print('|---|'+'---:|'*7)
    for m,r in d.items():
        x=r['windows'][-1]
        v=x['novel']
        print('| '+NAMES[m]+' | '+' | '.join(f'{a:,}' for a in (v['total'],x['from_earlier_only'],*v['by_task']))+' |')
    print('\n按失败终止时刻统计，前一段开局的分支也可能在收尾时才失败。'
          '第二个数字只计没有被本段新开局的失败再次覆盖的新增槽。'
          '各任务列含上述跨段开局。分裂改变了开局数、每个槽被重复访问的次数和策略本身，'
          '两条连续训练的差不能单独归因于分裂。\n')
    for m,v in panels.items():
        show_three(m,v)
    print('## 核验材料\n')
    print('只用训练原件，按开局时实际使用的表复算权重。'
          '逐段另存按开局时刻统计、留足 350 步的结果。'
          '不在这里用未观察到失败的开局推算成功率。\n')
    print('[说明与计算](grow_novel.py) · [反例](test_grow_novel.py) · [延训方案](GROW_CN.md) · [收尾对照](FINISH_CN.md)\n')
    print(' · '.join(f'[{NAMES[m]}](newSlots65{m}u7000.json)' for m in d))
    if panels:
        print('\n'+' · '.join(f'[{NAMES[m]}起点的三组](newSlots65{m}ABCu1000.json)' for m in panels))


def show_three(m,v):
    print(f"## 从{NAMES[m]}的 64,000 轮起点重启\n")
    print(f"三条都继承此起点的 {v['inherited']['total']:,} 个已失败槽。A 全库均匀，B 只改为风险抽样，"
          'C 在同一张风险表上增加跨任务分裂。每条都重启环境，关熵训练一千轮。'
          '这些开局独立于上文的连续收尾，未把另外两组的记录并入自己的历史。\n')
    print('| 每万步 | 失败路径 | 失败开局 | 失败槽 | 新增失败槽 | 开局 ESS | 终止行 ESS |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for k,name in zip(ABC,v['order'],strict=True):
        intensity(k,v['reports'][name]['summary'])
    print('\n| 计数范围 | 组 | 开局 | 至少一路自然结束 | 全部提前淘汰 | 仍待结局 | 失败开局 | 新增失败槽 |')
    print('|---|---|---:|---:|---:|---:|---:|---:|')
    for key,label in [('full','全程'),('common','相同开局数')]:
        for c in ABC:
            x=v[key]['arms'][c]
            print('| '+label+' | '+c+' | '+' | '.join(f'{n:,}' for n in (
                  x['draws'],x['ended'],x['displaced_only'],x['pending_only'],x['failed_roots'],x['novel']['total']))+' |')
    a,b=v['common']['limits'][0]
    print(f'\n全程包括末次重置。相同开局数按两卡分别截取前 {a:,} 和 {b:,} 个开局，每个至少留足 350 步。'
          '这个对照不要求步数相同。B 和 C 截取部分的槽号序列逐项相同，A 使用相同抽签值、不同抽样表。'
          '自然结束包括成功、安全失败和超时。若同一个开局既有结束又有在途路径，优先归入自然结束。'
          '被提前淘汰而没有结局的开局不当作成功。\n')
    print('| 新增槽的归属 | 仅 A | 仅 B | 仅 C | 仅 A、B | 仅 A、C | 仅 B、C | 三组都有 | 至少一组 |')
    print('|---|'+'---:|'*8)
    for key,label in [('full','全程'),('common','相同开局数')]:
        x=v[key]
        print('| '+label+' | '+' | '.join(f"{x['cells'][j]['total']:,}" for j in ('A','B','C','AB','AC','BC','ABC'))
              +f" | {x['union']['total']:,} |")
    print('\n### 只有一组新增失败时，其他组是否抽到过同一初态？\n')
    print('| 范围 | 仅此组失败 | 对照组 | 未抽到 | 只被淘汰 | 尚无完整结局 | 有自然结束、无失败记录 |')
    print('|---|---|---|---:|---:|---:|---:|')
    for key,label in [('full','全程'),('common','相同开局数')]:
        for c in ABC:
            z=v[key]['exclusive'][c]
            cells=z['matrix']
            for peer,counts in zip(z['others'],(cells,zip(*cells,strict=True)),strict=True):
                print('| '+label+' | '+c+' | '+peer+' | '+' | '.join(f'{sum(row):,}' for row in counts)+' |')
    print('\n同一个槽有多次开局时，优先计入有自然结束，其次是仍有开局未结束，然后是全部提前淘汰。'
          '两行对照独立计数，不能相加。完整的双对照交叉计数见摘要。即使 B、C 抽到相同的槽，'
          '后续策略、仿真时刻和随机动作也可能不同。\n')


if __name__=='__main__':
    root=Path(sys.argv[1])
    k,j=map(int,sys.argv[2:4])
    assert k in (2,3) and j in (0,1,2) and len(sys.argv)==4
    items={m:extension(root,m) for m in ALL[:k]}
    sections={m:trio(root,m,items[m]) for m in ORIGINS[:j]}
    show(items,sections)
