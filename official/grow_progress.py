"""Reconcile the two post-58k training curves with the checkpoint and bank manifests."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from fixed_five import verify, STAMP, TASKS
from global_progress import records, signed, effect

ARMS=('plain','tree')
LABEL={'plain':'不分裂','tree':'加分裂'}
TASK_NAMES=('大齿轮','16 mm 插销','12 mm 插销','8 mm 插杆','RJ45')
assert TASKS==('gear_mesh_large','peg_insert_16mm','peg_insert_12mm','rod_insert_8mm','rj45')


def here(root,name):
    return json.loads((root/name).read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def paired(d):
    """Cross-check every paired statistic against independent totals and five bank cells."""
    rows=verify(d)
    assert d['manifest']==STAMP and d['bootstrap']==5000 and d['machine']=='original'
    assert set(d['order'])==set(d['training'])==set(d['counts'])
    for name in d['order']:
        a,c,t=[d[k][name] for k in ('totals','counts','training')]
        assert t['sha']==a['sha'] and t['age']==int(name[-2:])*1000
        assert c['clean']==a['success']==sum(a['by_task'])
        assert c['safety']==sum(a['safety']) and c['timeout']==sum(a['timeout'])
        assert c['clean']+c['safety']+c['timeout']==102400
        assert 0<=c['by100']<=c['by200']<=c['by350']<=c['clean']
    for p in d['pairs'].values():
        b,a=p['reference'],p['candidate']
        u=p['outcomes']['clean']
        s=p['slots']
        assert s['total']==37530==s['improved']+s['worse']+s['equal'] and s['net']==u['net']
        assert sum(p['transition'][0][1:])==u['lost']
        assert p['transition'][1][0]+p['transition'][2][0]==u['won']
        for field,r in p['outcomes'].items():
            assert r['net']==sum(r['by_task'])==sum(r['by_bank'])==r['won']-r['lost']
            assert r['net']==d['counts'][a][field]-d['counts'][b][field]
            effect(r)
            if field=='by100':
                continue
            key='by_task' if field=='clean' else field
            assert [x-y for x,y in zip(d['totals'][a][key],d['totals'][b][key],strict=True)]==r['by_task']
            assert [sum(v['models'][a][key])-sum(v['models'][b][key]) for v in d['records']]==r['by_bank']
    return rows


def anchor(root,d,age,names):
    filename=f'global{age}both.json' if age<60 else f'grow{age}.json'
    file=root/filename
    previous=here(root,filename)
    assert (d.get('anchors') or d.get('checks'))[str(age)]==digest(file)
    same(d,previous,names)
    if age<60:
        for m in names:
            assert d['counts'][m]==previous['counts'][m[:-2]]


def same(d,ref,names):
    assert verify(d)==verify(ref)
    for m in names:
        for key in ('training','totals'):
            assert d[key][m]==ref[key][m]
        for x,y in zip(d['records'],ref['records'],strict=True):
            for key in ('models','logs'):
                assert x[key][m]==y[key][m]


def timeline(root,last=65):
    assert 59<=last<=65
    old={age:d for age,_,d in records(root,59)}
    suite=verify(old[58])
    prev={}
    models={v['sha'] for doc in old.values() for v in doc['totals'].values()}
    table={}
    for age in range(59,last+1):
        d=here(root,f'grow{age}.json')
        assert d['at']==age*1000 and paired(d)==suite
        for when in (58,59):
            anchor(root,d,when,[f'flow{arm}{when}' for arm in ARMS])
        keys=[f'grow{s}{age}' for s in ARMS]
        want={keys[1]+'_minus_'+keys[0]}
        if age==65:
            anchor(root,d,64,['growplain64','growtree64'])
            for s in ARMS:
                assert d['counts']['grow'+s+'64']==table[64]['counts']['grow'+s+'64']
        else:
            assert len(d['order'])==6
        for s,name in zip(ARMS,keys,strict=True):
            branch=d['training'][name]
            assert branch['sha'] not in models
            models.add(branch['sha'])
            assert branch['parent']==old[58]['training'][f'flow{s}58']['sha']
            assert branch['method']=='grow'+s and branch['age']==age*1000
            assert branch['entropy_on']==1000*(min(age,64)-58)
            assert branch['entropy_off']==1000*int(age==65)
            assert sum(r[0] for r in branch['training'])==262144000*(age-58)
            assert [r['at'] for r in branch['changes']]==[32000*(k-58) for k in (60,62,64) if k<=age]
            if s in prev:
                for key in ('pilot','parent','first','initial','method'):
                    assert prev[s][key]==branch[key]
                assert branch['changes'][:len(prev[s]['changes'])]==prev[s]['changes']
            prev[s]=branch
            refs=[f'flow{s}58',f'flow{s}59']+([f'grow{s}64'] if age==65 else [])
            want.update(name+'_minus_'+r for r in refs)
        assert set(d['pairs'])==want and all(k==v['candidate']+'_minus_'+v['reference'] for k,v in d['pairs'].items())
        assert [x[0] for x in prev['plain']['first']]==[x[0] for x in prev['tree']['first']]
        assert prev['plain']['initial']!=prev['tree']['initial']
        table[age]=d
    return old,table


def unfold(old,new):
    counts={54:{s:old[55]['counts']['adaptive54'] for s in ARMS}}
    split={}
    for k in range(55,59):
        counts[k]={s:old[k]['counts']['flow'+s] for s in ARMS}
        split[k]=old[k]['pairs']['flowtree_minus_flowplain']['outcomes']['clean']
    for age,d in new.items():
        counts[age]={s:d['counts'][f'grow{s}{age}'] for s in ARMS}
        split[age]=d['pairs'][f'growtree{age}_minus_growplain{age}']['outcomes']['clean']
    for k,row in split.items():
        assert row['net']==counts[k]['tree']['clean']-counts[k]['plain']['clean']
    return counts,split,{s:old[59]['counts']['flow'+s] for s in ARMS}


def speed_table(rows):
    print('| 训练阶段 | 分组 | 成功率 | 成功局 | 安全失败 | 纯超时 | 百步内完成 |')
    print('|---|---|---:|---:|---:|---:|---:|')
    for label,method,v in rows:
        print(f"| {label} | {method} | {v['clean']/1024:.3f}% | " + ' | '.join(
            f'{v[k]:,}' for k in ('clean','safety','timeout','by100'))+' |')


def contrast(rows):
    print('| 比较 | 败转胜 | 胜转败 | 净增 | 成功率差与 95% 区间 | 安全失败变化 | 纯超时变化 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for name,p in rows:
        o=p['outcomes']
        c=o['clean']
        print(f"| {name} | {c['won']:,} | {c['lost']:,} | {signed(c['net'])} | {effect(c)} |"
              f" {signed(o['safety']['net'])} | {signed(o['timeout']['net'])} |")


def tasks(rows):
    print('| 比较 | '+' | '.join(TASK_NAMES)+' | 合计 |')
    print('|---|'+'---:|'*6)
    for label,p in rows:
        a=p['outcomes']['clean']
        print('| '+label+' | '+' | '.join(signed(x) for x in (*a['by_task'],a['net']))+' |')


def render(root,last):
    old,new=timeline(root,last)
    data,split,early=unfold(old,new)
    final=new[last]
    p=final['pairs']
    name=lambda s:f'grow{s}{last}'
    key=lambda s,k:p[name(s)+'_minus_'+('flow' if k<60 else 'grow')+s+str(k)]
    net=lambda s,k:signed(key(s,k)['outcomes']['clean']['net'])
    print('# 从 58,000 轮继续开熵训练的两条曲线\n')
    state='关熵收尾' if last==65 else '开熵'
    print(f"延长组已测至第 {last},000 轮（{state}）。**不分裂 {data[last]['plain']['clean']/1024:.3f}%，"
          f"加分裂 {data[last]['tree']['clean']/1024:.3f}%**。加分裂减不分裂为 {signed(split[last]['net'])} 局，"
          f"差值及配对 95% 区间为 {effect(split[last])} 个百分点。")
    if last==65:
        print(f"\n对比原来第 59,000 轮的收尾成绩，延长组不分裂和加分裂分别相差 {net('plain',59)}、{net('tree',59)} 局。"
              f"各自最后 1,000 轮关熵前后相差 {net('plain',64)}、{net('tree',64)} 局。")
    else:
        print(f"\n相对各自第 58,000 轮，不分裂和加分裂分别相差 {net('plain',58)}、{net('tree',58)} 局。"
              '延长组在完成第 64,000 轮后才关熵，最后训练 1,000 轮。')
    print('\n![两条延长曲线、原来关熵的两个终点和分裂相对不分裂的差值](growCurve65.png)\n')
    print('两条线从官方 54,000 轮训练到各自的 58,000 轮，同样按全库首帧风险重采初态。'
          '加分裂组还会在训练时从各任务一起选择途中状态，分配约 2% 的副本名额。'
          '在 58,000 轮保留各自的策略、优化器、第二次更新的风险模型和抽样表，重启仿真。'
          '延长线继续用 0.006 的熵系数，在 60,000、62,000、64,000 轮结束时更新风险模型。'
          '原来第 59,000 轮已连续关熵 1,000 轮，单独列出。[预定日程和起点](GROW_CN.md)\n')
    print('## 同一轮次的两种训练方法\n')
    print('每个模型使用相同五张表，共 102,400 局，每项任务 20,480 局。只用该策略本身，随机动作、0.9 倍限幅、15 秒。'
          '两种训练在同一训练轮次消耗相同仿真步数。每行给出加分裂减不分裂的差值，后三列单位为局。\n')
    print('| 轮次 | 不分裂 | 加分裂 | 差值与 95% 区间，百分点 | 成功 | 安全失败 | 纯超时 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    def row(title,b,c):
        a,d=b['plain'],b['tree']
        print(f"| {title} | {a['clean']/1024:.3f}% | {d['clean']/1024:.3f}% | {effect(c) if c else '共同起点'} | "
              +' | '.join(signed(d[j]-a[j]) for j in ('clean','safety','timeout'))+' |')
    for age,v in data.items():
        if age==59:
            row('59,000 原收尾',early,old[59]['pairs']['flowtree_minus_flowplain']['outcomes']['clean'])
        row(f"{age},000"+(' 延长' if age>=59 else ''),v,split.get(age))
    print('\n## 对比不同收尾时间\n')
    print('差值为左边减右边。前两列计同一局在两次评测中由失败变成功、由成功变失败的次数。'
          '安全失败和纯超时减少时记负数。区间单位为百分点。\n')
    pairs=[]
    for k,title in [(58,'起点 58,000'),(59,'原收尾 59,000')]+([(64,'关熵前 64,000')] if last==65 else []):
        for s in ARMS:
            pairs.append((f'{LABEL[s]}延长 {last},000 − {title}',key(s,k)))
    pairs.append((f'延长 {last},000 加分裂 − 不分裂',p[name('tree')+'_minus_'+name('plain')]))
    contrast(pairs)
    print('\n### 分任务的净增成功局数\n')
    tasks(pairs)
    print('\n## 各检查点的结局和完成速度\n')
    rows=[]
    for age in range(58,last+1):
        if age==59:
            rows.extend(('59,000 原收尾',LABEL[s],early[s]) for s in ARMS)
        rows.extend((f'{age},000'+(' 延长' if age>=59 else ''),LABEL[s],data[age][s]) for s in ARMS)
    speed_table(rows)
    print('\n## 解释范围\n')
    print('五张表反复用于开发。区间按 37,530 个初态槽配对重抽 5,000 次，逐项计算，未对多次查看校正。'
          '每条曲线只训练一次，区间无法衡量训练波动。延长版和原版有仿真重启、训练预算、风险更新次数的差别。'
          '第 59,000 轮的两种收尾日程也同时改变了重启与熵设置。'
          '单独的[直接关熵对照](COOLDOWN_CN.md)用相同起点和重启条件检查第一千轮的差异。'
          '延长组不参与[原七种方法的筛选](REPLICATION_CN.md)。\n')
    print('[原曲线](GLOBAL_EVAL_CN.md) · '+' · '.join(f'[{i},000](grow{i}.json)' for i in new)
          +' · [逐局配对](grow_suite.py) · [制表](grow_progress.py) · [绘图](grow_curve.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]),int(sys.argv[2]))
