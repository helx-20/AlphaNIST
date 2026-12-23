"""Build the reader's index from locked choices and their published reports."""
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).parent
STUDIES={
    1:('searchScreen','confirm45'), 2:('historyScreen','confirmHistory45'),
    3:('scoreScreen','confirmScore49'), 4:('variantStudy','confirmVariants52'),
    5:('tuneStudy','confirmTune53'), 6:('memoryStudy','confirmMemory53'),
    7:('blendStudy','confirmBlend53'), 8:('priorStudy','confirmPrior53'),
    9:('bandStudy','confirmBand53'), 10:('mixStudy','confirmMix53'),
    11:('capStudy','confirmCap53'), 12:('tiltStudy','confirmTilt53'),
    13:('timingStudy','confirmTiming53'),
    14:('retainStudy','confirmRetain53'),
    15:('protectStudy','confirmProtect53'),
    16:('strataStudy','confirmStrata53'),
    17:('strengthStudy','confirmStrength53')}
LABEL={
    'split':'定期分裂，保留原支回报','mean':'定期分裂，回报取均值','history':'开局抽样，半衰期 300 次更新',
    'score':'逐步分裂，名额 1/2','quarter':'逐步分裂，名额 1/4','mass':'降低重复优先级，名额 1/2',
    'thin':'降低重复优先级，名额 1/4','rms':'按优势均方根抽样','pulse':'每 4 步分裂',
    'sparse':'每 16 步分裂','narrow':'风险前 0.5%','broad':'每 8 步分裂，风险前 2%',
    'mild':'历史抽样占 25%','strong':'历史抽样占 75%','recent':'半衰期 100 次更新',
    'long':'开局抽样，半衰期 900 次更新','blendlow':'历史 25% 加分裂 1/4','blendhigh':'历史 50% 加分裂 1/4',
    'widelow':'历史 25% 加分裂 1/2','widehigh':'历史 50% 加分裂 1/2',
    'cellvar':'初态类型先验和方差','cell':'初态类型先验','variance':'按失败方差抽样',
    'softcost':'降低耗步影响','bandweak':'风险分档，先验 8 局','band':'风险分档，先验 32 局',
    'bandfirm':'风险分档，先验 128 局','bandtotal':'总失败风险分档',
    'jointcost':'跨任务抽样，除以耗步平方根','jointsoft':'跨任务抽样，除以耗步四次方根',
    'jointfail':'跨任务抽样，忽略耗步','bytask':'只改任务配额','exceptplug':'只分非 RJ45',
    'lowplug':'RJ45 名额降到 1/8','onlyplug':'只分 RJ45','eighth':'全任务名额 1/8',
    'hazards':'只按安全失败','delays':'只按超时','afterfive':'第 5 步后失败',
    'latehazard':'第 5 步后安全失败',
    'softtime':'近期风险分数加保底',
    'producttime':'近期风险分数',
    'retainbroad':'前 2% 分裂，修正保留路径的回报',
    'retainmean':'前 1% 分裂，修正保留路径的回报',
    'protect':'低端按总风险排序',
    'protectret':'低端按总风险排序并修正回报',
    'strata':'按任务和类型均匀分层',
    'stratarisk':'按历史风险分层',
    'weaklong':'长记忆，8 局先验',
    'celllong':'长记忆，同类型先验与方差分数',
    'bandlong':'总风险分档，半衰期 900 次更新','bandvar':'总风险分档，半衰期 900 次更新并按方差抽样',
    'bandfloor':'总风险档按比例分配，保底半倍','bandlimit':'总风险档按比例分配，半倍至四倍',
    'bandfront':'总风险档，额外抽样从 50% 降至 0','bandback':'总风险档，额外抽样从 0 升至 50%',
    'bandlight':'总风险档，额外抽样固定 25%','bandheavy':'总风险档，额外抽样固定 75%',
    'nested':'任务间开方＋任务内总风险分档','halftask':'任务倾斜减半＋任务内总风险分档',
    'tasklight':'仅改任务配额，混合 25%','taskheavy':'仅改任务配额，混合 75%',
    'bandstrata':'总风险分档，同步重置分层','taskstrata':'任务配额，同步重置分层',
    'latelight':'第 5 步后安全失败，混合 25%','lateheavy':'第 5 步后安全失败，混合 75%',
    'afterone':'第 1 步后安全失败','aftersixteen':'第 16 步后安全失败',
    'laterecent':'第 5 步后安全失败，半衰期 100 轮','latelong':'第 5 步后安全失败，半衰期 900 轮',
    'latetask':'任务配额＋任务内第 5 步后安全失败','lateband':'总风险分档＋第 5 步后安全失败'}


def read(root,key):
    raw=(root/(key+'.json')).read_bytes()
    return json.loads(raw),hashlib.sha256(raw).hexdigest()


def verify(root,w,key,study,sha,used):
    proof,_=read(root,key)
    lock={1:'choice45',2:'choiceHistory45',3:'choiceScore49'}.get(w,'choiceWave'+str(w))
    plan,digest=read(root,lock)
    assert plan==proof['plan'] and proof['lock']==digest
    assert plan['wave']==w and plan['screen']==sha and plan['method']==study['nomination']
    assert plan['entropy']==0 and plan['updates']==1000 and plan['control']=='ordinary'
    assert plan['first_seeds']==[66+4*w,68+4*w]
    runs=proof['training']
    data=proof['result']
    assert len(proof['evaluations'])==4 and data['trials_per_model']==81920
    assert [v['seed'] for v in proof['evaluations']]==plan['evaluation_seeds']
    banks={r['bank'] for r in proof['evaluations']}
    dev={r['bank'] for r in study['evaluations']} if 'evaluations' in study else {study['evaluation']['bank']}
    assert len(banks)==4 and not used.intersection(banks) and not banks.intersection(dev)
    assert plan['evaluation_seeds']==[2450000+w*1000+i*100 for i in range(4)]
    used.update(banks)
    success={}
    for i,k in enumerate(('c1','c2','m1','m2')):
        t=runs[k]
        assert t['start']==plan['start'] and t['updates']==1000 and t['total']['steps']==262144000
        assert t['name']==('ordinary' if i<2 else plan['method'])
        assert t['solver_faults']==0 and t['entropy']==0
        s=plan['first_seeds'][i%2]
        assert [z['seed'] for z in t['ranks']]==[s,s+1]
        records=[v['models'][k] for v in proof['evaluations']]
        for row in records:
            assert row['sha']==t['model']['sha'] and len(row['by_task'])==5
            assert row['success']==sum(row['by_task'])==20480-sum(row['safety'])-sum(row['timeout'])
        success[k]=sum(z['success'] for z in records)
        assert success[k]==data['models'][k]['success']
    net=[success['m'+j]-success['c'+j] for j in ('1','2')]
    assert net==data['net_success']
    u=sum(success['c'+j] for j in ('1','2'))/163840
    v=sum(success['m'+j] for j in ('1','2'))/163840
    diff=(v-u)*100
    macro=data['contrasts']['pooled']['macro']
    assert abs(diff-macro['pp'])<1.e-9
    lo,hi=macro['interval']
    ok=min(net)>0 and lo>0
    assert data['passed']==ok
    return (f"| [{LABEL[plan['method']]}]({key}.json) | {u:.3%} | {v:.3%} | "
            f"{net[0]:+,}、{net[1]:+,} | {diff:+.3f} [{lo:+.3f}, {hi:+.3f}] | "
            f"[{'通过' if ok else '未通过'}]({lock}.json) |"),ok


def published_trials(root,w,z):
    """Recount the eight matched development cells from the four opened tables."""
    if w<13:
        models=z['evaluation']['models']
        ordinary=models['ordinary']['success']
        assert ordinary==(20240 if w in (1,2,3,8,11) else 20254)
        return ordinary,20480,{k:models[k]['success'] for k in z['net']}
    from paired_development import validate
    from paired_jobs import resolve,validate_host
    base,baseline=read(root,'confirmVariants52')
    assert z['baseline']==baseline and z['wave']==w
    cfg=resolve(w)
    validate_host(z,cfg)
    validate(z,base,cfg['order'])
    assert tuple(z['net'])==tuple(cfg['order'])
    return z['control'],163840,{k:z['counts'][k]['success'] for k in z['order']}


def additional(root,first,used):
    """Keep the extra repeat separate from the primary test."""
    if not (root/'choiceWave30.json').exists():
        assert not (root/'confirmRepeat53.json').exists()
        return []
    assert first is not None
    primary,sha=read(root,STUDIES[first][1])
    assert primary['result']['passed'] is True
    plan,_=read(root,'choiceWave30')
    assert plan['wave']==30 and plan['screen']==sha and plan['repeat_of']==first
    assert plan['primary_lock']==primary['lock']
    assert all(plan[k]==primary['plan'][k] for k in ('method','control','start','updates','entropy'))
    assert plan['completed'][-1]['sha']==sha and plan['completed'][-1]['wave']==first
    assert sum(r['passed'] for r in plan['completed'])==1 and plan['completed'][-1]['passed']
    head=['## 首次通过后的额外检验','',
          f"单独复现第 {first} 组的[首次通过结果]({STUDIES[first][1]}.json)，"
          "两轮分开判断，不合并局数。"]
    if not (root/'confirmRepeat53.json').exists():
        return head+['已[锁定方案](choiceWave30.json)，等待新种子结果。','']
    v=dict(nomination=primary['plan']['method'],evaluations=primary['evaluations'])
    row,ok=verify(root,30,'confirmRepeat53',v,sha,used)
    note='新一轮也通过。' if ok else '新一轮未通过，首次增益尚未复现。'
    return head+[note,'',HEADER,SEP,row,'']


HEADER='| 方法及记录 | 普通 PPO | 方法 | 两对各净增成功局数 | 平均增益及区间（百分点） | 判定及预设方案 |'
SEP='|---|---:|---:|---:|---:|---|'


def followup_status(root,first):
    if not (root/'confirmRepeat53.json').is_file():
        return ''
    a,_=read(root,STUDIES[first][1])
    b,_=read(root,'confirmRepeat53')
    assert a['result']['passed'] and b['plan']['repeat_of']==first
    assert a['plan']['method']==b['plan']['method']
    name=LABEL[a['plan']['method']]
    def delta(d):
        v=d['result']['contrasts']['pooled']['macro']
        return f"{v['pp']:+.3f}"
    note=('追加复现也通过。' if b['result']['passed'] else '追加复现未通过，首次增益尚未复现。')
    return (f'第 {first} 组（{name}）首次增益为 {delta(a)} 个百分点，'
            f'原样复现为 {delta(b)} 个百分点。**{note}**')


def family_replication(root,used):
    """Verify the published selection path and display the second replication separately."""
    if not (root/'choiceWave31.json').is_file():
        assert not (root/'confirmSecond53.json').exists()
        return [],''
    p,_=read(root,'choiceWave31')
    stop=p['repeat_of']
    assert p['wave']==31 and 8<=stop<=17
    assert [x['wave'] for x in p['completed']]==list(range(8,stop+1))
    orders=[(x['wave'],x['lock']) for x in p['prior']]
    assert [k for k,_ in orders[:7]]==[3,4,2,5,6,30,7]
    expected=[]
    for row in p['completed']:
        w=row['wave']
        dev,proof=STUDIES[w]
        z,sha=read(root,dev)
        assert row['development_file']==dev+'.json' and row['development']==sha
        assert z['nomination']==row['method']
        if row['method'] is None:
            assert not row['passed'] and w<stop
            continue
        a,sha=read(root,proof)
        assert row['file']==proof+'.json' and row['sha']==sha
        assert row['lock']==a['lock'] and row['net']==a['result']['net_success']
        assert row['interval']==a['result']['contrasts']['pooled']['macro']['interval']
        assert row['passed']==a['result']['passed']==(w==stop)
        expected.append((w,a['lock']))
    assert orders[7:]==expected and expected[-1][0]==stop
    counts=p['counts']
    assert counts==dict(screened=stop-7,tested=len(expected),passed=1,among_possible=10)
    assert p['screen']==sha and p['primary_lock']==a['lock']
    assert all(p[k]==a['plan'][k] for k in ('method','control','start','updates','entropy'))
    assert {p['training_code']}=={t['code'] for t in a['host']['training'].values()}
    head=['## 第 8 至 17 组的额外检验','',
          f"第 {stop} 组是这十组里第一个通过独立复核的候选。"
          f"当时已完成 {counts['screened']} 组筛选，{counts['tested']} 次独立复核。"
          '按[预设顺序](FOLLOWUP.md#one-additional-replication-across-groups-8-through-17)只追加一次。']
    if not (root/'confirmSecond53.json').is_file():
        return head+['已[锁定复现方案](choiceWave31.json)，等待新种子结果。',''],''
    v=dict(nomination=p['method'],evaluations=a['evaluations'])
    table,ok=verify(root,31,'confirmSecond53',v,sha,used)
    repeat,_=read(root,'confirmSecond53')
    assert {p['training_code']}=={t['code'] for t in repeat['host']['training'].values()}
    x=a['result']['contrasts']['pooled']['macro']['pp']
    y=repeat['result']['contrasts']['pooled']['macro']['pp']
    label='追加复现也通过' if ok else '追加复现未通过'
    sentence=f"第 {stop} 组首次通过时为 {x:+.3f} 个百分点，另两对种子为 {y:+.3f} 个百分点，**{label}**。"
    return head+[sentence,'',HEADER,SEP,table,''],sentence


def run(root=ROOT):
    used=set()
    screens=[]
    checks=[]
    passed=0
    first=None
    paired=[]
    current=(root/'ITERATION.md').is_file()
    for w,(name,key) in STUDIES.items():
        if current and w>=9:  # The five-bank protocol superseded single-bank selection.
            continue
        if not (root/(name+'.json')).is_file():
            assert not (root/(key+'.json')).exists()
            continue
        z,sha=read(root,name)
        assert z['selection_only']
        control,denom,totals=published_trials(root,w,z)
        assert len(z['net'])>0
        nominee=z['nomination']
        best=max(z['net'],key=z['net'].get)
        assert nominee==(best if z['net'][best]>0 else None)
        ready=(root/(key+'.json')).is_file()
        if ready:
            row,ok=verify(root,w,key,z,sha,used)
            checks.append(row)
            passed+=int(ok)
            if ok and first is None:
                first=w
        for m,n in z['net'].items():
            value=totals[m]
            assert value-control==n
            status=('已复核' if ready else '待复核') if m==nominee else '未入选'
            table=screens if w<13 else paired
            table.append(f'| [{w}]({name}.json) | {LABEL[m]} | {control/denom:.3%} | '
                         f'{value/denom:.3%} | {n:+d} | {status} |')
    total=len(screens)+len(paired)
    if paired:
        paired=['### 两组训练种子、四个开发库','',
                '第 13 组起复用第 4 组已经评过的四个初态库和普通组模型。'
                '每种方法按两组种子各评 81,920 局，净增局数按 163,840 局合计。'
                '每组只选平均增益为正的第一名进入新种子复核，平局取表内顺序靠前者。','',
                '| 组号及数据 | 方法 | 普通 PPO | 方法 | 净增成功局数 | 筛选结果 |',
                '|---|---|---:|---:|---:|---|',*paired,'']
    repeat=additional(root,first,used)
    again,remark=family_replication(root,used)
    diagnostics=[f'[{label}]({doc})' for doc,label in (
        ('MEMORY_CELLS.md','35 种开局组合'),('DIFFICULTY.md','按起点策略表现拆分'),
        ('DECAY_CN.md','同种子半衰期对照'),('FAMILIAR_CN.md','续训初态表与其他表的差异'))
        if (root/doc).is_file()]
    return '\n'.join([
        '# AlphaNIST 五任务成功率对照','',
        ('前八组' if current else '')+f'已完成 **{total} 个候选**的等预算筛选和 **{len(checks)} 个候选**的独立复核，'
        f'其中 **{passed} 个**满足[预先约定的复核条件](SEARCH.md#confirmation)。'
        +followup_status(root,first)+remark,'',
        '每组都从第 53,000 次更新的同一策略和优化器出发，使用原奖励，熵系数为零。'
        '两卡共 8,192 个环境，续训 1,000 次，共 262,144,000 个环境步。'
        '训练不限幅，测试限幅系数为 0.9，每局 15 秒。'
        '五项任务等权。完成装配且未发生安全失败才算成功。','',
        *(['自第 9 组起采用[五库开发评测](DEVELOPMENT_CN.md)，按[更新后的方案](ITERATION.md)在选定方法后做独立复核。',''] if current else []),
        '## 独立复核','','![各方法独立复核的净增局数与平均成功率变化](trialsOverview.png)','',
        '每行重新训练两对策略，在四个新测试库上每个模型评 81,920 局。'
        '两对各自都须多成功至少一局，平均增益的配对 95% 区间下限也须大于零。'
        '区间按初态槽配对抽样，仅覆盖测试抽样波动。两对训练不足以精确估计换种子的波动，多次尝试也会增加偶然通过的机会。','',
        HEADER,SEP,*checks,'',*repeat,*again,
        *(['[长记忆抽样的公式、更新时点和分任务结果](LONG_MEMORY.md)',''] if repeat else []),
        *([' · '.join(diagnostics),''] if diagnostics else []),
        '## 筛选记录','',
        ('第 1–8 组' if current else '第 1–12 组')+'的每个候选使用同一批 20,480 局开发测试，与同一台机器上的普通 PPO 比较。'
        '每组仅选有正增益的第一名，平局按表中顺序决定。'
        '不同机器上即使种子相同也会出现差异。这里的净增局数只用于筛选。'
        '第 1–3、8 组用原机，其他组用八卡机上的一对显卡。'
        '跨机重跑单列在[运行环境核对](parallelStudy.json)，不重复计作候选。','',
        '| 组号及数据 | 方法 | 普通 PPO | 方法 | 净增成功局数 | 筛选结果 |',
        '|---|---|---:|---:|---:|---|',*screens,'',*paired,
        '[前期实验](SEARCH_RESULTS.md) · [后续实验](SAMPLING.md) · [首次通过后的复现与早期方案](FOLLOWUP.md) · [复算脚本](trials_index.py) · [作图脚本](trials_plot.py)',''])


if __name__=='__main__':
    print(run(),end='')
