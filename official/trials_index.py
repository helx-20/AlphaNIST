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
    11:('capStudy','confirmCap53'), 12:('tiltStudy','confirmTilt53')}
LABEL={
    'split':'定期分裂，保留原支回报','mean':'定期分裂，回报取均值','history':'按近期失败重抽初态',
    'score':'逐步分裂，名额 1/2','quarter':'逐步分裂，名额 1/4','mass':'降低重复优先级，名额 1/2',
    'thin':'降低重复优先级，名额 1/4','rms':'按优势均方根抽样','pulse':'每 4 步分裂',
    'sparse':'每 16 步分裂','narrow':'风险前 0.5%','broad':'风险前 2%',
    'mild':'历史抽样占 25%','strong':'历史抽样占 75%','recent':'半衰期 100 次更新',
    'long':'半衰期 900 次更新','blendlow':'历史 25% 加分裂 1/4','blendhigh':'历史 50% 加分裂 1/4',
    'widelow':'历史 25% 加分裂 1/2','widehigh':'历史 50% 加分裂 1/2',
    'cellvar':'初态类型先验和方差','cell':'初态类型先验','variance':'按失败方差抽样',
    'softcost':'降低耗步影响','bandweak':'风险分档，先验 8 局','band':'风险分档，先验 32 局',
    'bandfirm':'风险分档，先验 128 局','bandtotal':'总失败风险分档',
    'jointcost':'跨任务抽样，除以耗步平方根','jointsoft':'跨任务抽样，除以耗步四次方根',
    'jointfail':'跨任务抽样，忽略耗步','bytask':'只改任务配额','exceptplug':'只分非 RJ45',
    'lowplug':'RJ45 名额降到 1/8','onlyplug':'只分 RJ45','eighth':'全任务名额 1/8',
    'hazards':'只按安全失败','delays':'只按超时','afterfive':'第 5 步后失败',
    'latehazard':'第 5 步后安全失败'}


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
    assert len(banks)==4 and not used.intersection(banks) and study['evaluation']['bank'] not in banks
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


def run(root=ROOT):
    used=set()
    screens=[]
    checks=[]
    passed=0
    for w,(name,key) in STUDIES.items():
        if not (root/(name+'.json')).is_file():
            assert not (root/(key+'.json')).exists()
            continue
        z,sha=read(root,name)
        assert z['selection_only']
        models=z['evaluation']['models']
        control=models['ordinary']['success']
        assert len(z['net'])>0 and control==(20240 if w in (1,2,3,8,11) else 20254)
        nominee=z['nomination']
        best=max(z['net'],key=z['net'].get)
        assert nominee==(best if z['net'][best]>0 else None)
        ready=(root/(key+'.json')).is_file()
        if ready:
            row,ok=verify(root,w,key,z,sha,used)
            checks.append(row)
            passed+=int(ok)
        for m,n in z['net'].items():
            value=models[m]['success']
            assert value-control==n
            status=('已复核' if ready else '待复核') if m==nominee else '未入选'
            screens.append(f'| [{w}]({name}.json) | {LABEL[m]} | {control/20480:.3%} | '
                           f'{value/20480:.3%} | {n:+d} | {status} |')
    return '\n'.join([
        '# AlphaNIST 五任务成功率对照','',
        f'已完成 **{len(screens)} 个候选**的等预算筛选和 **{len(checks)} 个候选**的独立复核，'
        f'其中 **{passed} 个**满足[预先约定的复核条件](SEARCH.md#confirmation)。','',
        '每组都从第 53,000 次更新的同一策略和优化器出发，使用原奖励，熵系数为零。'
        '两卡共 8,192 个环境，续训 1,000 次，共 262,144,000 个环境步。'
        '训练不限幅，测试限幅系数为 0.9，每局 15 秒。'
        '五项任务等权。完成装配且未发生安全失败才算成功。','',
        '## 独立复核','',
        '每行重新训练两对策略，在四个新测试库上每个模型评 81,920 局。'
        '两对各自都须多成功至少一局，平均增益的配对 95% 区间下限也须大于零。'
        '区间按初态槽配对抽样，仅覆盖测试抽样波动。两对训练不足以精确估计换种子的波动，多次尝试也会增加偶然通过的机会。','',
        '| 方法及记录 | 普通 PPO | 方法 | 两对各净增成功局数 | 平均增益及区间（百分点） | 判定及预设方案 |',
        '|---|---:|---:|---:|---:|---|',*checks,'',
        '## 筛选记录','',
        '每个候选使用同一批 20,480 局开发测试，与同一台机器上的普通 PPO 比较。'
        '每组仅选有正增益的第一名，平局按表中顺序决定。'
        '不同机器上即使种子相同也会出现差异。这里的净增局数只用于筛选。'
        '第 1–3、8、11 组用原机，其他组用八卡机上的一对显卡。'
        '跨机重跑单列在[运行环境核对](parallelStudy.json)，不重复计作候选。','',
        '| 组号及数据 | 方法 | 普通 PPO | 方法 | 净增成功局数 | 筛选结果 |',
        '|---|---|---:|---:|---:|---|',*screens,'',
        '[前期实验](SEARCH_RESULTS.md) · [后续实验](SAMPLING.md) · [首次通过后的复现与第 13 组起的筛选规则](FOLLOWUP.md) · [复算脚本](trials_index.py)',''])


if __name__=='__main__':
    print(run(),end='')
