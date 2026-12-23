"""Paired development contrasts within the eight-GPU host. No selection rules."""
import json
from pathlib import Path
import sys

import torch

from development_pairs import estimate,panels
from fixed_five import STAMP,TASKS,SEEDS
from five_development import ARCHIVE,ORDERS
from state_risk import digest
from historical_split import actual,table

ROOT=Path(__file__).parent
WAVES={m:w for w,arms in ORDERS.items() if w!=11 for m in arms}
WAVES.update({m:w for w,(m,_) in ARCHIVE.items()})
WAVES['ordinary']=9
# A pair means a-b, four entries mean (a-b)-(c-d).
SECTIONS={
    '环境分裂与保留路径':[
        ('softtime','producttime'),('softtime','latehazard'),('softtime','long'),
        ('softtime','broad'),('producttime','broad'),
        ('retainbroad','broad'),('retainmean','mean'),
        ('protect','broad'),('protectret','retainbroad'),('protectret','protect'),
        ('protectret','protect','retainbroad','broad')],
    '分裂间隔与每次名额':[
        ('pulse','broad'),('sparse','narrow'),
        ('pulse','mean'),('sparse','mean'),('broad','mean'),('narrow','mean')],
    '开局历史、先验和分档':[
        ('latehazard','hazards'),('latehazard','bandtotal'),('bandtotal','bytask'),
        ('long','history'),('weaklong','long'),('celllong','long'),
        ('weaklong','celllong'),('weaklong','bandlong'),
        ('weaklong','softtime'),('bandlong','softtime'),
        ('bandlong','bandtotal'),('bandlong','long'),('bandvar','bandlong'),
        ('bandlong','bandtotal','long','history')],
    '改变抽样强度和时机':[
        ('bandfloor','bandtotal'),('bandlimit','bandfloor'),
        ('bandfront','bandback'),('bandfront','bandlight'),('bandback','bandlight'),
        ('bandlight','bandtotal'),('bandheavy','bandtotal')],
    '任务间与任务内的配额':[
        ('nested','bandtotal'),('nested','bytask'),('halftask','nested'),
        ('tasklight','bytask'),('taskheavy','bytask'),('halftask','tasklight'),
        ('halftask','bandtotal'),('nested','bandtotal','bytask','ordinary'),
        ('halftask','bandtotal','tasklight','ordinary'),
        ('nested','halftask','bytask','tasklight')],
    '同步重置的分层抽样':[
        ('strata','ordinary'),('stratarisk','history'),('stratarisk','strata','history','ordinary'),
        ('bandstrata','bandtotal'),('taskstrata','bytask')],
    '较晚出现的安全失败':[
        ('latelight','latehazard'),('lateheavy','latehazard'),
        ('afterone','latehazard'),('aftersixteen','latehazard'),
        ('laterecent','latehazard'),('latelong','latehazard'),
        ('latetask','latehazard'),('lateband','latehazard'),
        ('latetask','latehazard','bytask','ordinary'),
        ('lateband','latehazard','bandtotal','history')],
}


def report(w):
    return ROOT/(f'retrospective{w}.json' if w in ARCHIVE else f'develop{w}.json')


def formula(available):
    waves={9:[]}
    spec={}
    for section in SECTIONS.values():
        for names in section:
            assert len(names) in (2,4) and len(set(names))==len(names)
            if not all(WAVES[k] in available for k in names):
                continue
            for m in names:
                if m!='ordinary':
                    items=waves.setdefault(WAVES[m],[])
                    if m not in items:
                        items.append(m)
            label='__'.join(names)
            assert label not in spec
            spec[label]=dict(zip(names,[1,-1,-1,1][:len(names)],strict=True))
    return waves,spec


def build(root):
    available={w for w in set(WAVES.values()) if report(w).is_file()}
    waves,spec=formula(available)
    data,slots,hashes=panels(root,waves)
    assert {w:digest(report(w)) for w in waves}==hashes
    split=actual(root)
    for m,v in split.items():
        p=report(WAVES[m])
        if p.exists():
            t=json.loads(p.read_bytes())['training'][m]
            assert t==dict(sha=v['model'],log=v['log'],training=v['record'])
    effects=estimate(data,slots,spec)
    for label,terms in spec.items():
        v=effects[label]
        assert v['net']==sum(v['by_task'])==sum(v['by_bank'])
        assert v['net']==sum(k*int(data[m].sum()) for m,k in terms.items())
        if len(terms)==2:
            assert v['net']==v['won']-v['lost']
    return dict(manifest=STAMP,tasks=list(TASKS),seeds=list(SEEDS),trials=slots.size,
                reports=hashes,descriptive_only=True,comparisons=effects,split_counts=split)


def render(d):
    assert d['manifest']==STAMP and d['descriptive_only'] and d['trials']==102400
    out=['# 同一批开局上直接比较两种方法','',
         '每种方法只训练一次，共用八卡机上的起点、训练种子和 102,400 个测试局次。'
         '下面的差值由同一局的结果相减，再按任务和表对初态槽做 5,000 次配对重抽。'
         '第 11 组在另一台机器上训练，因此不纳入这张表。','',
         '正数表示前一个方法多成功。含括号的行比较两次相减的结果，例如 '
         '“(nested − bandtotal) − (bytask − ordinary)”衡量有、无任务内分档时，改变任务份额的增益相差多少。'
         '同一种抽样规则也会因训练经过不同而看到不同的历史。','',
         '这些是探索性比较，部分方法在看到早期评测之后才设计。区间未校正多重比较，也没有包含重新训练的波动。'
         '历史模型仅用于诊断，排名仍以[同机普通 PPO 为基准](DEVELOPMENT_CN.md)。','']
    seen=set()
    for title,group in SECTIONS.items():
        selected=[v for v in group if '__'.join(v) in d['comparisons']]
        if not selected:
            continue
        out+=['## '+title,'']
        if title=='分裂间隔与每次名额':
            out+=table(d['split_counts'])
        out+=['| 方法之差 | 净增成功局数 | 差值和 95% 区间（百分点） | 五项任务的净增局数 |',
              '|---|---:|---:|---|']
        for terms in selected:
            key='__'.join(terms)
            seen.add(key)
            r=d['comparisons'][key]
            assert r['coefficients']==dict(zip(terms,[1,-1,-1,1][:len(terms)],strict=True))
            desc=' − '.join(terms)
            if len(terms)==4:
                desc=f'({terms[0]} − {terms[1]}) − ({terms[2]} − {terms[3]})'
            a,b=r['macro']['interval']
            by='、'.join(f'{x:+d}' for x in r['by_task'])
            out.append(f"| {desc} | {r['net']:+d} | {r['macro']['pp']:+.3f} [{a:+.3f}, {b:+.3f}] | {by} |")
        out.append('')
    assert seen==set(d['comparisons'])
    out+=['任务依次为大齿轮、16 毫米销、12 毫米销、8 毫米圆销和 RJ45。','',
          '[全部对比及分库结果](methodPairs53.json) · [比较代码](method_pairs.py) · [重抽方法](development_pairs.py)','']
    return '\n'.join(out)


if __name__=='__main__':
    torch.set_num_threads(1)
    if len(sys.argv)==2:
        print(json.dumps(build(Path(sys.argv[1])),indent=2,allow_nan=False))
    else:
        assert len(sys.argv)==1
        print(render(json.loads((ROOT/'methodPairs53.json').read_bytes())),end='')
