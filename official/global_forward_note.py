"""Concise forward-only risk diagnostics. The episode outcomes all come from flowplain."""
from hashlib import sha256
import json
import math
from pathlib import Path
import sys


TITLES=('大齿轮','16 mm 销','12 mm 销','8 mm 杆','RJ45')
TASKS=('gear_mesh_large','peg_insert_16mm','peg_insert_12mm','rod_insert_8mm','rj45')
TYPES={'pre-existing':'原始','flowplain':'只重采','flowtree':'分裂'}
ENDS=(64000,128000,160000)


def label(row):
    source=TYPES[row['fit']]
    if row['at']:
        source=f"{54000+row['at']//32:,} {source}"
    return source+('（执行）' if row['used_for_draws'] else '')


def check(row,j,ref):
    lo=ENDS[j-1]+1 if j else 0
    assert (row['first'],row['last'],row['end'])==(lo,ENDS[j]-350,ENDS[j])
    assert row['complete']==sum(row['counts']) and 0<row['distinct']<=min(262144,row['complete'])
    assert 0<row['ess']<=row['complete']+.001
    success,safe,timeout=row['weighted']
    failure=safe+timeout
    assert min(success,safe,timeout)>0
    assert len(row['models'])==2*j+1
    expected=[(0,'pre-existing')]+[(t,k) for t in ENDS[:j] for k in ('flowplain','flowtree')]
    assert [(r['at'],r['fit']) for r in row['models']]==expected
    active=[r for r in row['models'] if r['used_for_draws']]
    assert len(active)==1
    assert (active[0]['at'],active[0]['fit'])==((ENDS[j-1],'flowplain') if j else (0,'pre-existing'))
    for r in row['models']:
        assert r['at']<lo or r['at']==0
        assert (r['classifier'],r['model'])==ref[r['at'],r['fit']]
        d=r['weighted']
        assert math.isclose(d['observed'],failure/(failure+success),rel_tol=1.e-9)
        assert 0<=d['predicted']<=1 and 0<=d['brier']<=1
        assert tuple(d['by_task'])==TASKS
        assert math.isclose(sum(a['global_top1_captured'] for a in d['by_task'].values()),
                            d['top']['0.01']['coverage'],abs_tol=1.e-10)
        for q in ('0.01','0.1'):
            top=d['top'][q]
            assert math.isclose(top['target'],float(q),abs_tol=1.e-10)
            assert math.isclose(top['coverage'],(top['safety']+top['timeout'])/failure,abs_tol=1.e-10)
            assert 0<=top['safety']<=safe and 0<=top['timeout']<=timeout
        assert d['top']['0.01']['coverage']<=d['top']['0.1']['coverage']


def render(folder):
    name='SearchFlowplainS66U5000'
    data=json.loads((folder/'forward63.json').read_bytes())
    audit=(folder/(name+'.json')).read_bytes()
    info=json.loads(audit)
    assert data['arm']==info['stem']==name and data['audit']==sha256(audit).hexdigest()
    assert data['parent']==info['start'] and data['reference']==info['reference']['sha']
    assert data['ranks']==[{k:a[k] for k in ('seed','record','coverage')} for a in info['ranks']]
    ranks=json.loads((folder/'rank63u5000r2.json').read_bytes())
    ref={(m.get('at',0),m['fit']):(m['classifier'],m['model']) for m in ranks['models']}
    assert len(ref)==5 and len(data['periods'])==3
    for j,row in enumerate(data['periods']):
        check(row,j,ref)
    print('# 更新后的风险模型能否找出后续失败\n')
    print('用更新风险但不分裂的训练记录，比较已经拟合好的分类器。按训练进度对齐，只用截至各段起点的分类器，'
          '在同一批后续开局上比较。标有“执行”的模型实际决定该段开局概率。'
          '分裂组完成相同轮数的实际时间稍晚，它的分类器只做离线打分。开局可能来自训练时见过的初态，不能据此推断对全新初态的效果。\n')
    print('五个任务共用一张风险排名表，按五任务等权、任务内均匀的目标质量划定前 1% 和前 10%。'
          '每局按开局时的目标概率除以实际开局概率加权。覆盖率是高风险区捕获的失败权重占全部失败权重的比例。'
          '同一段的不同分类器共用真实结局，跨段还受到策略更新和熵设置变化的影响。\n')
    print('| 后续训练段 | 完整开局 | 涉及槽数 | 实测失败 | 分类器 | 平均预测 | Brier | 前 1% 覆盖 | 前 10% 覆盖 |')
    print('|---|---:|---:|---:|---|---:|---:|---:|---:|')
    for row in data['periods']:
        span=f"{54+row['first']//32000}–{54+row['end']//32000} 千轮"
        for model in row['models']:
            d=model['weighted']
            print(f"| {span} | {row['complete']:,} | {row['distinct']:,} | {d['observed']:.3%} | {label(model)} | "
                  f"{d['predicted']:.3%} | {d['brier']:.6f} | {d['top']['0.01']['coverage']:.3%} | "
                  f"{d['top']['0.1']['coverage']:.3%} |")
    print('\nBrier 是预测失败概率与 0/1 失败标签的加权均方误差，越小越好。'
          '第二、三段从换表后第一步开始。所有阶段都在末尾留足 350 步，'
          '以免慢局尚未结束就被计为成功。最后一段已关闭熵奖励。\n')
    print('## 每一段内，分别看安全失败和纯超时\n')
    print('每列分母为本段相应类型的全部加权失败。两次更新之间不合并，同一段各行使用完全相同的结果。\n')
    print('| 后续训练段 | 分类器 | 前 1% 安全失败 | 前 1% 纯超时 | 前 10% 安全失败 | 前 10% 纯超时 |')
    print('|---|---|---:|---:|---:|---:|')
    for row in data['periods']:
        span=f"{54+row['first']//32000}–{54+row['end']//32000} 千轮"
        _,s,t=row['weighted']
        for model in row['models']:
            top=model['weighted']['top']
            values=[top[q][k]/z for q in ('0.01','0.1') for k,z in (('safety',s),('timeout',t))]
            print('| '+span+' | '+label(model)+' | '+' | '.join(f'{v:.3%}' for v in values)+' |')
    print()
    print('## 最后一千轮，全库风险前 1% 捕获了哪些失败\n')
    print('前两列分别以全库安全失败和全库纯超时为分母。后五列以全部失败为分母，相加得到总覆盖率。\n')
    print('| 分类器 | 安全失败覆盖 | 纯超时覆盖 | '+' | '.join(TITLES)+' |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    latest=data['periods'][-1]
    _,s,t=latest['weighted']
    for model in latest['models']:
        d=model['weighted']
        z=d['top']['0.01']
        by=[x['global_top1_captured'] for x in d['by_task'].values()]
        print('| '+label(model)+' | '+' | '.join(f'{x:.3%}' for x in [z['safety']/s,z['timeout']/t,*by])+' |')
    print('\n[逐开局复算](global_forward.py) · [统计结果](forward63.json) · '
          '[近期留出和回看](GLOBAL_REFRESH_CN.md) · [固定五库策略表现](GLOBAL_EVAL_CN.md)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
