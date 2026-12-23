"""Compare identical training draws and actual outcomes of completed fork families."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from global_diversity import NAMES,TASKS,TITLES

RULES={'pooltree':('poolplain',5000),'flowtree':('flowplain',2000),
       'histtree':('histplain',100),'histlight':('histplain',100)}


def read(directory,name):
    path=directory/name
    raw=path.read_bytes()
    return json.loads(raw),sha256(raw).hexdigest()


def row(d):
    q=d['failed_mass']
    assert len(q)==4 and sum(q[:3])==d['mixed'] and q[3]==d['all_failed']
    assert sum(q)+d['success']==d['total']
    assert d['total']<=d['extra']==3*d['total']-2*d['first_two']+d['repeated']
    assert 0<=d['two_failure_types']<=sum(q)<=d['failed_paths']<=4*sum(q)
    return d


def audit(folder,name):
    base,initial=RULES[name]
    e,_=read(folder,f'equalDraw63{name}.json')
    s,_=read(folder,f'siblings635000{name}.json')
    assert e['tasks']==s['tasks']==TASKS and e['method']==s['method']==name
    assert e['initial']==initial and e['control']==base
    assert s['updates']==5000 and s['last_birth']==159650
    for m,h in zip([base,name],e['training'],strict=True):
        a,ha=read(folder,'Search'+m.capitalize()+'S66U5000.json')
        assert ha==h and not a['solver_faults'] and a['updates']==5000
    assert s['source']==ha
    c,h=read(folder,f'cohort635000{name}.json')
    assert s['cohort']==h and c['source']==ha and c['method']==name
    z=row(s['totals'])
    assert c['resolved']['starts']==s['complete_starts']
    assert c['resolved']['roots']==z['roots_unsplit']+z['mixed']+z['all_failed']
    assert c['resolved']['paths']==z['roots_unsplit']+z['failed_paths']
    tab=s['by_task']
    for field,seq in tab.items():
        if field=='failed_mass':
            assert [sum(v) for v in seq]==z[field]
        else:
            assert len(seq)==5 and sum(seq)==z[field]
    for j in range(5):
        cell=row({k:([v[j] for v in arr] if k=='failed_mass' else arr[j]) for k,arr in tab.items()})
        assert cell['roots_unsplit']+cell['mixed']+cell['all_failed']==c['resolved']['by_root'][j]
    expected=[100] if initial==100 else list(range(1000,initial+1,1000))
    assert [r['updates'] for r in e['series']]==expected
    for r in e['series']:
        assert r['last_eligible']==r['updates']*32-350
        for arm in ('control','tree'):
            rr=r[arm]
            assert len(rr['last_birth'])==len(r['limits'])==2 and max(rr['last_birth'])<=r['last_eligible']
            same,actual=rr['equal'],rr['actual']
            assert same['starts']==sum(r['limits'])<=actual['starts']
            for v in (same,actual):
                assert sum(v['by_slot'])==v['slots']<=v['roots']==sum(v['by_root'])
                assert v['paths']==v['roots']+v['extra'] and 0<v['root_ess']<=v['roots']+.001
            assert same['slots']<=actual['slots']
    return s,e


def render(folder,n):
    assert n in (1,2,4)
    reports={k:audit(folder,k) for k in list(RULES)[:n]}
    print('# 同一开局的分支有多少走向了不同结局\n')
    print('每条训练从官方 54,000 轮走到 59,000 轮。以下只统计训练记录。'
          '一次实际重置算一个开局，同一初态可以被重复抽到。只统计留足 350 步时限的开局，'
          '这样可以从失败记录还原成功分支。\n')
    print('| 方案 | 分裂开局 | 全部成功 | 既有成功又有失败 | 全部失败 | 至少一路失败时，成败都有的比例 |')
    print('|---|---:|---:|---:|---:|---:|')
    for k,(s,_) in reports.items():
        t=s['totals']
        print(f'| {NAMES[k]} | {t["total"]:,} | '+' | '.join(
              f'{t[f]:,}（{t[f]/t["total"]:.2%}）' for f in ['success','mixed','all_failed'])+
              f' | {t["mixed"]/(t["mixed"]+t["all_failed"]):.2%} |')
    print('\n“成败都有”按一次开局计，不能解读为救回了一次原本会失败的尝试。'
          '最后一列只看出现过失败的分裂开局，分母比前三列小。\n')
    print('## 从分裂记录还原全部开局\n')
    print('以分裂时刻减去局龄找回出生时刻。一次开局只有首次分裂前的分支权重为 1。'
          '权重为 1/2 的再分裂只增加路径，不增加开局。淘汰抽签只在尚未分裂的路径中进行。'
          '已分裂的后代不会被淘汰，分成两路或四路后，所有末端权重之和仍为 1。'
          '失败记录中先去掉开局抽样校正，再按同一进程和原始重置编号合计失败权重。'
          '若和为 0，说明所有后代成功。若为 1，所有后代失败。其余三档均出现了两种结局。\n')
    print('| 方案 | 首次分两支 | 首次分四支 | 后续再分 | 失败权重 ¼ | ½ | ¾ | 1 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for k,(s,_) in reports.items():
        t=s['totals']
        print('| '+NAMES[k]+' | '+' | '.join(f'{x:,}' for x in
              [t['first_two'],t['total']-t['first_two'],t['repeated'],*t['failed_mass']])+' |')
    print('\n## 按任务看分裂后的结局\n')
    print('每行只用该任务的分裂开局作分母。分支数和被选状态不同，不能用这个比例判断在哪一项任务上分裂提高了成功率。\n')
    print('| 方案 | 任务 | 分裂开局 | 首次分四支占比 | 再分次数 | 成败都有 | 全部失败 |')
    print('|---|---|---:|---:|---:|---:|---:|')
    for k,(s,_) in reports.items():
        t=s['by_task']
        for j,v in enumerate(t['total']):
            print(f'| {NAMES[k]} | {TITLES[j]} | {v:,} | {1-t["first_two"][j]/v:.2%} | '
                  f'{t["repeated"][j]:,} | {t["mixed"][j]/v:.2%} | {t["all_failed"][j]/v:.2%} |')
    print('\n## 抽到完全相同的初态时，哪些槽出现过失败\n')
    print('只比较两条训练仍在使用同一张概率表的时期。每个进程取两边均有完整时限的前若干次重置，'
          '逐个核对抽样随机数和槽号。固定版可比满 5,000 轮，更新版只比首次更新前 2,000 轮。'
          '每行从共同起点累计，两个进程的抽取数相加。'+('历史版在第 100 轮首次改表。' if n==4 else '')+'\n')
    print('| 分裂方案 | 续训轮数 | 相同抽取次数 | 不分裂失败槽 | 分裂失败槽 | 相同抽取次数下的差 | 相同仿真步数下的差 | 不分裂开局 ESS | 分裂开局 ESS |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for k,(_,e) in reports.items():
        for v in e['series']:
            a,b=(v[m]['equal'] for m in ['control','tree'])
            diff=v['tree']['actual']['slots']-v['control']['actual']['slots']
            print(f'| {NAMES[k]} | {v["updates"]:,} | {a["starts"]:,} | {a["slots"]:,} | {b["slots"]:,} | '
                  f'{b["slots"]-a["slots"]:+,} | {diff:+,} | {a["root_ess"]:,.0f} | {b["root_ess"]:,.0f} |')
    print('\n差值均为分裂减去对应的不分裂组。“相同仿真步数下的差”保留同等仿真步数下两臂各自实际抽到的完整开局。'
          '最后两列先按开局合并失败路径的校正权重，再计算有效样本量（ESS），仅刻画权重集中程度。'
          '抽取次序相同也可能对应不同训练时刻、动作和策略，差距不能单独归因于分裂。\n')
    print('[分支核验](global_siblings.py) · [等抽取核验](global_equal_draws.py) · [全程失败数](GLOBAL_DIVERSITY_CN.md)\n')
    for k in reports:
        print(f'- {NAMES[k]}的[分支记录](siblings635000{k}.json)和[相同抽取记录](equalDraw63{k}.json)')


if __name__=='__main__':
    render(Path(sys.argv[1]),int(sys.argv[2]))
