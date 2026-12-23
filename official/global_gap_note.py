"""Keep reset-based estimates, raw terminal paths, and a frozen policy evaluation separate."""
import json
from hashlib import sha256
from pathlib import Path
import sys

from global_diversity import NAMES,TASKS,TITLES


def decompose(row):
    """Return both paths through the task-share and within-task standardization."""
    cells=row['task']
    n=cells['starts']
    raw=cells['estimated_raw_by_task']
    uniform=cells['estimated_target_by_task']
    assert len(n)==len(raw)==len(uniform)==5 and min(n)>0
    total=sum(n)
    assert total==row['resets']
    def mix(v):
        return sum(x*y for x,y in zip(n,v,strict=True))/total
    start=mix(raw)
    task_first=sum(raw)/5
    within_first=mix(uniform)
    target=sum(uniform)/5
    assert abs(start-row['sampled'])<1.e-10 and abs(target-row['target_macro'])<1.e-10
    # Positive entries mean a lower failure rate after standardization.
    return task_first,start-task_first,task_first-target,within_first-target,start-within_first


def load(folder,n):
    assert n in (4,8)
    report=folder/('global59both.json' if n==4 else 'catalog59.json')
    data=json.loads(report.read_bytes())
    assert data['closed_endpoint'] and data['at']==59000 and data['tasks']==TASKS
    values={}
    for k in list(NAMES)[:n]:
        grant=folder/f'gap63u5000{k}.json'
        cohort=(folder/f'cohort635000{k}.json').read_bytes()
        raw=json.loads(cohort)
        r=json.loads(grant.read_bytes())
        assert r['training']==raw['source'] and r['cohort']==sha256(cohort).hexdigest()
        assert r['updates']==5000 and r['method']==raw['method']==k and r['tasks']==TASKS
        windows=r['windows']
        target=windows['latest']
        assert target['last']==159650 and target['first']==156451
        assert target['resets']==sum(target['task']['starts'])
        assert abs(target['target_macro']-target['safety_macro']-target['timeout_macro'])<1.e-10
        assert all(abs(sum(w['task']['estimated_target_by_task'])/5-w['target_macro'])<1.e-10 for w in windows.values())
        assert windows['full']['resets']==raw['resolved']['starts']
        assert windows['full']['failed_paths']==raw['resolved']['paths']
        if k.endswith('plain'):
            assert target['branch_failures']==target['failed_paths']
        model=data['totals'][k+'59']
        assert sum(model['by_task'])==data['counts'][k]['clean']==model['success']
        assert model['success']+sum(model['safety'])+sum(model['timeout'])==102400
        values[k]=(target,windows,model)
    return values


def render(folder,n):
    values=load(folder,n)
    print('# 在相同训练开局上估计抽样造成的差距\n')
    print('从两卡训练记录中取第 156,451 到 159,650 步出生的开局，共 3,200 个开局时刻，'
          '逐一留足 350 步。每次重置贡献一个开局。分裂分支沿用原开局，按实际分支权重合并。'
          '下表统一列失败率，数值越低越好。\n')
    print('| 方案 | 完整开局 | 按训练开局 | 改按目标分布估计 | 其中安全失败 | 其中纯超时 | 59,000 轮五库实测 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for k,(row,_,v) in values.items():
        z=[row[m] for m in ('sampled','target_macro','safety_macro','timeout_macro')]
        z.append(1-v['success']/102400)
        print(f'| {NAMES[k]} | {row["resets"]:,} | '+' | '.join(f'{x:.3%}' for x in z)+' |')
    print('\n设某次开局的失败分支权重之和为 $F_i$。无分裂时它就是失败标记，'
          '分成四支后每支贡献 1/4，分成两支后每支贡献 1/2。'
          '低风险组中被淘汰的路径贡献零，保留者的原权重乘 4/3。'
          '“按训练开局”取所有开局的 $F_i$ 均值。它保留了训练实际抽到的难例比例，'
          '分裂组也以开局作分母，不将副本当成另一次重置。')
    print(r'令 $p_i$ 为目标概率、$q_i$ 为这一开局当时的抽样概率，$w_i=p_i/q_i$。'
          r'每个任务用 $\sum_i w_iF_i/\sum_i w_i$ 估计该任务在均匀初态下的失败率，再将五项等权平均。'
          '实际记录中的概率切换时刻已逐一核对，边界步新生的开局仍属于前一版。')
    print('\n重加权只改变已有回合如何计数。它没有在均匀分布下重训策略。'
          '训练期间策略仍在更新，使用 14 秒时限且不限幅。评测另用固定的五张表、冻结模型、15 秒时限和 0.9 倍动作限幅。'
          '训练估计与五库的剩余差异可能同时来自这些因素。\n')
    print('## 多抽难任务和多抽任务内难例各占多少\n')
    print('先把五项任务改为各占 20%，保留各自抽到的开局，再校正任务内的初态。'
          '前两列差值逐项记录这两个步骤带来的失败率降幅。最后两列先校正任务内初态，'
          '再改任务占比。每种顺序下两列之和都等于训练开局失败率减去目标分布估计值。'
          '单位为百分点，负值表示失败率上升。\n')
    print('| 方案 | 仅改任务占比后的失败率 | 先改任务 | 再改任务内 | 先改任务内 | 再改任务 |')
    print('|---|---:|---:|---:|---:|---:|')
    for k,(row,_,_) in values.items():
        equal,between,within,between_last,within_first=decompose(row)
        print(f'| {NAMES[k]} | {equal:.3%} | '+' | '.join(f'{100*x:+.3f}' for x in
              (between,within,within_first,between_last))+' |')
    print('\n改动顺序会影响两项各自的数值。两种顺序都只使用同一批训练开局的记录，'
          '不能解释更换抽样方法后重新训练的因果效果，也没有把五库成绩放进分解。\n')
    print('## 训练末段按任务还原的失败率\n')
    print('| 方案 | '+' | '.join(TITLES)+' |')
    print('|---|---:|---:|---:|---:|---:|')
    for k,(row,_,_) in values.items():
        print('| '+NAMES[k]+' | '+' | '.join(f'{x:.3%}' for x in row['task']['estimated_target_by_task'])+' |')
    print('\n## 训练期间按五任务等权估计的失败率\n')
    print('按开局时间分段，仅计本段内有完整时限的开局。不同于上表的末 3,200 步窗口，下表每段为一千轮训练。\n')
    print('| 方案 | 54–55 千轮 | 55–56 千轮 | 56–57 千轮 | 57–58 千轮 | 58–59 千轮 |')
    print('|---|---:|---:|---:|---:|---:|')
    for k,(_,w,_) in values.items():
        print('| '+NAMES[k]+' | '+' | '.join(f'{w[str(i)]["target_macro"]:.3%}' for i in range(55,60))+' |')
    print('\n[分支和开局权重](global_reweight.py) · [边界测试](test_global_reweight.py) · '
          '[按仿真步计的失败数](GLOBAL_DIVERSITY_CN.md) · [训练显示值为何不同](TRAIN_GAP_CN.md)\n')
    print(' · '.join(f'[{NAMES[k]}](gap63u5000{k}.json)' for k in values))


if __name__=='__main__':
    render(Path(sys.argv[1]),int(sys.argv[2]))
