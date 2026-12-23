"""Re-read the proposal exposures and the common reference cohort for the comparison table."""
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import sys

from global_diversity import NAMES, TASKS


def verify(root):
    def read(file,h=None):
        raw=(root/file).read_bytes()
        if h:
            assert sha256(raw).hexdigest()==h
        return json.loads(raw)
    d=read('uniformTransfer63.json')
    arms=list(NAMES)[1:]
    assert d['size']==262144 and d['budget']==5000 and d['control']=='flatplain'
    assert list(d['sources'])==['flatplain',*arms[:-1]] and d['tasks']==TASKS
    assert d['fields']==['failure','safety','timeout'] and list(d['windows'])==[str(i) for i in range(55,60)]
    for m,h in d['sources'].items():
        source=read(f'Search{m.capitalize()}S66U5000.json',h)
        assert source['start']==d['parent'] and source['updates']==5000 and not source['solver_faults']
    ref=read('cohort635000flatplain.json',d['cohort'])
    assert ref['source']==d['sources']['flatplain']
    def close(x,y):
        assert isclose(x,y,abs_tol=1.e-10,rel_tol=1.e-10)
    for win,original in zip(d['windows'].values(),ref['windows'],strict=True):
        raw=original['resolved']
        assert raw['starts']==win['starts']+win['discarded']
        assert (raw['first_birth'],raw['last_birth'])==(win['first'],win['last'])
        assert [sum(g) for g in win['by_task']]==[win['starts'],win['unsafe'],win['timeout']]
        assert list(win['methods'])==arms
        begins=win['first']
        n=skip=0
        for t in win['periods']:
            assert t['first']==begins<=t['last']
            begins=t['last']+1
            assert sorted(t['versions'])==sorted(arms)
            assert [v['seed'] for v in t['ranks']]==[66,67]
            for v in t['ranks']:
                assert v['begin']>=v['prior'] or v['begin']==v['end']
                assert 0<=v['begin']<=v['end'] and 0<=v['dropped']<=v['begin']
                n+=v['end']-v['begin']
                skip+=v['dropped']
        assert (n,skip,begins)==(win['starts'],win['discarded'],win['last']+1)
        base=win['methods']['flatplain']
        for m,v in win['methods'].items():
            assert v['details'][0]==base['details'][0]
            for i,idx in enumerate(((1,2),(1,),(2,))):
                def at(row,j):
                    return sum(row['details'][j][k] for k in idx)
                close(v['expected'][i],at(v,3)/v['details'][3][0])
                close(v['relative_second'][i],at(v,4)/at(base,4))
                for j,t in enumerate(('top1','top10'),1):
                    close(v[t][i],at(v,j)/at(v,0))
                    if m=='flatplain':
                        close(v[t][i],.01 if j==1 else .10)
                assert 0<=v['top1'][i]<=v['top10'][i]<=1
            close(v['expected'][0],sum(v['expected'][1:]))
        close(base['expected'][0],(win['unsafe']+win['timeout'])/n)
    return d


def render(root):
    d=verify(root)
    labels=dict(NAMES,pooltree='固定风险（两组相同）')
    last=d['windows']['59']
    print('# 在均匀 PPO 的同一批开局上比较风险排序\n')
    print(f'最后一千轮共使用 {last["starts"]:,} 次开局，安全失败 {last["unsafe"]:,} 次，'
          f'纯超时 {last["timeout"]:,} 次。每张表只决定如何给这批开局打权重，'
          '成败始终取自同一条均匀 PPO 训练。固定风险两条使用同一张初态表，只列一次。\n')
    print('全库按实际开局概率从高到低排。用五任务等权、任务内槽均匀的目标分布取前 1% 或 10%，'
          '边界同分的槽按相同比例计入。三列覆盖率的分母分别为全部失败、安全失败和纯超时的目标权重之和。'
          '均匀组全槽同分，因此各列都应等于截取比例。\n')
    for cut in (1,10):
        print(f'## 最后一千轮的前 {cut}%\n')
        print('| 开局表来源 | 失败覆盖 | 安全失败覆盖 | 纯超时覆盖 |')
        print('|---|---:|---:|---:|')
        for m,v in last['methods'].items():
            print(f'| {labels[m]} | '+' | '.join(f'{x:.2%}' for x in v['top'+str(cut)])+' |')
        print()
    print('## 按各张表抽取时预计遇到的失败比例\n')
    print('保持均匀 PPO 的策略变化和开局时刻，逐次用抽样概率与均匀概率之比给开局加权。'
          '这是按开局计的估计，忽略改变抽样后策略、时长和分裂可能发生的变化。\n')
    print('| 开局表来源 | 至 55,000 | 至 56,000 | 至 57,000 | 至 58,000 | 至 59,000 | 末段安全失败 | 末段纯超时 | 末段相对二阶矩 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for m,v in last['methods'].items():
        rate=[w['methods'][m]['expected'][0] for w in d['windows'].values()]
        print(f'| {labels[m]} | '+' | '.join(f'{x:.3%}' for x in [*rate,*v['expected'][1:]])+
              f' | {v["relative_second"][0]:.3f} |')
    print('\n令均匀概率为 $u=1/N$，该次使用的开局表为 $q$，五任务等权目标为 $p$，失败指示为 $F$。'
          '预计失败比例按 $\\sum(q/u)F\\,/\\,\\sum(q/u)$ 估计。'
          '相对二阶矩用 $\\sum p^2 F/(u q)$ 除以 $\\sum p^2 F/u^2$ 计算。'
          '它只比较用重要性权重估计失败率时的二阶矩，值越小越有利。'
          '它不能衡量 PPO 梯度的方差，也不用于推断策略成功率。\n')
    print('## 用了哪些开局\n')
    print('| 截至轮次 | 开局时刻范围 | 重置序号重叠剔除 | 保留开局 | 安全失败 | 纯超时 |')
    print('|---:|---:|---:|---:|---:|---:|')
    for age,w in d['windows'].items():
        print(f'| {int(age)*1000:,} | {w["first"]:,}–{w["last"]:,} | {w["discarded"]:,} | '
              f'{w["starts"]:,} | {w["unsafe"]:,} | {w["timeout"]:,} |')
    print('\n每段一千轮，按开局时刻归组，留足 350 步。更新当步仍查旧表。各条训练在同一卡号上使用相同的重置随机数流。'
          '每个时刻只保留序号尚未被生成这些表的任一训练消耗的均匀开局。'
          '各组使用同一个训练库，可能见过同一初态的其他执行，且仿真随机性并非完全独立。'
          '分裂标识仅表示开局表来自哪条训练，这里没有给均匀 PPO 复制分支。'
          '本诊断不读取评测成绩，不改变训练或选型。\n')
    print('[来源与分时明细](uniformTransfer63.json) · [计算](uniform_transfer.py) · [同分与时序测试](test_uniform_transfer.py) · [任务比例和任务内排序的贡献](UNIFORM_FACTOR_CN.md) · [同仿真步数的估计](UNIFORM_BUDGET_CN.md)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
