"""Rebuild LONG_MEMORY.md using only committed summaries, no GPU or network."""
from pathlib import Path

from trials_index import read, run as index

ROOT = Path(__file__).resolve().parent
ARMS = ('c1','m1','c2','m2')
TASKS = ('大齿轮','16 mm 销','12 mm 销','8 mm 圆销','RJ45')
TAGS = ('随机','已装配','接近装配','拾取','已抓取且接近目标','已抓取','接近抓取')
RULES = ('confirmMemory53','confirmRepeat53')


def signed(x):
    return f'{x:+,}' if x else '0'


def bounds(v):
    return f'{v[0]:+.3f} 至 {v[1]:+.3f}'


def ratio(n,d):
    return f'{100*n/d:.3f}%'


def audit(root,base):
    key = base[7:]
    raw,sha = read(root,base)
    cells,csha = read(root,base+'Cells')
    tags,_ = read(root,'tag'+key)
    tab = tags[base]
    p = raw['plan']
    assert (base,p['wave']) in zip(RULES,[6,30])
    assert p['method']=='long' and p['classifier'] is None
    assert raw['lock']==read(root,'choiceWave'+str(p['wave']))[1]
    assert cells['source']==tab['source']==sha and csha==tab['cells']
    assert raw['tasks']==cells['task_names'] and len(raw['tasks'])==5
    assert cells['cause_order']==['first_action_safety','safety_2_to_5','later_safety','timeout']
    data=raw['result']
    assert cells['all']['net']==data['net_success']
    assert len(tab['by_type'])==len(TAGS)
    assert sum(d['trials'] for d in tab['by_type'])==163840
    for i,row in enumerate(tab['by_type']):
        sub=cells['cells'][5*i:5*i+5]
        assert row['trials']==2*sum(r['trials'] for r in sub)
        assert row['net']==[sum(r['net'][i] for r in sub) for i in (0,1)]
        assert abs(row['contribution']['pp']-100*sum(row['net'])/163840)<1e-9
        assert abs(row['band'][1]-row['contribution']['pp']-tab['radius'])<1e-9
        assert abs(row['band'][0]-row['contribution']['pp']+tab['radius'])<1e-9
    for name in ARMS:
        training=raw['training'][name]
        i=int(name[1])-1
        first=p['first_seeds'][i]
        assert [v['seed'] for v in training['ranks']]==[first,first+1]
        assert training['name']==('ordinary' if name[0]=='c' else 'long')
        assert training['total']['steps']==262144000 and training['solver_faults']==0
        if name[0]=='m':
            assert training['half_life_updates']==900 and training['proposal_mix']==.5
            for r in training['ranks']:
                assert [o['first'] for o in r['history']]==[0,*range(1950,32000,1600)]
                assert all(0<o['min_ratio']<=o['max_ratio']<=2 for o in r['history'])
        v=training['coefficients']['any']
        assert v['roots']==v['events']==training['total']['failed']
        assert abs(v['mass']**2/v['root_sq']-v['root_ess'])<1e-6
        for j in range(5):
            records=[d['models'][name] for d in raw['evaluations']]
            assert all(r['by_task'][j]+r['safety'][j]+r['timeout'][j]==4096 for r in records)
            assert sum(r['by_task'][j] for r in records)==data['models'][name]['by_task'][j]
    return raw,cells,tab


def section(root,base):
    raw,cells,table=audit(root,base)
    plan=raw['plan']
    end=raw['result']
    models=end['models']
    ci=end['contrasts']
    title='首次独立复核' if base==RULES[0] else '追加复现'
    verdict='通过' if end['passed'] else '未通过'
    start=models['start']['success']
    parts=[f'## {title}（{verdict}）','',
           f"同一组新测试库上，起点成功 {start:,}/81,920 局（{ratio(start,81920)}）。"
           f"每对各测 81,920 局。两对共用四个测试库，比较时将同一初态的结果一起抽取。",'',
           '| 训练种子 | 普通 PPO | 长记忆抽样 | 净增成功 | 增益（百分点） | 配对 95% 区间 |',
           '|---|---:|---:|---:|---:|---:|']
    for sub,label in [([1],'pair1'),([2],'pair2'),([1,2],'pooled')]:
        seed=plan['first_seeds'][sub[0]-1]
        text='两对合计' if len(sub)==2 else f'{seed}/{seed+1}'
        n=len(sub)*81920
        c,m=[sum(models[a+str(i)]['success'] for i in sub) for a in 'cm']
        stat=ci[label]['macro']
        assert m-c==sum(end['net_success'][i-1] for i in sub)
        assert abs(stat['pp']-100*(m-c)/n)<1e-10
        parts.append(f"|{text}|{c:,}（{ratio(c,n)}）|{m:,}（{ratio(m,n)}）|{signed(m-c)}|"
                     f"{stat['pp']:+.3f}|{bounds(stat['interval'])}|")
    banks=[sum(v['models'][a]['success']*(1 if a[0]=='m' else -1) for a in ARMS)
           for v in raw['evaluations']]
    assert sum(banks)==m-c
    parts+=['','按库种子从小到大，合计净增为'+'、'.join(signed(x) for x in banks)+' 局。'
            '以下每项任务两对合计测 32,768 局。后两列以普通组失败数减去方法组失败数，正值代表失败减少。','',
            '| 任务 | 普通 PPO | 长记忆抽样 | 净增成功 | 增益（百分点） | 安全失败减少 | 纯超时减少 |',
            '|---|---:|---:|---:|---:|---:|---:|']
    def count(k,j,metric):
        return sum(v['models'][a][metric][j] for v in raw['evaluations'] for a in ARMS if a[0]==k)
    for j,task in enumerate(TASKS):
        c0,m0=[count(a,j,'by_task') for a in 'cm']
        unsafe,late=[count('c',j,k)-count('m',j,k) for k in ('safety','timeout')]
        assert unsafe+late==m0-c0==sum(cells['tasks'][j]['net'])
        parts.append(f'|{task}|{ratio(c0,32768)}|{ratio(m0,32768)}|{signed(m0-c0)}|'
                     f'{100*(m0-c0)/32768:+.3f}|{signed(unsafe)}|{signed(late)}|')
    parts+=['','### 按初态拆分','',
            '贡献是该类净增成功局数除以全部 163,840 局，再换算为百分点。按初态槽配对重抽 5,000 次，'
            '取七类贡献估计的最大绝对偏差的第 95 百分位，构造这一轮内的同时区间。这是事后拆分，未用于判定。','',
            '| 初态 | 局数 | 第一对净增 | 第二对净增 | 合计 | 贡献（百分点） | 同时区间 |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for tag,d in zip(TAGS,table['by_type']):
        x,y=d['net']
        parts.append(f"|{tag}|{d['trials']:,}|{signed(x)}|{signed(y)}|{signed(x+y)}|"
                     f"{d['contribution']['pp']:+.3f}|{bounds(d['band'])}|")
    parts+=['','### 等步训练中的失败样本','',
            '每次训练各跑 262,144,000 步。有效样本量按失败终止步实际进入 PPO 的系数计算，'
            '用系数之和的平方除以系数平方之和。最后一列先合并同一训练槽的系数。'
            '两列只反映系数集中程度，无法衡量梯度方差或换训练种子时的波动。','',
            '| 训练种子 | 方法 | 完成局数 | 采到的失败 | 失败系数和 | 按开局的有效样本量 | 按槽的有效样本量 |',
            '|---|---|---:|---:|---:|---:|---:|']
    for a in ARMS:
        r=raw['training'][a]
        seed=plan['first_seeds'][int(a[1])-1]
        method='普通 PPO' if a[0]=='c' else '长记忆抽样'
        w=r['coefficients']['any']
        parts.append(f"|{seed}/{seed+1}|{method}|{r['total']['done']:,}|{w['roots']:,}|"
                     f"{w['mass']:,.1f}|{w['root_ess']:,.1f}|{w['slot_ess']:,.1f}|")
    parts+=['',f"[锁定方案](choiceWave{plan['wave']}.json) · [完整汇总]({base}.json) · "
            f"[配对图]({base}CN.png) · [按任务和类型拆分]({base}Cells.json) · "
            f"[七类同时区间](tag{base[7:]}.json)",'']
    return parts


def side_by_side(root):
    rows=['## 两种半衰期的独立测试','',
          '每一行只和同一对训练种子、同一批测试开局的普通 PPO 比。'
          '各行的两组模型分别测试 81,920 局。不同轮次的训练种子和测试库都变了，'
          '不能从轮次间的差值确定半衰期的作用。','',
          '| 轮次 | 半衰期（更新次数） | 训练种子 | 普通 PPO | 抽样方法 | 净增局数 | 增益与配对 95% 区间（百分点） |',
          '|---|---:|---|---:|---:|---:|---:|']
    for key,name,half in [('confirmHistory45','第 2 组',300),(RULES[0],'第 6 组',900),
                          (RULES[1],'第 6 组追加复现',900)]:
        if key==RULES[1] and not (root/(key+'.json')).exists():
            continue
        d,_=read(root,key)
        assert d['plan']['method']==('history' if half==300 else 'long')
        for i,s in enumerate(d['plan']['first_seeds'],1):
            t=d['result']
            a=t['contrasts'][f'pair{i}']['macro']
            c,m=[t['models'][f'{k}{i}']['success'] for k in 'cm']
            assert m-c==t['net_success'][i-1]
            rows.append(f"|[{name}]({key}.json)|{half}|{s}/{s+1}|{ratio(c,81920)}|{ratio(m,81920)}|"
                        f"{signed(m-c)}|{a['pp']:+.3f}（{bounds(a['interval'])}）|")
    return rows+['','[同一段训练记录下比较两种分配规则](MEMORY_REPLAY.md)','']


def render(root=ROOT):
    index(root)  # Validate choices, their inputs and all scored trials.
    p,_=read(root,'choiceWave30')
    source,sha=read(root,RULES[0])
    assert p['screen']==sha and p['repeat_of']==6 and p['primary_lock']==source['lock']
    assert source['result']['passed'] and p['method']=='long'
    parts=[r"""# 保留更久的失败记录能改善五任务平均成功率吗

第 6 轮独立复核中，长记忆抽样比普通 PPO 多成功 205 局，平均成功率提高 0.125 个百分点。这是前六种进入独立复核的方法中首次达到[预设条件](SEARCH.md#confirmation)的一种。按[追加复现计划](FOLLOWUP.md)，再用两对新训练种子和四个新测试库单独检验一次。两轮不合并判定。

**怎么读结果**　每轮两对训练都要多成功至少一局，且该轮合计增益的配对 95% 区间下限大于零。区间只描述已训好策略的测试抽样波动。种子间的训练波动未被覆盖，也未对多次筛选做校正。其他半衰期使用了各自的训练种子或独立测试库，无法据此把差异单独归因于半衰期。

## 训练时改了什么

- 从相同的 53,000 次更新检查点和优化器状态继续训练。每个策略使用两张卡，每卡 4,096 个并行环境，每次更新收集 32 步，共更新 1,000 次。沿用原奖励，熵系数为零。训练不限幅，评测限幅系数为 0.9，随机策略，每局最多 15 秒。
- 五个任务各有 20% 开局概率。普通 PPO 在任务内均匀抽取初态。长记忆抽样只改变重置时选择初态的概率，不复制轨迹，也不筛选动作。最终以五任务等权平均成功率为准，成功要求完成装配且无安全失败。
- 每张卡单独统计。把每 50 次更新内开启的回合编成一批，等最后一个开局也有机会走完 350 步后才纳入。这样先结束的短回合不会提前改变抽样概率。前 1,950 个环境时刻保持均匀抽样，之后每 1,600 个时刻刷新一次，共刷新 19 次。
- 每次刷新先将旧统计乘以 $2^{-50/900}$，再加上新一批统计。历史贡献经过 900 次更新后剩下一半。安全失败和纯超时都计为失败。

设初态槽 $i$ 的衰减累计失败数为 $F_i$，累计动作步数为 $L_i$。任务 $t$ 的衰减累计失败、动作步数和局数为 $F_t,L_t,N_t$。用相当于 32 局的任务均值平滑每个槽。任务失败率和平均步数也有少量先验。

$$
f_t=\frac{F_t+1}{N_t+100},\qquad
\ell_t=\frac{L_t+640}{N_t+10},\qquad
s_i=\sqrt{\frac{F_i+32 f_t}{L_i+32\ell_t}}.
$$

若任务有 $K_t$ 个训练槽，每次重置一半按均匀分布抽，一半按分数抽。

$$
p_i=\frac{0.2}{K_t},\qquad
q_i=\frac{p_i}{2}+0.1\frac{s_i}{\sum_{j\in t}s_j},\qquad
w_i=\frac{p_i}{q_i}\leq 2.
$$

每个回合保留开局时的权重。每张卡在当前 32 × 4,096 条数据内把权重归一到均值 1，计算 PPO 损失时用全部样本。概率比针对开局分布做校正，不能由此认定整个 PPO 更新无偏。

[抽样与刷新](online_starts.py) · [任务内概率](target_reset.py) · [批内权重](risk_draw.py) · [加权损失](weighted_ppo.py) · [全部尝试](RESULTS_CN.md)
"""]
    assert sum(source['result']['net_success'])==205
    parts+=side_by_side(root)
    parts+=section(root,RULES[0])
    if (root/(RULES[1]+'.json')).is_file():
        repeat,_=read(root,RULES[1])
        assert repeat['plan']==p
        parts+=section(root,RULES[1])
        parts+=['**追加复现也通过。**' if repeat['result']['passed'] else
                '**追加复现未通过。首次增益尚未复现。**','']
    else:
        parts+=['## 追加复现','',
                '已在开跑前[登记原样重复试验](choiceWave30.json)，训练种子 186/187、188/189，结果待出。','']
    return '\n'.join(parts+['[35 种开局组合的训练份额与成功率贡献](MEMORY_CELLS.md) · [从仓库汇总文件生成此页](long_memory.py) · [按初态槽重抽](tag_contribution.py)',''])


if __name__=='__main__':
    print(render(),end='')
