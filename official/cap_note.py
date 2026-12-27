"""Report paired termination types without treating timing as a causal attribution."""
from pathlib import Path
import json,sys
import numpy as np
from cap_audit import digest,ARMS,SEEDS,OUT

LABELS=('E 只换选源','G 加动作建议','H 风险选源加动作建议')


def validate(row,n):
    m=np.array(row['table'])
    assert m.shape==(3,3) and (m>=0).all() and np.issubdtype(m.dtype,np.integer)
    assert m.sum()==n==row['n'] and m.sum(1).tolist()==row['old'] and m.sum(0).tolist()==row['new']
    for k,den in [('time_to_hazard',m[2,1]),('all_episodes',n)]:
        t=row[k]
        same,later,no=t['same_later_none']
        assert min(same,later,no)>=0 and same+later+no==t['n']==den
        assert len(t['joints'])==7 and min(t['joints'])>=0
        assert len(t['hazards'])==3 and min(t['hazards'])>=0
        assert same+later+t['multi']<=sum(t['joints'])<=same+later+6*t['multi']
        assert 0<=t['multi']<=same+later and 0<=t['multi_hazard']<=den
        assert same+later<=t['step_sum']<=t['end_sum']-later and t['end_sum']<=375*(same+later)
        if k=='time_to_hazard':
            assert den+t['multi_hazard']<=sum(t['hazards'])<=den+2*t['multi_hazard']
    assert 0<=row['changed_no_cross']<=row['all_episodes']['same_later_none'][2]
    return m


def check(root,d):
    for f,h in d['files'].items():
        assert Path(f).name==f and digest(root/f)==h
    assert d['gpu']==1 and d['age']==73000 and tuple(d['seeds'])==SEEDS
    assert tuple(d['axis'])==OUT and d['terms']==['standard_09','train_setting']
    assert d['task_names'][-1]=='rj45' and len(d['task_names'])==5
    assert set(d['arms'])==set(ARMS)
    for a in d['arms'].values():
        assert tuple(b['seed'] for b in a['banks'])==SEEDS
        for bank,n in [(a,8192)]+[(b,4096) for b in a['banks']]:
            assert len(bank['tasks'])==5
            np.testing.assert_array_equal(validate(bank['full'],5*n),sum(validate(r,n) for r in bank['tasks']))
        for j,item in enumerate(a['tasks']):
            assert np.array_equal(item['table'],sum(np.asarray(b['tasks'][j]['table']) for b in a['banks']))


def show(r,idx):
    n=r['n']
    x=r['old'][idx]
    y=r['new'][idx]
    return f'{100*x/n:.2f}% → {100*y/n:.2f}%'


def render(root):
    d=json.loads((root/'focusCap73.json').read_bytes())
    check(root,d)
    results=[(t,d['arms'][a]) for t,a in zip(LABELS,ARMS,strict=True)]
    out=['# 只换七关节执行限幅，RJ45 的失败类型如何变化？','']
    for t,arm in results[1:]:
        u=arm['tasks'][-1]
        x=sum(u['table'][2])
        y=u['table'][2][1]
        if x:
            out.append(f'{t}组中，标准限幅时纯超时的 {x:,} 局，切到训练设置后有 **{y:,} 局（{100*y/x:.1f}%）** 以安全失败结束。安全成功数从 {u["old"][0]:,} 变为 {u["new"][0]:,}。')
            out.append('')
    out+=['[诊断事先固定](FOCUS_CAP_CN.md)在第 73,000 轮的三个模型上做。E、G 用首次训练的模型，与后来[按原种子复跑](FOCUS_REDO_CN.md)的正式评测分开。只在模拟器内切换七关节额外限幅。每个模型两库、每任务 8,192 局，同卡、同模型、同槽位、同起始观测、同随机种子，维持原噪声和 375 步上限。表内箭头从标准评测的 0.9 额外限幅指向训练执行设置。两侧均保留安全终止规则。','',
          '## 每个模型的 RJ45 结果','',
          '| 组别 | 安全失败 | 纯超时 | 安全成功 | 平均步数 |',
          '|---|---:|---:|---:|---:|']
    for t,arm in results:
        r=arm['tasks'][-1]
        x,y=[a/r['n'] for a in r['steps']]
        out.append(f'| {t} | {show(r,1)} | {show(r,2)} | {show(r,0)} | {x:.1f} → {y:.1f} |')
    out+=['','先判安全失败，含异常、接触力超限或越界。再判无安全失败的成功，余下为纯超时。每行各列的分母相同。','',
          '### 逐局互转','',
          '| 组别 | 原结局 | 改后成功 | 改后安全失败 | 改后纯超时 |','|---|---|---:|---:|---:|']
    for t,a in results:
        for l,row in zip(('成功','安全失败','纯超时'),a['tasks'][-1]['table'],strict=True):
            out.append(f'| {t} | {l} | '+' | '.join(f'{v:,}' for v in row)+' |')
    out+=['','## 超时转为安全失败的时刻','',
          '在训练执行设置下，记录七关节原始指令第一次超出标准限幅的步号，包含终止当步。前四个数字只统计原来纯超时、现在安全失败的 RJ45。末两列使用全部 RJ45，核对从未超限却改变结局的情况。','',
          '| 组别 | 超时转安全失败 | 首次超限当步结束 | 后续结束 | 始终未超限 | 全部未超限 | 其中结局不同 |',
          '|---|---:|---:|---:|---:|---:|---:|']
    for t,arm in results:
        r=arm['tasks'][-1]
        a=r['time_to_hazard']
        xs=[a['n'],*a['same_later_none'],r['all_episodes']['same_later_none'][2],r['changed_no_cross']]
        out.append(f'| {t} | '+' | '.join(f'{v:,}' for v in xs)+' |')
    out+=['','下表仍只统计纯超时转安全失败的 RJ45。按模型输出顺序列出首次超限的关节。多个关节或终止标志可同时触发，列数不宜相加。','',
          '| 组别 | 关节 1 至 7 各自出现的局数 | 同步多关节 | 异常 | 接触力 | 越界 |',
          '|---|---|---:|---:|---:|---:|']
    for t,a in results:
        r=a['tasks'][-1]['time_to_hazard']
        out.append(f'| {t} | '+ ' / '.join(f'{x:,}' for x in r['joints'])+' | '+' | '.join(f'{x:,}' for x in [r['multi'],*r['hazards']])+' |')
    out+=['','初态和种子相同仍可能因并行仿真、数值误差和后续重置出现轨迹分歧。仅从时间先后不能断定哪个关节引起安全失败。','',
          '## 分库与全部任务','',
          '| 组别 | 测试库 | RJ45 安全失败 | RJ45 纯超时 | RJ45 成功 | 五项平均成功率 |',
          '|---|---|---:|---:|---:|---:|']
    for t,a in results:
        for b in [*a['banks'],a]:
            r=b['tasks'][-1]
            out.append(f'| {t} | {b.get("seed","两库")} | {show(r,1)} | {show(r,2)} | {show(r,0)} | {show(b["full"],0)} |')
    out+=['','## 把时限和七类初态占比对齐后，安全失败率还差多少？','',
          '这是看过第一库后补做的核对。训练取第 72,901–73,000 轮，计算每类初态中安全失败占完成数的比例，再按这两库的 RJ45 初态频率加权。两套评测结果都把第 350 步之后才结束的局改记为纯超时。末两列均为评测减去按两库占比重算的训练值，单位为百分点。','',
          '| 组别 | 训练原值 | 训练换占比 | 标准 350 步 | 训练设置 350 步 | 原差距 | 换设置后差距 |',
          '|---|---:|---:|---:|---:|---:|---:|']
    for t,a in results:
        b=a['matched']
        m=b['at_mix']
        train,old,new=[m[k][1] for k in ('training','old350','new350')]
        np.testing.assert_allclose(np.sum(b['train_to_standard'],0),np.asarray(m['old375'])-b['raw'],atol=1.e-14)
        assert np.isclose(old-train,(old-new)+(new-train))
        assert np.isclose(m['new375'][1],a['tasks'][-1]['new'][1]/8192)
        out.append(f'| {t} | {100*b["raw"][1]:.2f}% | {100*train:.2f}% | {100*old:.2f}% | {100*new:.2f}% | {100*(old-train):+.2f} | {100*(new-train):+.2f} |')
    out+=['','只对齐了大类占比和统计截止时刻。不同的训练初态、分裂副本、跨窗完成和策略变化都可能影响剩余差距。']
    raw=json.loads((root/'focusPoint73.json').read_bytes())
    out+=['','## 触及限幅的频率','',
          '下表只用原来 0.9 限幅下的记录。两个测试库、五任务合计每组 40,960 局。每步七个关节只要有一个原始指令超限就计一步，不重复计关节。每局超限步数是总数除以局数，超限比例则除以实际动作步数。纯超时很多时，后一个分母可能变大。两者都不表示超限后必然失败。','',
          '| 组别 | 总步数 | 超限步数 | 每局超限步数 | 超限步数占比 |',
          '|---|---:|---:|---:|---:|']
    for (t,a),m in zip(results,ARMS,strict=True):
        tab=[item['models'][f'f76{m}73'] for item in raw['records'] if item['seed'] in SEEDS]
        assert len(tab)==2 and [r['record'] for r in tab]==[b['old']['record'] for b in a['banks']]
        steps=sum(b['actions'] for b in tab)
        hits=sum(b['over_cap'] for b in tab)
        assert steps==a['full']['steps'][0] and 0<=hits<=steps
        out.append(f'| {t} | {steps:,} | {hits:,} | {hits/a["full"]["n"]:.2f} | {100*hits/steps:.2f}% |')
    out+=['','这两库在原五库中已用于比较，且先看到异常后才选模型。这里只解释冻结模型换执行设置时发生了什么。真实训练还有变化的策略、初态、分裂与 350 步时限。该诊断不替代原五库成绩。','',
          '[原五库与训练拆分](FOCUS_TERMINAL_CN.md) · [分任务数据与摘要](focusCap73.json) · [核对脚本](cap_audit.py)','']
    return '\n'.join(out)


if __name__=='__main__':
    print(render(Path(sys.argv[1])).rstrip())
