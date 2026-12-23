"""Render the three single-run cooldown contrasts with the training-stream diagnostics."""
from pathlib import Path
import sys
from grow_progress import same,here,digest,verify,signed,speed_table,TASK_NAMES
from lag_suite import PAIRS,ORDER,LABELS
from lag_stream import TRIALS

NAMES=('第二次更新','第一次更新','全库均匀')


def read(root):
    d=here(root,'lag65.json')
    v=here(root,'lagStreams65.json')
    laws=here(root,'lagLaw65.json')
    assert tuple(d['order'])==tuple(laws['order'])==ORDER and d['at']==59000 and d['bootstrap']==5000
    assert d['matched']==digest(root/'match65.json')
    same(d,here(root,'match65.json'),[ORDER[0],ORDER[2]])
    verify(d)
    for name in ORDER:
        t=d['training'][name]
        path=TRIALS[name]+'.json'
        assert t['audit']==digest(root/path)==v['audits'][name]
        r=here(root,path)
        assert r['model']['sha']==t['sha']==d['totals'][name]['sha']
        assert r['entropy']==0. and r['updates']==1000 and r['start']==t['start']
        assert t['table']==laws['laws'][name] and r['seeds']==[68,69] and not r['solver_faults']
        assert d['counts'][name]['clean']==d['totals'][name]['success']
    for k,(i,j) in zip(LABELS,PAIRS,strict=True):
        a,b=ORDER[i],ORDER[j]
        pair=d['contrasts'][k]
        assert pair['candidate']==a and pair['reference']==b
        for key in ('clean','safety','timeout'):
            row=pair[key]
            sign=1 if key=='clean' else -1
            val='by_task' if key=='clean' else key
            assert row['net']==sign*(d['counts'][a][key]-d['counts'][b][key])
            assert row['net']==sum(row['by_task'])==sum(row['by_bank'])
            assert row['by_task']==[sign*(x-y) for x,y in zip(d['totals'][a][val],d['totals'][b][val],strict=True)]
            assert abs(row['pp']-row['net']/1024)<1.e-10
        assert pair['clean']['net']==pair['safety']['net']+pair['timeout']['net']
    for key in ('clean','safety','timeout'):
        a,b,c=[d['contrasts'][k][key]['net'] for k in LABELS]
        assert c-b==a
    assert [z['seed'] for z in v['by_seed']]==[68,69]
    for r in v['by_seed']:
        assert r['size']==min(r['counts'].values())>=4096
        for pair in r['pairs'].values():
            assert 0<=pair['initial_slots']<=pair['initial_task']<=4096
            assert pair['initial_slots']<=pair['same']<=pair['task']<=r['size']
    return d,v,laws


def pp(z):
    return f'{z:+.3f}'.replace('-','−')


def ci(row):
    return '['+', '.join(map(pp,row))+']'


def render(d,stream,laws):
    r=d['contrasts'][LABELS[0]]['clean']
    print('# 最后一千轮，使用哪一次更新的风险表？\n')
    print(f"固定 58,000 轮的同一个模型再关熵训练 1,000 轮，第二次更新减第一次更新为 "
          f"**{signed(r['net'])} 局（{pp(r['pp'])} 个百分点）**，逐项配对 95% 区间 {ci(r['interval'])}。"
          f"其中 {r['wins']:,} 局由失败变为成功，{r['losses']:,} 局反向变化。\n")
    print('同一策略、优化器、观测归一化和重启方式。只改变训练的开局抽样及相应权重校正，五任务共用一张表。'
          '三条训练都不分裂，测试全程使用各自的新策略。每个模型在相同五库上跑 102,400 局。\n')
    speed_table([('关熵收尾',label,d['counts'][m]) for label,m in zip(NAMES,ORDER,strict=True)])
    print('\n## 三项成对比较\n')
    print('前一组减后一组。两类失败减少时记正数，相加等于净增成功。第三行净增成功减去第二行，等于第一行。\n')
    print('| 比较 | 净增成功 | 安全失败减少 | 纯超时减少 | 差值，百分点 | 逐项 95% 区间 | 三项同时 95% 区间 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for k,(i,j) in zip(LABELS,PAIRS,strict=True):
        row=d['contrasts'][k]
        c=row['clean']
        print(f'| {NAMES[i]}减{NAMES[j]} | '+' | '.join(signed(row[t]['net']) for t in ('clean','safety','timeout'))+
              f" | {pp(c['pp'])} | {ci(c['interval'])} | {ci(c['joint'])} |")
    print('\n### 各任务净增成功局数\n')
    print('| 比较 | '+' | '.join(TASK_NAMES)+' |')
    print('|---|'+'---:|'*5)
    for k,(i,j) in zip(LABELS,PAIRS,strict=True):
        row=d['contrasts'][k]['clean']
        print(f'| {NAMES[i]}减{NAMES[j]} | '+' | '.join(map(signed,row['by_task']))+' |')
    print('\n评分时固定模型，按测试表和任务分层，三列共用相同的初态槽重抽 5,000 次。'
          '逐项区间取 2.5% 和 97.5% 分位数，同时区间按三项相对点估计的最大绝对偏差取第 95 百分位为半宽。'
          '每种只训练一次，区间不含训练波动。差值接近零不能排除更新有用，观察到差值也不能据此断言会复现。\n')
    print('## 相同的抽签值有多少次会选中相同槽？\n')
    n=sum(v['size'] for v in stream['by_seed'])
    print(f'每张卡按开局序号取三组共同的长度，两卡合计 {n:,} 个抽签值，逐个对齐。'
          '理论同槽率按相同槽在两张累计概率表中的区间交集计算。实际同任务计入同槽。\n')
    print('| 比较 | 共有概率质量 | 理论同槽率 | 首批同槽数 / 8,192 | 实际同槽数 | 实际同槽率 | 实际同任务率 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for i,j in PAIRS:
        key=ORDER[i]+'_vs_'+ORDER[j]
        p=laws['pairs'][key]
        a,b,c=[sum(row['pairs'][key][k] for row in stream['by_seed']) for k in ('initial_slots','same','task')]
        print(f"| {NAMES[i]}与{NAMES[j]} | {p['overlap']:.3%} | {p['cdf']:.3%} | {a:,} | {b:,} | {b/n:.3%} | {c/n:.3%} |")
    print('\n这里的同槽率描述训练开局。评测时按固定五库逐局对齐，三组评测的初态完全相同。'
          '这份对照只涉及从同一策略开始的最后一千轮，不能判断两次更新在整段训练里的总收益。\n')
    print('[预定方案](LAG_CN.md) · [五库汇总](lag65.json) · [实际抽签](lagStreams65.json) · '
          '[训练记录核对](lag_stream.py) · [重抽程序](lag_suite.py)')


if __name__=='__main__':
    render(*read(Path(sys.argv[1])))
