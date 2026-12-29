"""Summary that keeps the original-scale family and endpoint family separate."""
from pathlib import Path
import sys
import numpy as np
from hundred_stats import ORDER,PAIRS,SEED,WINDOWS,AGES,CODES,contrast
from hundred_stream import END,collect
from dense_stage_note import read,heading,row,TASKS,N

NAME={'P':'原库','M':'加份','MR':'加份重开','start':'起点'}
PERIOD={'early':'85–88','mid':'89–92','late':'97–100'}
LABEL=['成功','安全失败','纯超时']


def fmt(v):
    return f'{v:+,.2f}'.rstrip('0').rstrip('.')


def pairname(l,r):
    return NAME[l]+'减'+NAME[r]


def entry(x):
    res=f"{x['pp']:+.3f}"
    if x['joint'] is None:
        return res+'（区间未定）'
    return res+f" [{x['joint'][0]:+.3f}, {x['joint'][1]:+.3f}]"


def verify_report(root):
    d=read(root/'hundredFull103.json')
    assert d['family']==len(d['items'])==18 and d['slots']==37530 and d['trials']==N
    assert d['draws']==5000 and d['seed']==SEED and list(map(tuple,d['groups']))==list(ORDER)
    counts=np.asarray(d['counts'])
    assert counts.shape==(3,5,40) and (counts>=0).all() and (counts.sum(0)==N//5).all()
    assert counts[:,:,0].sum(1).tolist()==[101378,954,68]
    assert len(d['inputs'])==len(AGES)
    records={}
    for a in AGES:
        f=f'hundredPoint{a}.json'
        p=read(root/f,d['inputs'][f])
        assert p['at']==1000*a and p['trials']==N and p['slots']==37530
        for m,k in zip(('start',*CODES),p['order'],strict=True):
            i=ORDER.index((m,84 if m=='start' else a))
            v=p['totals'][k]
            assert v['success']==sum(v['by_task'])
            assert v['sha']==p['training'][k]['sha']
            np.testing.assert_array_equal(counts[:,:,i],[v['by_task'],v['safety'],v['timeout']])
            if m!='start':
                assert p['target'][m]==(N-v['success']<=102)
        if a in END:
            s=read(root/f'hundredStream{a}.json')
            assert collect(root,a)==s
            records[a]=s['rows']
    table={k:counts[:,:,i] for i,k in enumerate(ORDER)}
    av={(m,w):np.mean([table[m,a] for a in ages],0) for w,ages in WINDOWS.items() for m in CODES}
    for (m,w),u in av.items():
        assert u[0].sum()==d['averages'][m][w]
    out=contrast(counts)
    assert list(d['items'])==list(out)
    for k,z in out.items():
        assert (z.sum(0)==0).all()
        v=d['items'][k]
        assert abs(v['pp']-z[0].sum()*100/N)<1.e-9
        if v['joint'] is not None:
            assert (v['joint'][0]>0)==(v['direction']=='positive')
    for l,r in PAIRS:
        k=l+'_'+r
        pos=[d['items'][k+t]['direction']=='positive' for t in ('_late','_late_minus_mid')]
        assert d['status'][k]==dict(advantage=pos[0],advantage_grew=all(pos))
    return d,table,av,out,records


def main(d,t,av,out,records):
    print('# 改变训练初态并允许失败前重开，长训后的成功率\n')
    sub=[(p,q) for p,q in PAIRS if p=='MR']
    for l,r in sub:
        k=l+'_'+r
        v=d['status'][k]
        effect=out[k+'_late'][0].sum()
        text='末窗优势成立' if v['advantage'] else '未确认末窗优势'
        if v['advantage_grew']:
            text+='，且较第二窗扩大'
        elif v['advantage']:
            text+='，尚未确认较第二窗扩大'
        print(f"第 97–100 千轮，{NAME[l]}相对{NAME[r]}每点平均成功数变化 {fmt(effect)} 局，成功率差 {entry(d['items'][k+'_late'])} 个百分点。{text}。\n")
    hits=[f'{NAME[m]}第 {a} 千轮' for (m,a),v in t.items() if N-v[0].sum()<=102]
    print(('达到不超过 102 次失败的有'+'、'.join(hits)+'，还需独立初态确认。' if hits else '已测模型均未达到 102,400 局中失败不超过 102 局的目标。')+'主比较沿用模型自身动作噪声。每点都从五库原始初态评测。')
    print('\n![三个窗口的成功率与失败变化](hundred103.png)\n')
    print('## 末窗优势来自哪条线的变化\n')
    print('加份组在各任务内将训练初态总份数翻倍，按训练历史里出现成败两种结果的程度分配额外份数。加份重开组用同一份表，有安全失败存档时一半机会回到失败前八步，仍按原局的剩余时限运行。每段重开存档池从空开始。三组均从第 84 千轮的同一模型出发，四段各 4,000 轮，每线共 4,194,304,000 仿真步。训练设置、损失和更新规则不变。\n')
    heading(['训练线','窗口（千轮）','平均成功率','失败','安全失败','纯超时','成功数比起点增减'])
    for m in CODES:
        for w in WINDOWS:
            a,b,c=av[m,w].sum(1)
            row([NAME[m],PERIOD[w],f'{a/N:.4%}',f'{b+c:.2f}',f'{b:.2f}',f'{c:.2f}',fmt(a-101378)])
    print('\n下表列各组自身的平均成功数变化。用左组的变化减右组的变化，就得到下一节的差距变化。\n')
    heading(['训练线','第二窗减首窗','末窗减第二窗','末窗减首窗'])
    for m in CODES:
        x,y,z=[av[m,w][0].sum() for w in WINDOWS]
        row([NAME[m],fmt(y-x),fmt(z-y),fmt(z-x)])
    print('\n## 成功率差和同时 95% 区间\n')
    print('每行一个对照，前三列数值是窗口内的成功率差。右两列是两组差距的变化。单位均为百分点。预先要求末窗和末窗减第二窗两项下界都为正，才能说优势在后段扩大。\n')
    heading(['比较','首窗','第二窗','末窗','末窗减第二窗','末窗减首窗'])
    for l,r in PAIRS:
        row([pairname(l,r),*[entry(d['items'][l+'_'+r+'_'+w]) for w in (*WINDOWS,'late_minus_mid','late_minus_early')]])
    print()
    heading(['末窗减第 84 千轮','净增成功数','成功率差和同时区间（百分点）','剩余失败与起点失败之比'])
    for m in CODES:
        name=m+'_start'
        row([NAME[m],fmt(out[name][0].sum()),entry(d['items'][name]),f"{(N-av[m,'late'][0].sum())/1022:.2%}"])
    print('\n共 18 项。按五库五任务分层，对同一初态槽的全部道和轮次共同重抽 5,000 次，覆盖 37,530 个初态槽。每层用实际抽中的局数作分母。区间反映固定训练曲线的评测误差，未覆盖重复训练。看过首窗后才选这三条曲线，涉及首窗的比较只作历史描述。\n')
    print('## 逐点和任务拆分\n')
    print('每点 102,400 局。单点记录写作成功数（安全失败、纯超时）。起点成功 101,378 局，安全失败 954 局，纯超时 68 局。第 93–95 千轮未列入评测。\n')
    heading(['千轮',*[NAME[m] for m in CODES],'重开减加份','重开减原库'])
    for a in AGES:
        counts=[t[m,a].sum(1) for m in CODES]
        p,m,mr=[v[0] for v in counts]
        row([f'[{a}](hundredPoint{a}.json)',*[f'{x:,}（{b}、{c}）' for x,b,c in counts],fmt(mr-m),fmt(mr-p)])
    print('\n末窗平均每点的成功数变化。最后两列按失败减少记正，两列相加等于五任务净增。失败比为左组失败数除以右组失败数。\n')
    heading(['比较',*TASKS,'安全失败减少','纯超时减少','失败比'])
    for l,r in PAIRS:
        a,b,c=out[l+'_'+r+'_late']
        ratio=(N-av[l,'late'][0].sum())/(N-av[r,'late'][0].sum()) if av[r,'late'][0].sum()<N else None
        row([pairname(l,r),*map(fmt,a),fmt(-b.sum()),fmt(-c.sum()),'未定' if ratio is None else f'{ratio:.2%}'])
    print('\n## 初次更新前的随机流\n')
    print('前两栏列正式训练与同段原库的随机状态首次不同的步号，每格依次是两张卡。横线表示前 32 步全同。最后一栏逐卡把正式首动作与本组短测比较。早期训练没有统一的首抽检查，新加的两段在首个优化步骤前核对起始随机流和本组首动作。相同随机流配合不同初态或策略也能产生不同动作。此表不用于选择训练曲线。\n')
    heading(['千轮','训练线','抽动作前','抽动作后','本组首动作与短测相同'])
    for a,u in records.items():
        for m in CODES:
            def signal(z):
                return ' / '.join(str(p['vs_plain_'+z]['first_change'] or '—') for p in u[m])
            row([f'[{a-4}–{a}](hundredStream{a}.json)',NAME[m],signal('before'),signal('after'),
                 ' / '.join('是' if p['first_action_matches_pilot'] else '否' for p in u[m])])
    print('\n## 风险刷新复核\n')
    print('加一倍组在 [92 千轮](LONG_M92_CHECK_CN.md)、原库在 [96 千轮](LONG_P96_CHECK_CN.md)的单独回放各出现过一次拟合摘要差异。完整审计及原条件下重新回放通过。首次失败没有保留具体字段，原因仍不确定。')
    print('\n[长训计划](LONG_RUN_CN.md) · [逐项区间](hundredFull103.json) · [数据检查](hundred_panel.py) · [重抽算法](hundred_stats.py) · [辅助评测设计](HUNDRED_SCALE_CN.md)')


if __name__=='__main__':
    main(*verify_report(Path(sys.argv[1])))
