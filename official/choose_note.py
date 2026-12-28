"""Render the primary U and L comparisons and the read history under each policy."""
import json
import sys
from hashlib import sha256
from pathlib import Path
import numpy as np
from choose_stream import STEMS

ARMS=('P','M','MR','U','L')
PAIRS={'U_MR':'U − MR','L_MR':'L − MR','L_U':'L − U，减少全胜档重开',
       'U_M':'U − M','L_M':'L − M','U_P':'U − P','L_P':'L − P'}
NAME='chooseFull97.json'


def read(p,h):
    body=p.read_bytes()
    assert sha256(body).hexdigest()==h
    return json.loads(body)


def verify(root):
    d=json.loads((root/NAME).read_bytes())
    assert d['seed']==9717092 and d['draws']==5000 and d['slots']==37530 and d['trials']==102400
    assert d['family']==len(d['items'])==21
    ages=range(85,93)
    assert d['groups']==[['start',84]]+[[m,a] for a in ages for m in ARMS]
    assert set(d['inputs'])=={f'choosePoint{a}.json' for a in ages}
    refs=[]
    for a in ages:
        f=f'choosePoint{a}.json'
        q=read(root/f,d['inputs'][f])
        assert q['at']==1000*a
        if a==85:
            refs.append(q['totals'][q['order'][0]])
        assert q['totals'][q['order'][0]]==refs[0]
        refs.extend(q['totals'][n] for n in q['order'][1:])
    for a in (88,92):
        proof=json.loads((root/f'chooseStream{a}.json').read_bytes())
        assert len(proof['inputs'])==11 and proof['at']==a*1000
        assert set(proof['rows'])==set(ARMS)
        for f,h in proof['inputs'].items():
            read(root/f,h)

    assert len(refs)==len(d['groups'])
    for j,r in enumerate(refs):
        for k,field in enumerate(('by_task','safety','timeout')):
            assert [group[j] for group in d['counts'][k]]==r[field]
        assert sum(r['by_task'])==r['success']==102400-sum(r['safety'])-sum(r['timeout'])
    return d


def cell(x):
    pair=x['joint']
    ci=f"[{pair[0]:+.4f}, {pair[1]:+.4f}]" if pair else '区间不可估'
    return f"{x['pp']:+.4f} {ci}"


def use(root):
    print('\n## 实际练到哪些存档\n')
    print('以下统计两卡所有已执行过动作的开局，读档概率按抽签前的历史分组。次数含后来未走完的局，成功率只看已经结束的读档局。读档步数占每段全部 1,048,576,000 个仿真步的比例。\n')
    print('| 千轮 | 组 | 已有结果 | 有档的开局 | 读档次数 | 实际读档率 | 读档后成功率 | 读档步数占比 |')
    print('|---|---|---|---:|---:|---:|---:|---:|')
    for a in (88,92):
        for m in ('U','L'):
            f=STEMS[a][m]+('GrowplainS80U' if a==88 else 'GrowplainS82U')+'4000.json'
            q=json.loads((root/f).read_bytes())
            assert q['updates']==4000 and q['total']['steps']==1048576000 and q['age']==1000*a
            vals=[t['recovery'] for t in q['ranks']]
            for t in vals:
                assert t['probability8']==[4,4,4 if m=='U' else 1,7,1]
                assert t['history']==['unavailable','none','once','all_ok','mixed','all_bad']
                assert t['outcomes']==['starts','steps','success','early','later','timeout']
            z=np.asarray([t['by_history'] for t in vals])
            assert z.shape==(2,6,2,5,6)
            z=z.sum((0,3))
            assert z[...,1].sum()==q['total']['steps'] and z[:,1,0].sum()==sum(t['played'] for t in vals)
            for (new,r),name in zip(z[1:],('无','一次','全胜','混合','全败'),strict=True):
                n=r[0]+new[0]
                c=sum(r[2:])
                assert n and c
                print(f'| {a-4}–{a} | {m} | {name} | {n:,} | {r[0]:,} | {r[0]*100/n:.2f}% | {r[2]*100/c:.2f}% | {r[1]*100/q["total"]["steps"]:.3f}% |')
    print('\n同一份存档可以多次进入上表。规则改变以后，能留下的存档和重开次数也会变，表中同名的档次不再对应同一批状态。')


def render(d):
    labels=d['groups']
    by={tuple(k):[sum(group[j] for group in row) for row in d['counts']] for j,k in enumerate(labels)}
    ages=tuple(range(85,93))
    windows={'first':ages[:4],'second':ages[4:],'full':ages}
    print('# 根据重开历史改变训练数据，成功率提高了吗？\n')
    winners=[m for m in ('U','L') if d['status'][m]]
    if winners:
        print('**'+'、'.join(winners)+' 八点平均成功率同时超过固定半概率重开组和原库。**')
    else:
        print('**没有一组能确认八点平均成功率同时超过固定半概率重开组和原库。**')
    direction={'positive':'上升','negative':'下降'}.get(d['items']['L_U_full']['direction'])
    print('单独少读全胜档后，成功率'+direction+'。' if direction else '尚不能确定少读全胜档是否会提高成功率。')
    print('\nP 用原库。M 给历史上有成有败的初态加一倍份数。MR 在 M 上增加提前八步重开，有存档就按一半概率读档。U 和 L 均在 MR 上调整读档概率。'
          '同一份存档此前完成至少两次重开，有成有败按 7/8 读，全败按 1/8 读。全胜时 U 保持 1/2，L 改成 1/8。其余保持 1/2。五库评测一律从原始初态开始，使用各自原动作噪声。\n')
    print('## 五库评测\n')
    print('每组每点 102,400 局。起点 84 千轮成功率为 %.4f%%。括号内是失败局数。\n'%(by['start',84][0]/1024))
    print('| 千轮 | P | M | MR | U | L |\n|---|---:|---:|---:|---:|---:|')
    for a in ages:
        row=[by[m,a][0] for m in ARMS]
        print(f'| {a} | '+' | '.join(f'{n/1024:.4f}%（{102400-n:,}）' for n in row)+' |')
    print('| 八点均值 | '+' | '.join(f"{d['averages'][m]['full']/1024:.4f}%" for m in ARMS)+' |')
    best=min((102400-by[m,a][0],m,a) for m in ARMS for a in ages)
    print(f'\n单点最少失败 {best[0]} 局（{best[1]}，{best[2]} 千轮）。'+
          ('已达到 99.9% 的计数线，仍需独立初态确认。' if best[0]<=102 else '未达到每点最多失败 102 局的目标。'))
    print('\n## 成功率差和 95% 同时区间\n')
    print('单位为百分点，正值表示左侧较高。U−MR 同时改变混合档和全败档，不能单独归因。\n')
    print('| 比较 | 85–88 千轮 | 89–92 千轮 | 八点合并 |\n|---|---:|---:|---:|')
    for k,label in PAIRS.items():
        print('| '+label+' | '+' | '.join(cell(d['items'][k+'_'+w]) for w in windows)+' |')
    print('\n## 失败来自哪里\n')
    print('每点平均局数，按显示位数四舍五入。两类互斥，安全失败优先计入。\n')
    print('| 组 | 千轮 | 安全失败 | 纯超时 | 失败合计 | 失败数与 P 之比 |\n|---|---:|---:|---:|---:|---:|')
    for w,span in windows.items():
        def mean(m,t):
            return sum(by[m,a][t] for a in span)/len(span)
        name=str(span[0]) if len(span)==1 else f'{span[0]}–{span[-1]}'
        for m in ARMS:
            s,b,c=[mean(m,t) for t in range(3)]
            assert d['averages'][m][w]==s and b+c==102400-s
            ref=102400-mean('P',0)
            ratio=f'{(b+c)/ref:.3f} 倍' if ref else '不可估'
            print(f'| {m} | {name} | {b:.3f} | {c:.3f} | {b+c:.3f} | {ratio} |')
    print('\n## 读表限制\n')
    print(f"按[实训及统计方案](READ_TRAIN_CN.md)，五库五任务分层，同一初态槽的所有道、模型和轮次一起重抽 "
          f"5,000 次，覆盖 37,530 个槽，{d['family']} 项共同计算区间。区间只含评测初态的抽样误差。"
          "P、M 和 MR 复用已有训练，两组新训练均从 84 千轮开始，未重复抽取训练种子。"
          "这里检验最终成功率，未直接测量梯度方差。")
    print(f"\n[汇总数据]({NAME}) · [前段首批核对](chooseStream88.json) · [后段首批核对](chooseStream92.json)")


if __name__=='__main__':
    root=Path(sys.argv[1])
    render(verify(root))
    use(root)
