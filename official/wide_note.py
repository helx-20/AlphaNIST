"""Render the seven preregistered contrasts, including the interaction."""
import json
import sys
from hashlib import sha256
from pathlib import Path

ARMS=('P','M','MR','V','VR')
PAIRS={'V_M':'分散份额 V − M','VR_MR':'分散份额 VR − MR','VR_V':'V 表重开 VR − V',
       'MR_M':'M 表重开 MR − M','interaction':'重开增益之差 (VR − V) − (MR − M)',
       'V_P':'V − 原库','VR_P':'VR − 原库'}
NAME={False:'wideFull97.json',True:'wideScaled97.json'}


def read(p,h):
    body=p.read_bytes()
    assert sha256(body).hexdigest()==h
    return json.loads(body)


def verify(root,cool):
    d=json.loads((root/NAME[cool]).read_bytes())
    assert d['seed']==9716192 and d['draws']==5000 and d['slots']==37530 and d['trials']==102400
    assert d['family']==len(d['items'])==(14 if cool else 21)
    ages=(88,92) if cool else range(85,93)
    assert d['groups']==[['start',84]]+[[m,a] for a in ages for m in ARMS]
    if cool:
        q=read(root/d['source'],d['sha'])
        assert q['scale']==.6 and q['order']==d['keys']
        refs=[q['totals'][n] for n in d['keys']]
        for f,h in q['files'].items():
            read(root/f,h)
    else:
        assert set(d['inputs'])=={f'widePoint{a}.json' for a in ages}
        refs=[]
        for a in ages:
            f=f'widePoint{a}.json'
            q=read(root/f,d['inputs'][f])
            assert q['at']==1000*a
            if a==85:
                refs.append(q['totals'][q['order'][0]])
            assert q['totals'][q['order'][0]]==refs[0]
            refs.extend(q['totals'][n] for n in q['order'][1:])
        for a in (88,92):
            proof=json.loads((root/f'wideStream{a}.json').read_bytes())
            assert len(proof['inputs'])==11 and proof['at']==a*1000
            assert set(proof['rows'])==set(ARMS)
            d.setdefault('first_draw',{})[a]={}
            for arm,rows in proof['rows'].items():
                assert [r['seed'] for r in rows]==[80+(a-88)//2,81+(a-88)//2]
                assert all(isinstance(r['first_action_matches_pilot'],bool) for r in rows)
                d['first_draw'][a][arm]=[
                    sum(r['vs_plain_'+side]['matches'] for r in rows)
                    for side in ('before','after')]+[sum(r['first_action_matches_pilot'] for r in rows)]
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


def render(d,cool):
    labels=d['groups']
    by={tuple(k):[sum(group[j] for group in row) for row in d['counts']] for j,k in enumerate(labels)}
    ages=(88,92) if cool else tuple(range(85,93))
    windows={'88':[88],'92':[92]} if cool else {'first':ages[:4],'second':ages[4:],'full':ages}
    title='六成推理噪声下，两种加份表的成功率' if cool else '额外练习分散到更多初态，成功率能提高吗？'
    print('# '+title+'\n')
    if cool:
        print('这两点使用各模型自身动作标准差的 60%，作为[原噪声比较](WIDE_RESULT_CN.md)的补充。')
    else:
        winners=[m for m in ('V','VR') if d['status'][m]]
        if winners:
            print('**'+'、'.join(winners)+' 的八点平均成功率同时高于相同重开设置下的原加份表和原库。**')
        else:
            print('**没有一组能确认八点平均成功率同时超过相同重开设置下的原加份表和原库。**')
        x=d['items']['interaction_full']
        direction={'positive':'增大','negative':'减小'}.get(x['direction'])
        print('换表后重开的增益'+direction+'。' if direction else '尚不能确定换表是否改变了重开的增益。')
    print()
    print('P 用原库。M 将额外练习分配给历史上有成有败的初态，V 保持额外份数相同，'
          '减少[早段、其余和总分歧的集中程度](MINMAX_RESULT_CN.md)。R 表示同一初态再被抽到且有存档时，'
          '有一半机会从存档对应的安全失败前八步重开。五库评测都从原始初态开始。\n')
    if not cool:
        mean={arm:sum(by[arm,a][0] for a in ages)/len(ages) for arm in ARMS}
        print(f"八点平均，每 102,400 局从头开局换表（V 减 M）成功数变化为 {mean['V']-mean['M']:+.3f} 局，"
              f"允许重开后换表（VR 减 MR）为 {mean['VR']-mean['MR']:+.3f} 局。"
              f"只改变是否重开，M 表为 {mean['MR']-mean['M']:+.3f} 局，V 表为 {mean['VR']-mean['V']:+.3f} 局。\n")
    print('## 各轮成功率\n')
    print('每组每点 102,400 局。起点 84 千轮成功率为 %.4f%%。括号内是失败局数。\n'%(by['start',84][0]/1024))
    print('| 千轮 | P | M | MR | V | VR |\n|---|---:|---:|---:|---:|---:|')
    for a in ages:
        row=[by[m,a][0] for m in ARMS]
        print(f'| {a} | '+' | '.join(f'{n/1024:.4f}%（{102400-n:,}）' for n in row)+' |')
    if not cool:
        print('| 八点均值 | '+' | '.join(f"{d['averages'][m]['full']/1024:.4f}%" for m in ARMS)+' |')
    best=min((102400-by[m,a][0],m,a) for m in ARMS for a in ages)
    print(f'\n单点最少失败 {best[0]} 局（{best[1]}，{best[2]} 千轮）。'+
          ('已达到 99.9% 的计数线，仍需独立初态确认。' if best[0]<=102 else '未达到每点最多失败 102 局的目标。'))
    print('\n## 成功率差和 95% 同时区间\n')
    print('单位为百分点，正值表示左侧较高。交互项直接比较两种表的重开增量。\n')
    if cool:
        print('| 比较 | 88 千轮 | 92 千轮 |\n|---|---:|---:|')
    else:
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
    if not cool:
        print('\n## 续训第一轮的随机流\n')
        print('每段两张卡各抽取 32 次动作，核对每次抽取前后的随机状态。末列另将正式训练的第一步动作与各自短测逐卡比较。'
              '随机流相同仍可能因初态和策略不同而选出不同动作。旧组短测与正式训练有不一致，保留原记录。\n')
        print('| 终点（千轮） | 组别 | 抽取前与正式 P 相同 | 抽取后与正式 P 相同 | 首动作与自身短测相同 |\n'
              '|---|---|---:|---:|---:|')
        for a in (88,92):
            for arm in ARMS:
                pre,post,same=d['first_draw'][a][arm]
                print(f'| {a} | {arm} | {pre}/64 | {post}/64 | {same}/2 |')
    print('\n## 读表限制\n')
    print(f"按[实训及统计方案](WIDE_TRAIN_CN.md)，五库五任务分层，同一初态槽的所有道、模型和轮次一起重抽 "
          f"5,000 次，覆盖 37,530 个槽，{d['family']} 项共同计算区间。区间只含评测初态的抽样误差。"
          "P、M 和 MR 复用已有训练，两组新训练均从 84 千轮开始，未重复抽取训练种子。"
          "这里检验最终成功率，未直接测量梯度方差。")
    print(f"\n[汇总数据]({NAME[cool]})"+('' if cool else ' · [前段首批核对](wideStream88.json) · [后段首批核对](wideStream92.json)'))


if __name__=='__main__':
    assert sys.argv[2] in ('full','cool')
    cool=sys.argv[2]=='cool'
    render(verify(Path(sys.argv[1]),cool),cool)
