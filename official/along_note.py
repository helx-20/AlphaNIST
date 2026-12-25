"""Render the equal-step and net-benefit extension comparisons without mixing their units."""
from along_panel import *


def label(kind):
    return ('四卡','双卡') if kind=='equal' else ('分裂','不分裂')


def interval(z):
    lo,hi=z['joint']
    return f"{z['pp']:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def collect_reports(root,kind,last):
    eq=kind=='equal'
    assert last==76 if eq else 77<=last<=80
    done=eq or last==80
    filename='quadEqualall.json' if eq else 'priceSegment80.json'
    records={}
    anchor=None
    pairs=plan(kind)
    for a,b in pairs:
        age=int(a[-2:])
        if age>last:
            break
        f=filename if done else f'renewprice{max(77,age)}.json'
        data=json.loads((root/f).read_bytes())
        if anchor is None:
            anchor=verify(data)
        assert data['kind']==kind and verify(data)==anchor and data['pairs'][a]['control']==b
        for name,h in data['inputs'].items():
            assert (root/name).name==name and digest(root/name)==h
        row=data['pairs'][a]
        assert data['totals'][a]['success']-data['totals'][b]['success']==row['clean']['net']
        if done and not eq and age>=77:
            x=json.loads((root/f'renewprice{age}.json').read_bytes())
            same(data,x,[a,b,*pairs[0]])
            assert row==x['pairs'][a]
        records[a]=data
    if done:
        stats=data['simultaneous']
        assert stats['family']==len(design(kind)) and stats['replicates' if 'replicates' in stats else 'draws']==5000
        for k,(w,div) in design(kind).items():
            z=stats['stats'][k]
            assert z['numerator']==w and z['divisor']==div
            v=sum(data['totals'][m]['success']*b for m,b in w.items())/div/1024
            assert abs(z['pp']-v)<1.e-9
    return records,filename,stats if done else None


def alignment(root,latest):
    plain=json.loads((root/'SearchGrowplainS76U4000.json').read_bytes())
    earlier=json.loads((root/'SearchGrowplainS76U36.json').read_bytes())
    pilot=json.loads((root/'RenewPriceS76U36.json').read_bytes())
    chosen=latest['training']['n80price77']
    ref=latest['training']['s80plain77']
    assert plain['parent']==ref['parent'] and plain['initial']==ref['initial']
    assert pilot['parent']==chosen['parent'] and pilot['initial']==chosen['initial']
    assert chosen['first']==pilot['first'] and ref['first']==plain['first']==earlier['first']
    assert [v[0] for v in chosen['first']]==[v[0] for v in ref['first']]
    assert all(x[1:]!=y[1:] for x,y in zip(chosen['first'],ref['first'],strict=True))
    def common(a,b):
        return sum(x==y for x,y in zip(a,b,strict=True))
    full=[]
    for j,(p,r,t,s) in enumerate(zip(chosen['actions'],plain['actions'],pilot['actions'],earlier['actions'],strict=True)):
        assert p['seed']==r['seed']==t['seed']==s['seed']==76+j
        for b in (p,r,t,s):
            assert len(b['before'])==len(b['after'])==len(b['actions'])==32
            assert b['before'][1:]==b['after'][:-1] and b['after'][-1]==b['update']
        assert all(p[k]==t[k] for k in ('before','after','update')) and p['actions'][0]==t['actions'][0]
        assert common(r['before'],s['before'])==common(r['after'],s['after'])==0
        assert p['before']==(s if not j else r)['before']
        assert p['after']==(s if not j else r)['after']
        full.append(common(p['before'],r['before']))
    assert full==[0,32]
    print()
    print('### 两卡的随机性核对')
    print()
    print('两组使用相同开局随机数。各自抽样表不同，首批槽号和权重的摘要也不同。分裂正式组与自己的 36 轮短测在两卡首动作、首轮全部 32 次采样前后的随机状态、首次更新前状态均相同。')
    print()
    print('不分裂组的短测与正式组在两卡上的首轮动作随机状态都不同。与不分裂正式组比较，分裂正式组两卡分别有 0/32 和 32/32 次随机状态相同。第一卡与不分裂短测的 32 次相同。配对区间只配对测试槽，不假定训练全程动作噪声完全相同。')
    print()
    print('[分裂短测](RenewPriceS76U36.json) · [不分裂短测](SearchGrowplainS76U36.json) · [不分裂正式组](SearchGrowplainS76U4000.json) · [同卡随机记录检查](test_price_alignment.py)')


def render(root,kind,last):
    eq=kind=='equal'
    reports,file,h=collect_reports(root,kind,last)
    a,b=label(kind)
    if eq:
        print('# 相同仿真步数下，每轮样本翻倍的重采样对照')
        print()
        print('两组都从第 72,000 轮不分裂重采样模型出发。四卡每轮采 524,288 步，双卡 262,144 步。按相同步数配对时，四卡的优化次数减半。两组都用全库重采样，全程开熵，不做分裂。')
        print()
        print('这是看过前两个点后[追加的分析](QUAD_DESIGN_CN.md)。独立列出后两个点的平均，保留[相同轮数的原比较](QUAD_OUTCOME_CN.md)。')
    else:
        print('# 净收益分裂从 76,000 轮延续到 80,000 轮')
        print()
        print('两条曲线最初从同一份 72,000 轮模型出发。[前一段](PRICE_OUTCOME_CN.md)结束后，分别从各自的 76,000 轮检查点及末次更新的初态抽样表继续。两组均用双卡、相同种子对、每千轮 262,144,000 步，保持熵系数 0.006。分裂评分器和特征提取模型沿用 72,000 轮版本。')
        print()
        print('已看到第一段前三点时[决定延长](PRICE_NEXT_CN.md)。76,000 轮为各自起点。77,000–80,000 轮是同一条训练路径的后续，平均差包含起点差。')
    if h:
        k='after' if eq else 'mean'
        term='新增后两个点' if eq else '延长后的四个点'
        z=h['stats'][k]
        conclusion='平均领先' if z['joint'][0]>0 else '平均落后' if z['joint'][1]<0 else '平均差的同时区间包含零'
        print()
        print(f'**{term}，{a}减{b}为 {interval(z)} 个百分点，{conclusion}。**')
        if not eq:
            print()
            print('增量差和五点斜率差也同时为正，符合预定的优势扩大条件。' if h['widening'] else '没有同时达到平均领先、增量差为正和斜率差为正的条件。')
    print()
    print('## 固定五库的实际成功率')
    print()
    print(f'| {a}轮次 | {b}轮次 | {a} | {b} | 成功局数差 | 差值（百分点）及同时 95% 区间 | 安全失败增减 | 纯超时增减 |')
    print('|---:|---:|---:|---:|---:|---:|---:|---:|')
    for x,d in reports.items():
        z=d['pairs'][x]
        y=z['control']
        u,v=(d['totals'][k]['success'] for k in (x,y))
        val=interval(h['stats'][x]) if h else f"{(u-v)/1024:+.4f}"
        print(f"| {x[-2:]},000 | {y[-2:]},000 | {u/1024:.3f}% | {v/1024:.3f}% | {u-v:+,} | {val} | {z['safety']['net']:+,} | {z['timeout']['net']:+,} |")
    print()
    if h:
        print('## 成功率差的汇总')
        print()
        print('| 项目 | 估计与同时 95% 区间 |')
        print('|---|---:|')
        fields={'before':'已经看过的两个点平均','after':'后两个点平均','mean':'四点平均','shift':'后两个点平均减前两个点平均'} if eq else {
            'mean':'后四点平均','fork_change':'分裂组 80 千轮减 76 千轮','control_change':'不分裂组 80 千轮减 76 千轮',
            'shift':'上述两项增量之差','slope':'含截距的五点拟合斜率差（百分点每千轮）'}
        for k,title in fields.items():
            print(f"| {title} | {interval(h['stats'][k])} |")
        print()
        print(f"单位为百分点，斜率按每千轮计。{h['family']} 项同时区间含单点差和以上汇总。逐表逐任务按 37,530 个初态槽配对重抽 5,000 次，各点和两组共用同一次抽取。每一项按重抽标准误缩放，取最大绝对偏差的 95% 分位。")
    else:
        print('按预定方案，等 80,000 轮的五库齐全后计算平均差、增量差、斜率差和同时区间。')
    print()
    print('## 每个任务的净增成功局数')
    print()
    print('| 轮次配对 | '+' | '.join(TASKS)+' |')
    print('|---|'+'---:|'*5)
    for x,d in reports.items():
        s=d['pairs'][x]
        print('| '+x[-2:]+' 对 '+s['control'][-2:]+' | '+' | '.join(f'{v:+,}' for v in s['clean']['by_task'])+' |')
    print()
    print('每份策略 102,400 局，每项 20,480 局，推理沿用各自训练所得标准差、0.9 限幅和 15 秒时限。五库反复用于开发。区间只反映测试初态差异，未包含训练和仿真复跑的波动。')
    print()
    if eq:
        print('四卡和双卡均每两千轮只用前两个进程的记录更新初态风险。按步数计算，四卡的更新间隔更长，双卡在第 76,000 轮重启一次。比较也包含自适应学习率、归一化、不同训练路径等影响。无法据此把方差变化换算成成功率变化。')
    else:
        print('即使差距扩大，也不能把整个后段的差异归因于继续分裂。两条训练恢复时的策略、优化器和抽样表已经不同。')
    print()
    if not eq:
        alignment(root,reports['n80price77'])
        print()
    links='[逐局复核](along_panel.py) · [测试](test_along_panel.py)'
    if h:
        links+=f' · [汇总]({file})'
    else:
        links+=''.join(f' · [{i} 千轮](renewprice{i}.json)' for i in range(77,last+1))
    print(links)


if __name__=='__main__':
    render(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
