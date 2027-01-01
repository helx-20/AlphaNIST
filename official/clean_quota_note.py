"""Audit and present the two 20-minibatch schedules. No test outcomes used."""
import json
from pathlib import Path
import sys
from math import isclose

PARENT='717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa'
MASK='63ced9898430846558861e9382797f93da7394ffd276be57e7ee205bf3b2c7d1'
SCORE='0917720143cc0f25a61cf366ed0740a7f7e2622dbb51a7ed08010734f338d801'
ARMS=(('原分布','Rows','rows','-'),('关键度','Both','both',SCORE))
ORDERS=(('原顺序重复五遍','repeat'),('相同配额随机排列','shuffle'),('相同配额交错排列','phase'))


def read(root,arm,u):
    label,suffix,method,score=arm
    key='clean'+suffix+('Pilot' if u==8 else 'Formal')
    run,phase=[json.loads((root/(key+s+'130.json')).read_text()) for s in ('Run','Phase')]
    tag=f'Clean{suffix}gGrowplainS80U{u}'
    assert run['run']==phase['tag']==tag and run['method']==method
    assert (run['parent'],run['screen'],run['score'])==(PARENT,MASK,score)
    assert run['checkpoint']['iteration']==84000+u and run['checkpoint']['adam']==1680020+20*u
    assert run['steps']==u*262144 and run['updates']==u
    windows=[x for x in (1,8,100,500,1000,1500,2000) if x<=u]
    assert phase['updates']==[v['update'] for v in phase['points']]==windows
    av=phase['average']
    for _,name in ORDERS:
        assert len(av[name]['prefix'])==20 and av[name]['prefix'][-1]==0
        for i in range(21):
            def stat(v):
                return v[name]['prefix'][i] if i<20 else v[name]['m20']
            avg=sum(stat(z['combined']) for z in phase['points'])/len(windows)
            assert isclose(stat(av),avg,rel_tol=1e-10,abs_tol=1e-14)
    assert isclose(phase['ratio_m20'],av['phase']['m20']/av['repeat']['m20'])
    assert isclose(phase['ratio_first'],av['phase']['prefix'][0]/av['repeat']['prefix'][0])
    c=run['conditional']['overall']
    assert c['n']==u and isclose(1-c['reduction'],c['norm']/c['uniform'])
    s=list(run['seeds'].values())
    assert len(s)==2 and all(z['mask_hits']==0 for z in s)
    total=sum(z['counts'][1] for z in s)
    fails=sum(z['counts'][2] for z in s)
    weight=sum(z['weighted_failures'] for z in s)
    h=list(run['twenty'].values())
    assert len(h)==2 and sum(sum(z['failures']) for z in h)==fails
    def tickets(row):
        return sum(n*v for n,v in enumerate(row,1))
    assert sum(sum(z['all_rows']) for z in h)==u*262144
    assert sum(tickets(z['all_rows']) for z in h)==5*u*262144
    assert all(z['failure_draws']==tickets(z['failures']) for z in h)
    visits=sum(z['failure_draws'] for z in h)
    actual=sum(z['reconstructed_weight'] for z in h)
    assert isclose(weight,sum(z['failure_weight'] for z in h),rel_tol=2e-7)
    assert isclose(weight,actual,rel_tol=2e-7)
    maxerr=max(z['max_rounding_error'] for z in h)
    return dict(label=label,var=c,records=av,moment=1-phase['ratio_m20'],windows=windows,
                ledger=[total,fails,visits,weight,actual,maxerr],cut=run['checkpoint']['sha'][:10],
                plan=run['code'])


def show(root,u):
    a,b=data=[read(root,x,u) for x in ARMS]
    assert a['plan']==b['plan'] and a['windows']==b['windows']
    print('# 二十个小批怎样分配，才能每行都学到')
    print()
    stage='双卡短测 8 轮' if u==8 else '双卡正式续训 2,000 轮'
    print(f"{stage}。把原本每行固定使用五次，改成梯度大的行多用几次，梯度小的行至少用一次。每次按次数反向补权。原开局分布和关键度开局下，首小批的条件方差分别下降 {a['var']['reduction']:.2%} 和 {b['var']['reduction']:.2%}。把参数固定，二十批合起来恰好还原对应数据池的平均梯度。")
    print()
    print('## 一行多学几次，怎样保持总权重')
    print()
    print('每卡先按原设置采完 4,096 道、每道 32 步，算好整段优势并标准化。将 131,072 行随机分为 32,768 组，每组四行。每个小批在每组取一行。五遍共二十个小批，仿真步数、优化次数、奖励和优势算法都不变。')
    print()
    print('例如四行分到 11、5、3、1 次。第一行每次乘 5/11，最后一行只来一次，乘 5。四行各自总权重仍是 5。若一行原先还有开局权重，就在原权重上乘这个系数。')
    print()
    print('每组独立随机选一个起点，按固定间隔交错走遍二十个位置。分到 n 次的行在任一指定小批出现的概率是 n/20，乘 5/n 后期望权重是 1/4。任给固定的池和独立于这次抽签的参数，每个小批都对准原池平均。沿实际训练路径，后面的参数受前面抽签影响，不能据此断言二十次 Adam 更新也相同。')
    print()
    print('具体配额由本轮开始时含熵项和开局权重的策略梯度决定。每行先分一次，再按增加一次能减少的平方项 ‖g‖²/[n(n+1)] 从大到小分配剩下的十六次。每行边际收益递减，所以在每组至少各用一次、总共二十次的限制下，这样最小化首小批的方差。')
    print()
    print('## 两种开局，各用自己已采到的数据比较')
    print()
    print('原分布 p 给五个任务各 20%，任务内对通过筛查的初态均匀抽样。关键度组用微调分数 r，按 q = 0.5p + 0.5pr / Σ(pr) 从头开局，原始权重 p/q 最大为 2。这个校正对一次完整开局的固定函数成立。有限段截断和用同池估计的优势均值、标准差仍会影响结果。下面的小批等式针对已经带好开局权重的池。')
    print()
    print('|开局|原均匀抽一行|按次数抽一行|降幅|前四批均值误差平方|二十批均值误差平方|')
    print('|---|---:|---:|---:|---:|---:|')
    for z in data:
        c=z['var']
        print(f"|{z['label']}|{c['uniform']:.6f}|{c['norm']:.6f}|{c['reduction']:.2%}|{c['full_error_est']:.6f}|0|")
    print()
    print(f"前两列是固定当轮参数、已采轨迹与分组时的策略梯度方差迹，按两卡平均梯度计算，再对 {u:,} 轮求均值。降幅用均值之比。前四批的误差用抽中的行和同组内积估计。原抽法每四批遍历一次全池，四批均值没有这项误差。")
    print()
    print('|开局|完成局|失败末行|二十批使用次数|原失败权重和|补权后折回一遍|单行最大误差|')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for z in data:
        t,f,n,w,r,err=z['ledger']
        print(f"|{z['label']}|{t:,}|{f:,}|{n:,}|{w:,.5f}|{r:,.5f}|{err:.2e}|")
    print()
    print('使用次数只统计失败当步。补权后把二十个小批的贡献除以五，按每行原有权重核对。重复使用同一行不会增加独立失败数。')
    print()
    print('## 顺序为什么也有影响')
    print()
    points='、'.join(map(str,a['windows']))
    print(f"只在第 {points} 轮保存了四行之间的梯度内积。对这些轮次逐组枚举随机起点或按排列求期望，再取平均。表内前缀列是前几个小批平均梯度的条件方差。最后一列用固定梯度、β₁ = 0.9，算第二十次后未做偏差校正的一阶矩方差。靠后的样本权重更大，所以即使二十批平均值相同，最后一列也有差异。")
    print()
    print('|开局|顺序|首批|前四批|前十批|二十批|末次一阶矩|')
    print('|---|---|---:|---:|---:|---:|---:|')
    for z in data:
        for label,name in ORDERS:
            m=z['records'][name]
            p=m['prefix']
            print(f"|{z['label']}|{label}|{p[0]:.6f}|{p[3]:.6f}|{p[9]:.6f}|{p[-1]:g}|{m['m20']:.7f}|")
    print()
    print(f"与原来的四行均匀排列后重复五遍相比，交错排列下的末次一阶矩方差分别下降 {a['moment']:.2%}、{b['moment']:.2%}。随机排列保留相同配额，只改顺序。交错排列在其他梯度组合上也可能更差。")
    print()
    print(f"两组均从 84,000 轮同一模型 {PARENT[:10]} 出发，各走 {262144*u:,} 步，筛查摘要 {MASK[:10]}，关键度表 {SCORE[:10]}，终点摘要分别为 {a['cut']}、{b['cut']}。每个配置只跑一次，训练轨迹没有逐步配对。方差只量同一池里的抽样波动，无法换算成五库成功率。")
    print()
    print('复算使用 clean_twenty.py、twenty_review.py、phase_moment.py 及对应 Run、Phase 两份汇总。')


if __name__=='__main__':
    show(Path(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 8)
