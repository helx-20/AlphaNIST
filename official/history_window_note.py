"""Index the fixed-five measurements, moving windows and detached cooldown results."""
from pathlib import Path
import sys
from history_window import N,HERE,file,collect


def contrasts(d):
    z,_=file('historyMargins72')
    assert z['history']==file('historyWindow72')[1]
    assert (z['bootstrap'],z['slots'],z['trials'])==(5000,37530,N)
    series=z['contrasts']
    assert [r['age'] for r in series]==list(range(55000,min(d[k][-1]['age'] for k in ('official','risk'))+1,1000))
    for r in series:
        i=r['age']//1000-54
        a,b=(d[k][i] for k in ('official','risk'))
        assert r['net']==b['success']-a['success']==r['wins']-r['losses']
        assert r['net']==sum(r['task'])==sum(r['bank'])==-r['safety']-r['timeout']
        assert a['n']==b['n']==r['n'] and a['included']==b['included']
        assert r['mean_net']==(b['sum_success']-a['sum_success'])/r['n']
        assert abs(r['pp']-(b['mean']-a['mean'])*100)<1e-11
        assert abs(r['simultaneous'][0]-(r['pp']-z['simultaneous_radius']))<1e-11
        assert abs(r['simultaneous'][1]-(r['pp']+z['simultaneous_radius']))<1e-11
    print('## 相同轮次的开熵对照')
    print()
    print('正值表示不分裂的重采样组成功更多。实测差只比较当轮。均值差比较两条实线同一位置的高度，从 54,000 轮起最多取最近四点。两条路径共用 54,000 轮的起点，起点差为零。')
    print()
    print('五库内按测试表和任务分层，按 37,530 个初态槽配对重抽 5,000 次。每次重抽对所有模型、所有时间点复用相同的抽样槽及重复次数，保留窗口之间的相关性。实测列给当轮的单项区间。最后一列用每次重抽中所有窗口差值的最大绝对偏差的第 95 百分位作共同半宽，覆盖本表全部滑动均值差，不覆盖单点实测差或未来新增的窗口。')
    print()
    print('| 轮次 | 实测净增（局） | 实测差（百分点） | 实测差 95% 区间 | 均值差（百分点） | 均值差 95% 同时区间 |')
    print('|---:|---:|---:|---:|---:|---:|')
    def bounds(z):
        return f'[{z[0]:+.3f}, {z[1]:+.3f}]'
    for r in series:
        print(f"| {r['age']:,} | {r['net']:+,} | {r['raw_pp']:+.3f} | {bounds(r['raw_interval'])} | {r['pp']:+.3f} | {bounds(r['simultaneous'])} |")
    print()
    print('两条路径使用不同的训练初态库、开局进度和仿真重启安排。差值反映整套训练配置和这两次训练的结果，不能用来单独估计重采样的作用。')
    print()
    print('[配对数据与任务分解](historyMargins72.json) · [配对复算](history_margin.py) · [窗口测试](test_history_margin.py)')
    print()


def report(root):
    assert root.resolve()==HERE
    d,_=file('historyWindow72')
    args=tuple(d[k][-1]['age']//1000 for k in ('official','risk','cool'))
    assert collect(*args)==d
    def mapping(name):
        return {x['age']//1000:x for x in d[name]}
    def raw(x):
        return f"{x['success']:,} / {x['success']/N:.3%}" if x else '—'
    def avg(x):
        return f"{x['mean']:.3%}" if x else '—'
    o,g,c=map(mapping,('official','risk','cool'))
    a=min(max(o),max(g))
    gap=g[a]['success']-o[a]['success']
    print('# AlphaNIST 五项任务测试平均成功率')
    print()
    print(f"第 {a*1000:,} 轮，两条开熵主线在相同五库上的实测成功率分别为官方 PPO **{o[a]['success']/N:.3%}**、风险重采样 **{g[a]['success']/N:.3%}**。重采样相对官方相差 {gap:+,} 局（{gap/N*100:+.3f} 个百分点）。")
    print()
    if max(o)>max(g):
        last=max(o)
        print(f"不分裂的风险重采样组开熵测至第 {max(g)*1000:,} 轮。官方 PPO 已测到第 {last*1000:,} 轮，实测成功率为 **{o[last]['success']/N:.3%}**，最近四点平均为 **{o[last]['mean']:.3%}**。两组的差值只算到共同轮次。")
    else:
        last=max(g)
        print(f"不分裂的风险重采样组已测到第 {last*1000:,} 轮，实测成功率为 **{g[last]['success']/N:.3%}**，最近四点平均为 **{g[last]['mean']:.3%}**。图中只显示两条开熵路径。")
    print()
    print('![同一五库上两条开熵路径的四点滑动平均成功率。](trainingFive72full.png)')
    print()
    print('## 实测值与滑动平均')
    print()
    print('实测列给出成功局数和五任务平均成功率。每个模型固定测 102,400 局，每项任务 20,480 局，随机采样动作，按 0.9 限幅，要求在 15 秒内完成且无安全失败。所有点复用同一套五张测试表。')
    print()
    print('每 1,000 轮取一个检查点，先对成功局数求和，再除以窗口内的总测试局数。两条曲线都从 54,000 轮的同一模型开始。前三个点分别用 1、2、3 个实测值，此后用当轮及之前三个值。之前训练配置的记录不进入任何窗口。表尾一列保留已有的关熵结果，供单独查阅，不参加滑动平均。破折号表示该轮没有对应结果。')
    print()
    print('| 训练轮次 | 窗口起点 | 官方实测 | 官方均值 | 风险重采样实测 | 风险重采样均值 | 重采样关熵收尾实测 |')
    print('|---:|---:|---:|---:|---:|---:|---:|')
    for i in range(54,max(args)+1):
        x=o.get(i)
        y=g.get(i)
        if x and y:
            assert x['start']==y['start']
        w=f"{(x or y)['start']:,}" if x or y else '—'
        print(f'| {i*1000:,} | {w} | {raw(x)} | {avg(x)} | {raw(y)} | {avg(y)} | {raw(c.get(i))} |')
    print()
    contrasts(d)
    if 85 in c:
        print('第 85,000 轮的[单独收尾](PLATEAU_OUTCOME_CN.md)从第 84,000 轮开熵模型出发，未计入图中曲线。')
        print()
    print('## 训练路径和比较范围')
    print()
    print('- 以恢复官方自适应抽样后的[第 54,000 轮](BASELINE_CN.md)为起点，原始记录留存备查。')
    print('- 绿色主线混合所有任务的开局，按预测失败风险重采样，定期更新 criticality，不做中途分裂。表中每个关熵终点都从前一千轮的开熵模型出发，单独关熵训练 1,000 轮。延长训练仍从关熵前继续。')
    print('- 各点来自同一套反复使用的测试库。窗口重叠，相邻均值相关。单条训练路径上的涨跌无法区分方法、训练随机性和执行噪声的影响。')
    print()
    print('[逐点数据和输入摘要](historyWindow72.json) · [已归档评测](training_history.py) · [滑动平均](history_window.py) · [制图](history_five_plot.py)')


if __name__=='__main__':
    report(Path(sys.argv[1]))
