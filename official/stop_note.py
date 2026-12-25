"""Display feasible fixed and causal decisions separately from retrospective gains."""
from stop_verify import load,AXES,CAPS,REFS


def pc(x):
    return f'{100*x:+.3f}%'


def entry(u):
    if u['same']:
        return '逐对相同'
    lo,hi=u['joint']
    return f"{100*u['value']:+.3f} [{lo*100:+.3f}, {hi*100:+.3f}]"


def note(x):
    stats=x['stats']
    verdict='未通过统计检查，暂停方向判断'
    if stats['valid']:
        passed='、'.join(stats['passed'])
        verdict=f'上限 {passed} 份满足优先试训条件' if passed else '两档都没有满足优先试训条件'
    lines=['# 按当时存活数决定是否继续保留两路','',f'**{verdict}。**']
    add=lines.append
    add('用前 96 个双卡批确定各自的固定边界、回归系数和每步代价，后 192 批只评估。分裂时读取开局权重、局龄、离下个 PPO 更新的步数、预测节省和剩余长度。之后每到边界只增加一条信息，即还剩几路在跑。')
    add('')
    add('## 预先锁定的决策')
    add('')
    add('|每卡每次上限|第一段样本对|后两段样本对|固定对照用第几处边界|每步代价|')
    add('|---:|---:|---:|---:|---:|')
    for c,d in x['detail'].items():
        add(f"|{c}|{d['train']:,}|{d['test']:,}|{d['fixed']}|{d['model']['price']:.4f}|")
    add('')
    add('第一个边界在分裂后 8、16、24 或 32 步，之后两次相隔 32 步。固定方案用第一段原始梯度乘积最小的边界。动态方案从第三个边界往前拟合，对比当场释放与继续执行后面的规则。两种尺度都沿用同一方案。')
    add('')
    if stats['valid']:
        add('## 用当时信息选择的结果')
        add('')
        add('以下按相同仿真步数估计策略梯度方差相对同表不分裂的变化。负值表示方差较低。固定分母指沿用当前 Adam 对各参数的缩放。')
        add('')
        add('|上限|尺度|完整分裂|固定边界|动态决策|')
        add('|---:|---|---:|---:|---:|')
        axes=['原始梯度','固定分母']
        for i,c in enumerate(CAPS):
            for j,b in enumerate(axes):
                cost=stats['costs'][i]
                ref=stats['unsplit'][j]
                a,f,h=[pc(cost[k][j]/ref-1) for k in (0,1,2)]
                add(f'|{c}|{b}|{f}|{h}|{a}|')
        add('')
        add('下表均为动态减对应基准，再除以同一批不分裂的乘积。单位是百分比，方括号为 12 项同时 95% 区间。')
        add('')
        add('|上限|所减基准|原始梯度|固定分母|')
        add('|---:|---|---:|---:|')
        for c in CAPS:
            for k,name in zip(REFS,('完整分裂','固定边界','不分裂'),strict=True):
                z=stats['rows'][c][k]
                add(f"|{c}|{name}|{entry(z['raw'])}|{entry(z['adam'])}|")
        add('')
        add(f"两个留出段各重抽 96 个双卡批，段内所有方案共用索引。每次重算开局数、成本与方差，10,000 次重抽的临界倍数 {stats['critical']:.5f}。同一上限下，原始三项的区间上端均须低于零，固定分母的三项均无明确反向。")
    else:
        add(f"未给出区间，原因记录为 `{stats['reason']}`。")
    add('')
    add('## 到达各处边界的路径对')
    add('')
    add('|上限|边界|进入本段|两路都已结束|释放|其中仅一路存活|其中两路存活|继续保留|')
    add('|---:|---:|---:|---:|---:|---:|---:|---:|')
    for c,d in x['detail'].items():
        for j,(n,done,stop,go,one,two) in enumerate(d['flow'],1):
            add(f'|{c}|{j}|{n:,}|{done:,}|{stop:,}|{one:,}|{two:,}|{go:,}|')
    add('')
    add('第三处仍继续的保留到终局。每次决定释放后才等概率指定保留哪一路。指定的路若已结束，另一路也会释放。统计时精确平均两种抽签。')
    add('')
    add('## 知道整条轨迹时的乐观上界')
    add('')
    add('允许逐对查看未来步数和梯度，枚举合计成本与节省的取舍。表内是相对完整分裂还可节省的比例，以完整分裂的乘积为分母。不同尺度可以选不同名单。若多项同分，计数仅给出其中一个等价方案。')
    add('')
    add('|上限|尺度|最多再省|保持到终局|在边界 1 释放|在边界 2 释放|在边界 3 释放|')
    add('|---:|---|---:|---:|---:|---:|---:|')
    for c,d in x['detail'].items():
        for k,name in zip(AXES,('原始梯度','固定分母'),strict=True):
            r=d['hindsight'][k]
            change=1-r['cost']/r['all_costs'][0]
            n,three,two,one=r['counts']
            add(f'|{c}|{name}|{change*100:.3f}%|{n:,}|{one:,}|{two:,}|{three:,}|')
    add('')
    add('上界会把测量噪声也选进去，实际决策不能读取这些信息。冻结估计未改变后续重置顺序，不包含重新训练、中心估计和拟合波动。')
    add('')
    add('[登记方案](FORK_STOP_CN.md) · [完整与固定边界](SLOT_SPLIT_RESULT_CN.md) · [执行规则](stop_policy.py) · [逐批汇总与模型系数](stop80formal.json) · [区间复算](stop_verify.py)')
    return '\n'.join(lines)


if __name__=='__main__':
    print(note(load()))
