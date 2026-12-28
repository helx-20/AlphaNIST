"""Publish only aggregated selection diagnostics from frozen on-policy rollouts."""
import json,sys
from pathlib import Path
import numpy as np
from energy_stats import run,passed


def get(root):
    r=json.loads((root/'energyResults97.json').read_bytes())
    data=root/'energyGram97formal.json'
    q=run(data)
    assert r==q and r['codes']=='CBE' and r['n']==96
    pilot=json.loads((root/'energyGram97pilot.json').read_bytes())
    z=json.loads(data.read_bytes())
    assert all(x['actor']==r['actor'] and x['network']==z['network'] for x in (pilot,z))
    assert [x['index'] for x in pilot['rows']]==[977000,977001]
    assert len(r['rows'])+len(r['missing'])==24 and passed(r['rows'])==r['passed']
    return r


def render(r):
    def ci(k):
        a=r['rows'].get(k)
        if a is None:
            assert k in r['missing']
            return '方向分母非正'
        return f"{a['point']:+.2f}% [{a['lo']:+.2f}, {a['hi']:+.2f}]"
    gate=r['passed']
    a=r['audit']
    p=r['pieces']
    print('# 在四倍候选池里选一批数据，小批梯度的波动能否也减半')
    print(f"\n相对原顺序 C，交换片段后的 E 整批方差变化 **{ci('EC_sweep_variance')}**，"
          f"小批方差变化 **{ci('EC_mini_variance')}**。相对原平衡分组 B，小批均方误差变化 {ci('EB_mini_mse')}。")
    if gate['candidate']:
        print('\n通过两种尺度的减半和方向检查，可以列为实训候选。成功率还需要单独训练检验。')
    elif gate['both']:
        print('\n两种尺度的误差与方差比较通过，平均梯度方向或偏移上界检查未通过。暂不用于训练。')
    else:
        print('\n未同时达到两种尺度减半及优于 B 小批误差的要求。暂不用于训练。')
    print('\n## 每次取一组的波动')
    print('\n固定第 84,000 轮的同一模型。每个双卡池先预跑 352 步，随后连续采四段。'
          '每次各卡选 4,096 条 32 步片段，保留原始回报、动作、权重和时序。'
          '比较原时间顺序 C、平衡分组 B、从 B 出发降低小批预计误差的 E。'
          '所有打乱均独立于选数。没有执行优化器。\n')
    print('| 取法 | 换池 | 同池选哪一组 | 整批 | 给定组后打乱 | 小批合计 | 实抽第一小批 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for j,m in enumerate('CBE'):
        print('| '+m+' | '+' | '.join(f"{p[k][j]:.6g}" for k in ('between','within','sweep','shuffle','mini','observed'))+' |')
    print(f"\n整批为前两项之和，小批合计再加上打乱贡献。每卡按实际入选组重新标准化，"
          "分别从逐行平方和计算均匀不放回抽四分之一的条件方差，两卡合计后除以四。"
          f"整批按原存档行直接反传，与四小批反传的均值相核，最大相对差 {a['peak_grad_gap']:.3g}。")
    print('\n## 误差与平均方向')
    print('\n方差和误差变化都除以该尺度下相应对照的方差。误差额外计入相对对照的均值偏移平方。'
          '整批与小批共用整批异池内积估出的均值偏移。\n')
    print('| 比较 | 整批方差 | 整批误差 | 小批方差 | 小批误差 | 实抽首小批方差 |')
    print('|---|---:|---:|---:|---:|---:|')
    for m in ('EC','EB','BC'):
        print(f'| {m[0]} 对 {m[1]} | '+' | '.join(ci(m+'_'+k) for k in
              ('sweep_variance','sweep_mse','mini_variance','mini_mse','draw_variance'))+' |')
    print('\n| 比较 | 偏移平方 | 逐池平方均值 | 沿对照平均梯度的投影倍率减一 |')
    print('|---|---:|---:|---:|')
    for m in ('EC','EB','BC'):
        print(f'| {m[0]} 对 {m[1]} | '+' | '.join(ci(m+'_'+k) for k in ('bias2','bound','projection'))+' |')
    print('\n前两列均除以对照整批方差。第一列按异池乘积扣除抽样贡献，可以略小于零，'
          '真值接近零时区间可能不准。第二列先求各池四组平均向量的差再平方、再跨池平均，'
          '其总体值给出第一列的上界。第三列只量与对照同向的分量。')
    print('\n## 哪些片段没有机会入选')
    print(f"\nE 每次平均替换 {a['average_replaced']:.1f} / 4,096 列。"
          f"所有交换后的预计误差之和为原来的 {a['relative_Q']*100:.2f}%。"
          "每次交换保留失败终止数，允许四份候选之间重复。四份名单均匀抽一份，入选机会由出现次数决定。\n")
    print('| 入选概率 | 片段数 | 失败终止数 | 失败行权重和 | 共同分母下行平方和份额 |')
    print('|---|---:|---:|---:|---:|')
    for k in range(5):
        print(f"| {k}/4 | {a['count'][k]:,} | {sum(a['failed'][k]):,} | {sum(a['mass'][k]):,.2f} | "
              f"{100*a['energy'][k]/sum(a['energy']):.2f}% |")
    f=np.array(a['failed'])
    w=np.array(a['mass'])
    assert f.shape==w.shape==(5,5) and f.sum()==np.arange(5)@f.sum(1)
    frac=lambda x,y:f'{100*x/y:.2f}%' if y>0 else '无记录'
    print('\n| 任务 | 零机会的失败数占比 | 零机会的失败权重占比 | 每组预期失败数相对 B |')
    print('|---|---:|---:|---:|')
    for j,m in enumerate(('大齿轮','16 毫米销','12 毫米销','8 毫米杆','RJ45')):
        y=f[:,j].sum()
        print(f'| {m} | {frac(f[0,j],y)} | {frac(w[0,j],w[:,j].sum())} | {frac(np.arange(5)@f[:,j],y)} |')
    print(f"\n对 {len(r['rows'])} 个可估计量按 96 个双卡池整体留一，10,000 次共同高斯乘子，"
          f"95% 同时临界值 {r['critical']:.5f}。"
          "以上只检验固定策略的梯度。E 的入选率不等，不能声称严格无偏。")
    print('\n[登记](ENERGY_PLAN_CN.md) · [短测](energyGram97pilot.json) · [正式池](energyGram97formal.json) · [统计](energyResults97.json)')


if __name__=='__main__':
    render(get(Path(sys.argv[1])))
