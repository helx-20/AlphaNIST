"""Audit the published pool summaries before rendering the fixed 44 comparisons."""
import json
import sys
from pathlib import Path

import numpy as np
from subset_config import METHODS, FORMAL, PILOT, TUNING, REPS, STATS_SEED
from subset_stats import run, passed


def get(root):
    r=json.loads((root/'subsetResults97.json').read_bytes())
    path=root/'subsetGram97formal.json'
    assert run(path)==r
    assert r['n']==len(FORMAL)==96 and r['codes']=='CBX' and r['audit']['settings']==TUNING
    assert len(r['rows'])+len(r['missing'])==44 and passed(r['rows'])==r['passed']
    assert r['seed']==STATS_SEED and r['draws']==REPS
    raw=json.loads(path.read_bytes())
    for part,idx in (('pilot',PILOT),('formal',FORMAL)):
        data=json.loads((root/f'subsetGram97{part}.json').read_bytes())
        assert data['part']==part and data['methods']==list(METHODS)
        assert data['actor']==r['actor'] and data['network']==raw['network']
        assert [x['index'] for x in data['rows']]==list(idx)
        assert data['gpu']==raw['gpu']
        assert all(x['parameter']==raw['rows'][0]['parameter'] and x['lr']==raw['rows'][0]['lr']
                   for x in data['rows'])
    return r


def render(r):
    a=r['audit']
    g=r['pieces']['gradient']
    u=r['pieces']['update']
    gate=r['passed']
    assert gate==passed(r['rows'])
    assert len(r['rows'])+len(r['missing'])==44
    used=set()

    def ci(key):
        assert key not in used
        used.add(key)
        q=r['rows'].get(key)
        if q is None:
            assert key in r['missing']
            return '不可估'
        v=[q[k] for k in ('point','lo','hi')]
        return f'{v[0]:+.3f}% [{v[1]:+.3f}, {v[2]:+.3f}]'

    def show(key):
        return '通过' if gate[key] else '未通过'

    def table(head,cols):
        print('\n| '+head+' |')
        print('|---|'+'---:|'*cols)

    def line(name,items):
        print('| '+name+' | '+' | '.join(items)+' |')

    def change(n,d):
        return f'{100*(n/d-1):+.2f}%' if d>0 else '不可估'

    def ratio(n,d):
        return f'{100*n/d:.2f}%' if d>0 else '无记录'

    def rel(k):
        x=r['rows'][k]
        return f"{x['point']:+.2f}% [{x['lo']:+.2f}, {x['hi']:+.2f}]"

    print('# 从四倍数据中选一份，能否让一次训练更新更稳定？')
    print(f"\n与按原顺序取数据相比，新选法的整批梯度方差变化 **{rel('XC_sweep_variance')}**，"
          f"首小批梯度方差变化 **{rel('XC_mini_variance')}**，"
          f"做完 20 步后策略参数增量的方差变化 **{rel('adam_XC_variance')}**。")
    if gate['candidate']:
        print('\n各项实训条件均通过。它可以列入训练候选，还需单独测成功率。')
    else:
        print('\n没有通过全部实训条件，暂不进入长训。')
    print('\n## 实训条件')
    table('同时区间的要求 | 结果',1)
    for k,t in [('sweep','整批方差与均方误差各降超 50%'),
                ('mini','首小批方差与均方误差各降超 50%'),
                ('below_balance','首小批均方误差低于平衡组'),
                ('projection','平均梯度沿原方向的倍率高于 0.90'),
                ('bound','整批偏移平方的逐池上界低于原整批方差的 5%'),
                ('update','参数增量方差与均方误差均低于两种对照'),
                ('update_projection','平均参数增量沿原方向的倍率高于 0.90')]:
        line(t,[show(k)])
    print(f"\n另查参数端四项是否也都下降超过 50%，结果为{show('update_half')}。"
          '未通过表示证据未达到登记的门槛。')
    print('\n## 同一池取哪份，取出后怎样打乱')
    print('\n固定第 84,000 轮模型和训练库，另采 96 个双卡池。每卡先运行 352 步，再收四段 32 步的轨迹。'
          '原顺序 C、平衡分组 B 和新选法 X 都从每卡 16,384 个片段中取 4,096 个。'
          '四个组号等概率，双卡同步选组。这里把四组逐一计算。每个片段内的动作、回报和自举均保留。')
    table('每次选取 | 换池 | 同池选组 | 整批 | 组内打乱 | 首小批合计 | 实抽首小批',6)
    for j,m in enumerate('CBX'):
        line(m,(f'{g[k][j]:.6g}' for k in ('between','within','sweep','shuffle','mini','observed')))
    print(f"\n按每个入选组实际标准化并反传。整批与四小批反传均值的最大相对误差为 {a['peak_grad_gap']:.3g}。"
          '整批方差等于换池项加选组项。再加给定名单后均匀无放回打乱的条件方差，得到首小批方差。'
          '最后一列直接使用各次打乱抽到的首小批。')
    table('比较 | 整批方差 | 整批误差 | 首小批方差 | 首小批误差 | 实抽首小批方差',5)
    for m in ('XC','XB','BC'):
        line(m[0]+' 对 '+m[1],(ci(m+'_'+k) for k in
             ('sweep_variance','sweep_mse','mini_variance','mini_mse','draw_variance')))
    table('比较 | 偏移平方 | 逐池上界 | 投影倍率减一 | 正交偏移平方',4)
    for m in ('XC','XB','BC'):
        line(m[0]+' 对 '+m[1],(ci(m+'_'+k) for k in ('bias2','bound','projection','orthogonal')))
    print('\n方差与均方误差比较均以该列对应的对照方差为分母。均方误差计入相对对照的均值偏移平方。'
          '梯度偏移平方、逐池上界和正交偏移平方都除以对照整批方差。逐池上界取每池四组均值之差的平方再做平均。'
          '投影倍率等于新均值与对照均值的内积除以对照均值平方范数。')
    print('\n## 完成 20 步 PPO 更新后')
    print('\n每个组从同一模型、学习率和 Adam 状态出发，以两个独立的打乱顺序各做一次更新，每次做完都恢复。'
          '同组的三种方法共享排列。以下只统计策略参数的累计变化。')
    table('方法 | 换池 | 同池选组 | 打乱 | 一次更新总方差',4)
    for j,m in enumerate('CBX'):
        line(m,(f'{u[k][j]:.7g}' for k in ('pool','group','permutation','variance')))
    print('\n用两次增量之差的平方范数除以二估打乱项 W。两次平均仍含打乱波动，选组项扣掉 3W/8，换池项扣掉 W/8。'
          '三项之和核回单次更新的方差。')
    table('比较 | 换池差 | 选组差 | 打乱差 | 总方差变化 | 均方误差变化',5)
    for m in ('XC','XB'):
        line(m[0]+' 对 '+m[1],(ci('adam_'+m+'_'+k) for k in ('pool','group','permutation','variance','mse')))
    print(f"\n上表前三列共用各自对照的总方差作分母，可以相加。B 相对 C 的更新总方差变化为 {ci('adam_BC_variance')}。")
    table('参数增量 | 偏移平方 | 投影倍率减一 | 正交偏移平方',3)
    for m in ('XC','XB'):
        line(m[0]+' 对 '+m[1],(ci('adam_'+m+'_'+k) for k in ('bias2','projection','orthogonal')))
    print('\n两项平方均除以对照的增量总方差。各表均值内积都用不同池的乘积估计。'
          '偏移平方估计可以略小于零，真值靠近零时一阶区间可能不够准确。'
          '投影分母在全样本或任一次留一中非正的方向不作判定。')
    assert used==set(r['rows'])|set(r['missing'])
    print('\n## 哪些片段入选')
    print(f"\nX 每个名单平均替换 B 的 {a['average_replaced']:.1f} / 4,096 个片段。"
          '一个名单内没有重复，四个名单可以重叠。用四份名单合计，按全池统一标准化计算的行梯度平方和'
          f"为原来的 {100*a['power_fraction']:.2f}%。")
    table('入选概率 | 片段数 | 失败终止数 | 失败终止权重和 | 共同标准化下的行平方和份额',4)
    for k in range(5):
        line(f'{k}/4',[f"{a['count'][k]:,}",f"{sum(a['failed'][k]):,}",f"{sum(a['mass'][k]):,.2f}",
                       ratio(a['energy'][k],sum(a['energy']))])
    print('\n失败权重按片段内所有失败终止行相加，每组分别限制以下两项与 B 的相对差在 1% 内。')
    table('四份名单汇总 | B | X | 变化',3)
    for k,s in enumerate(('失败权重和','片段失败权重平方和')):
        c,x=a['before'][k],a['after'][k]
        line(s,[f'{c:,.3f}',f'{x:,.3f}',change(x,c)])
    print('\n## 按入选组重新标准化后的行平方和')
    q=a['account']
    x=np.asarray(q['counts'])
    z=x.sum((1,2))
    np.testing.assert_allclose(z,q['totals'])
    assert (z[:,0]==r['n']*2*4*4096*32).all()
    assert (x[:,1,:,1].sum(1)==np.sum(a['failed'])).all()
    for j in range(3):
        assert abs(x[j,1,:,2].sum()-a['before' if j<2 else 'after'][0])<1e-6
    table('片段内首次可见终止 | C 行数 | X 行数 | C 行平方和占比 | X 行平方和占比 | 对 C 总量的变化贡献',5)
    for k,s in enumerate(('成功','失败','段内未见终止')):
        y=x[:,k].sum(1)
        line(s,[f'{int(y[0,0]):,}',f'{int(y[2,0]):,}',ratio(y[0,-1],z[0,-1]),ratio(y[2,-1],z[2,-1]),
                f"{q['portion'][k]*100:+.2f}%"])
    np.testing.assert_allclose([sum(q['portion']),q['weighted']+q['rest']],z[2,-1]/z[0,-1]-1,atol=1.e-10)
    print(f"\nX 对 C 的行梯度平方和变化 {change(z[2,-1],z[0,-1])}。按两种替换顺序取平均，"
          f"归一化权重乘优势的平方和贡献 {q['weighted']*100:+.2f} 个百分点，"
          f"每单位这一平方和对应的梯度强度贡献 {q['rest']*100:+.2f} 个百分点。"
          '后一项包含动作得分、熵和它们与优势的相关性。未见终止的行不推断最终成败。'
          '行平方和用于解释打乱项，不能把它当成整批方差。')
    f=np.asarray(a['failed'])
    w=np.asarray(a['mass'])
    assert f.shape==w.shape==(5,5)
    table('任务 | 没有入选机会的失败数占比 | 对应失败终止权重占比 | X 相对 B 预期失败数变化 | X 对 C 的行平方和变化',4)
    for j,s in enumerate(('大齿轮','16 毫米销','12 毫米销','8 毫米杆','RJ45')):
        c,_,b=x[:,:,j,-1].sum(1)
        line(s,[ratio(f[0,j],f[:,j].sum()),ratio(w[0,j],w[:,j].sum()),
                change(x[2,1,j,1],x[1,1,j,1]),change(b,c)])
    print(f"\n按双卡池整体留一，对 44 项中 {len(r['rows'])} 个可估量同时校正。"
          f"共同抽取 10,000 组高斯乘子，95% 临界值为 {r['critical']:.5f}。"
          'X 对不同片段的入选概率不同，保持失败次数和权重统计仍不能保证梯度无偏。'
          '本次只测冻结起点的一次更新，不衡量长期成功率。')
    print('\n[方案](SUBSET_PLAN_CN.md) · [双卡短测](subsetGram97pilot.json) · '
          '[正式池](subsetGram97formal.json) · [统计](subsetResults97.json)')


if __name__=='__main__':
    render(get(Path(sys.argv[1])))
