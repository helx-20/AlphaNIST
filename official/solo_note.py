"""Predeclared first-segment contrasts for the zero-copy attribution experiment."""
from pathlib import Path
import json,sys
import numpy as np
from state_risk import digest
from solo_stats import CODES,AGES,EFFECTS,NAMES,ORDER,contrast,SEED
from solo_panel import tag,PLAN
from fixed_five import TASKS,STAMP

DISPLAY=('大齿轮','16 毫米方销','12 毫米方销','8 毫米圆杆','RJ45')
LABEL=('J−J₀','E−P','回拉交互','建议交互','I−I₀','J₀−I₀','J₀−P','I₀−P','J−I','J−P')
assert len(LABEL)==len(EFFECTS)


def tables(d):
    n=d['trials']
    assert d['family']==50 and d['seed']==SEED and d['replicates']==5000
    assert tuple(d['methods'])==CODES and tuple(map(tuple,d['order']))==ORDER
    assert set(d['items'])==set(NAMES)
    counts=np.array(d['counts'])
    assert counts.shape==(3,5,24) and counts.min()>=0 and counts.dtype.kind in 'iu'
    assert np.all(counts.sum(0)==n//5)
    est=contrast(counts[0].sum(0)*(100./n))
    for k,v in d['items'].items():
        assert abs(v['pp']-est[k])<1.e-10
        if v['joint'] is None:
            assert v['se']<=1.e-11 and v['direction']=='undefined'
        else:
            l,h=v['joint']
            np.testing.assert_allclose([l,h],v['pp']+d['critical']*v['se']*np.array([-1.,1.]),atol=1.e-12)
            assert v['direction']==('positive' if l>0 else 'negative' if h<0 else 'unresolved')
    y=counts.reshape(3,5,6,4)
    b=np.array(d['switches'])
    assert b.shape==(4,5,3,3) and b.min()>=0 and b.dtype.kind in 'iu'
    for i,k in ((3,2),(5,3)):
        np.testing.assert_array_equal(b.sum(k),y[:,:,i,:].transpose(2,1,0))
    positive=lambda k:d['items'][k+'_mean']['direction']=='positive'
    assert d['added_split']==positive('J_J0')
    assert d['solo_gain']==(positive('J0_I0') and positive('J0_P'))
    return y,b


def render(d):
    y,b=tables(d)
    assert d['plan']==PLAN and d['manifest']==STAMP and d['slots']==37530
    assert d['trials']==102400 and tuple(d['tasks'])==TASKS and d['steps_per_arm']==1048576000
    assert len(d['receipts'])==4
    for m in ('solozero','solostep'):
        for n in (36,4000):
            z=d['receipts'][f'Renew{m.capitalize()}S74U{n}.json']
            assert z['steps']==8192*32*n and z['potential']>0 and z['copies']==0
            assert len(z['ranks'])==2 and sum(t['steps'] for t in z['ranks'])==z['steps']
            if n==4000:
                assert z['model']==d['totals'][tag(m,76)]['sha']
    for i,(m,a) in enumerate(ORDER):
        v=d['totals'][tag(m,a)]
        assert v['success']==y[0,:,i//4,i%4].sum()
        assert all(v[k]==y[j,:,i//4,i%4].tolist() for j,k in enumerate(('by_task','safety','timeout')))
    def show(k,t='mean'):
        v=d['items'][f'{k}_{t}']
        ci=v['joint']
        s=f"{v['pp']:+.4f}"
        return s+(f" [{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci is not None else '（无可估区间）')
    main=d['items']['J_J0_mean']['direction']
    answer=dict(positive='全维反馈下，分裂组成功率更高。',negative='全维反馈下，分裂组成功率更低。',
                unresolved='全维反馈下，尚未分清分裂能否提高成功率。',undefined='两组差异的区间无法估计。')[main]
    lines=['# 同样跟随建议目标，分裂带来多少额外成功？','',
           f"**{answer}** 73–76 千轮四个点，J 减 J₀ 平均为 {show('J_J0')} 个百分点，折合每次测试 {d['items']['J_J0_mean']['pp']*1024:+.1f} 局。",
           f"不分裂时，跟随建议目标相对仅回拉为 {show('J0_I0')}，相对常规续训为 {show('J0_P')} 个百分点。"+
           ('两项同时区间下界都大于零。' if d['solo_gain'] else '两项未同时达到预定的正收益条件。'),
           '', '这是看到 J 的首个测试点后登记的[探索性对照](AIM_SOLO_CN.md)。它只回答同一组训练种子下的前四千轮表现。八点试验的结论另见[主报告](AIM_RESULT_CN.md)。',
           '', '## 六条曲线','',
           'P 和 E 不加反馈，I₀ 和 I 拉回起点，J₀ 和 J 跟随起点建议。每对的前者不分裂，后者按动作选源分裂。测试时只用策略。每格为同一五库 102,400 局的成功率，四个检查点等权。','']
    def row(*values):
        lines.append('| '+' | '.join(map(str,values))+' |')
    def head(*titles):
        row(*titles)
        row('---',*['---:']*(len(titles)-1))
    head('组别',*(f'{t} 千轮' for t in AGES),'四点平均')
    for m,x in zip(('P','E','I₀','I','J₀','J'),(0,1,4,2,5,3),strict=True):
        success=y[0,:,x,:].sum(0)/1024
        row(m,*(f'{v:.4f}%' for v in (*success,success.mean())))
    lines.extend(['','## 同一批测试初态上的差值','',
                  '以下均为成功率差，单位为百分点。逐点列估计，四点平均列估计和同时 95% 区间。50 项同时区间均保存在[逐项统计](soloFull76.json)。',''])
    head('比较',*AGES,'四点平均和区间')
    for name,k in zip(LABEL,EFFECTS,strict=True):
        row(name,*(f"{d['items'][f'{k}_{t}']['pp']:+.4f}" for t in AGES),show(k))
    lines.extend(['','分裂在正目标下的作用 J−J₀ 等于下面三项之和。正交互表示加上该项后，分裂相对不分裂的差值增大。',
                  '',f"- 没有回调时 E−P 为 {show('E_P')}。",
                  f"- 加入回拉后的变化 (I−E)−(I₀−P) 为 {show('pull')}。",
                  f"- 从回到起点改为跟随建议后的变化 (J−I)−(J₀−I₀) 为 {show('advice')}。",
                  '','## 同一初态上的成败互转','',
                  '下表按四个检查点平均，方向从不分裂 J₀ 到分裂 J。前两列之差等于净增成功数，后三列之和为零。安全失败优先计入，纯超时单列。分项仅作描述。',''])
    head('任务','失败转成功','成功转失败','净增成功','安全失败变化','纯超时变化')
    def moves(name,table):
        gain,loss=table[1:,0].sum(),table[0,1:].sum()
        change=table.sum(0)-table.sum(1)
        assert gain-loss==change[0] and sum(change)==0
        row(name,f'{gain:.2f}',f'{loss:.2f}',*(f'{v:+.2f}' for v in change))
    for name,table in zip(DISPLAY,b.mean(0),strict=True):
        moves(name,table)
    moves('合计',b.sum(1).mean(0))
    lines.extend(['','## 核对与限制','',
                  '两条新线均从 72,000 轮恢复，各走 1,048,576,000 步。36 轮短测和 4,000 轮正式训练仍有可选名额，实际借道、副本步数和配对附加项均为零。所有组沿用原动作噪声，七关节限幅系数 0.9，15 秒内成功且无安全失败计为成功。',
                  '',f"按五库与五任务分 25 层，各层内按初态槽重抽，同槽的道、六条曲线与四个点一并保留。共 37,530 个槽，种子 {SEED}，重抽 5,000 次。各层用当次分母，25 层等权。50 项取最大绝对标准化偏差的 95% 分位数 {d['critical']:.6f}。",
                  '','区间描述更换测试初态的不确定性。分裂会改变后续开局和风险表，比较包含这条影响路径。单次训练不能估计更换训练种子后的波动，四点也不用于判断提速。'])
    return '\n'.join(lines)


if __name__=='__main__':
    assert len(sys.argv)==2
    root=Path(sys.argv[1])
    d=json.loads((root/'soloFull76.json').read_bytes())
    for k,h in d['files'].items():
        assert Path(k).name==k and digest(root/k)==h
    print(render(d))
