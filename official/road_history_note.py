"""Rebuild absolute trends, slot intervals, leave-one-out checks and task contributions."""
from pathlib import Path
import numpy as np
import json,sys
from road_history import effects,digest,ORDER,AGES

NAME={'A':'动态时点','F':'提前四步','DR':'提前八步','D':'从头开局','CR':'超力加权重开'}


def render(root,mode):
    f='roadHistory117'+mode+'.json'
    d=json.loads((root/f).read_bytes())
    methods=tuple(d['methods'])
    ages=tuple(d['ages'])
    assert all(digest(root/k)==h for k,h in d['inputs'].items())
    assert d['trials']==102400 and d['slots']==37530 and d['reps']==5000
    assert d['family']==len(methods)*3 and d['tasks'][-1]=='rj45'
    assert ages==AGES[:len(ages)] and methods==ORDER[:len(methods)]
    n=d['trials']
    scale=n/100
    vals=np.asarray(d['counts'])
    series=vals[0].sum(0)
    t=effects(series/scale,ages,methods)
    for k,num in t.items():
        assert abs(num-d['items'][k]['pp'])<1e-10
    w=np.asarray(d['window'])
    np.testing.assert_array_equal(w,vals.reshape(3,5,-1,4,len(methods)).mean(3))
    wins=w[0].sum(0)
    lift=w[:,:, -1]-w[:,:,0]
    assert np.all(lift.sum(0)==0)
    left=np.asarray(d['slope_cases_without'])
    labels=[k for k in NAME if k in methods]
    def interval(k):
        v=d['items'][k]
        a,b=np.array(v['joint'])*scale
        return f"{v['pp']*scale:+.2f} [{a:+.2f}, {b:+.2f}]"
    def group(r):
        print('| '+' | '.join(r)+' |')
    def head(*v):
        group(v)
        group(['---']*len(v))
    print(f'# 第 {ages[0]}–{ages[-1]} 千轮的训练趋势复核')
    print()
    print('四组都使用相同的加七倍初态库。从头开局组每次从第一步开始，其余三组能从存档重试。原推理噪声，按相同五库、初态和道号配对，每点 102,400 局。')
    if 'CR' in methods:
        print('另列超力加权重开组作参照。它在每个任务内加一倍份额，给接触力超限的失败三倍计分，固定提前八步重开。它与上面四组的开局库不同。')
    print()
    print('## 看每四个检查点的平均成功率')
    print()
    print(f'![五库逐点成功率和首末窗差](roadHistory117{mode}.png)')
    print()
    head('开局方式',*[f'{a}–{a+3} 千轮' for a in ages[::4]],'平均少失败')
    for k in labels:
        i=methods.index(k)
        row=wins[:,i]
        group([NAME[k],*[f'{v/scale:.4f}%' for v in row],f'{(row[-1]-row[0])/(n-row[0])*100:+.2f}%'])
    print()
    print('末列按首四点的失败数作分母，比较末四点平均少失败的比例。')
    print()
    print('## 升了多少，最近还在升吗')
    print()
    print('下表按每次 102,400 局评测折算。正数表示多成功的局数。每千轮增量用全部点等权拟合。末段与前一段的比较更接近现在的变化。')
    print()
    head('开局方式','末段减首段','末段减上段','每千轮增量','删一点后每千轮增量范围')
    for k in labels:
        u=left[:,methods.index(k)]
        group([NAME[k],*[interval(k+'_'+v) for v in ('gain','recent','slope')],f'{u.min():+.2f} 至 {u.max():+.2f}'])
    print()
    print(f"方括号是 {d['family']} 项同时 95% 区间。在库和任务组成的 25 层内，从 37,530 个初态配对重抽 5,000 次。每个初态保留所有重复试次、组别和轮次。每层按当次试次数归一，25 层等权。种子 {d['seed']}，临界倍数 {d['critical']:.5f}。末列每次删去同一轮次后重算斜率，显示单点对结论的影响。")
    print()
    print('## 首末两段，每次评测多成功多少局')
    print()
    head('开局方式','大齿轮','16 毫米销','12 毫米销','圆杆','RJ45','合计')
    for k in labels:
        v=lift[0,:,methods.index(k)]
        group([NAME[k],*[f'{u:+.2f}' for u in v],f'{v.sum():+.2f}'])
    print()
    print('这些是已有曲线的回顾，选组和选窗都看过部分结果。区间反映所测初态的波动，未计入换训练种子或事后选组的影响。单条曲线的斜率不能直接外推，也不能证明两组的斜率有差异。')
    print()
    print(f'可核对[逐轮计数与区间]({f})、[配对复算](road_history.py)和[十万轮后的预定比较](ROAD_PLAN_CN.md)。')


if __name__=='__main__':
    render(Path(sys.argv[1]),sys.argv[2])
