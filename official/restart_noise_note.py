"""Interpret success, fixed-direction effects and noise exchange without ranking variants."""
from pathlib import Path
import sys
import numpy as np
from dense_stage_note import read,heading,row
from fixed_five import TASKS
from restart_noise_panel import NAMES8,SCALES,SEED,PLAN,PAST,verify

def report(root):
    r=read(root/'noiseSwapCheck97.json')
    verify(r)
    assert r['order']==list(NAMES8) and r['seed']==SEED and r['reps']==5000
    assert r['family']==len(r['items'])==14 and r['plan']==PLAN
    assert tuple(r['tasks'])==tuple(TASKS)
    for k,h in PAST.items():
        assert r['inputs'][k]==h
        read(root/k,h)
    f='noiseSwap97both.json'
    meta=read(root/f,r['inputs'][f])
    sig=np.array([meta['probe'][k]['sigma'] for k in ('x97ns84','x97nr88')])
    assert sig.shape==(2,8) and np.all(sig[1]>sig[0])
    names=('策略，固定起点噪声','策略，固定终点噪声','噪声，固定起点策略','噪声，固定终点策略','均摊给策略','均摊给噪声','交互')
    keys=('mean0','mean1','noise0','noise1','mean','noise','interaction')
    def entry(v):
        if v['joint'] is None:
            return '未定'
        l,h=v['joint']
        return f"{v['pp']:+.3f} [{l:+.3f}, {h:+.3f}]"
    print('# 固定同一组动作标准差后，策略多成功多少局？\n')
    print('对照第 84 千轮起点与第 88 千轮加一倍混合初态并重开的模型。以下策略包含动作均值网络和观测归一化。仅在推理副本中互换标准差，其他参数逐个核对，9,600 个固定输入的动作均值逐位一致。八维标准差分别增大了 '+ '、'.join(f'{v:.1%}' for v in sig[1]/sig[0]-1)+'。')
    for j,q in enumerate(SCALES):
        tag=['原倍率','六成倍率'][j]
        print('\n## '+tag+'\n')
        xs=[r['items'][q+'_'+k] for k in keys]
        yes=all(v['joint'] and v['joint'][0]>0 for v in xs[:2])
        assert yes==r['passes'][q]
        net=int(xs[4]['net']+xs[5]['net'])
        assert net==(94,157)[j]
        print(f"固定起点和终点标准差向量，换策略分别多成功 {xs[0]['net']:.0f}、{xs[1]['net']:.0f} 局。"+('两项同时区间都在零以上。' if yes else '还不能确认两种固定噪声下策略都提升。')+f"策略和噪声一起从起点换到终点，净增 {net} 局。\n")
        heading(['策略','噪声来源','成功率','失败','安全失败','超时'])
        for k,(s,d) in zip(NAMES8[j*4:j*4+4],[('起点','起点'),('终点','起点'),('起点','终点'),('终点','终点')],strict=True):
            h=r['totals'][k]
            y=h['success']
            row([s,d,f'{y/102400:.4%}',102400-y,sum(h['safety']),sum(h['timeout'])])
        print()
        heading(['替换项','净增成功数','成功率差（百分点）与同时区间','安全失败减少','超时减少'])
        for name,v in zip(names,xs,strict=True):
            a,b,c=np.array(v['parts']).sum(1)
            assert a==v['net'] and a+b+c==0
            row([name,f'{a:+.1f}',entry(v),f'{-b:+.1f}' if b else '0.0',f'{-c:+.1f}' if c else '0.0'])
        print()
        heading(['两种顺序的平均','大齿轮','16 毫米销','12 毫米销','8 毫米杆','RJ45'])
        for name,v in zip(names[4:6],xs[4:6],strict=True):
            row([name,*[f'{u:+.1f}' for u in v['parts'][0]]])
    print('\n均摊是两个替换顺序的平均，交互为固定终点噪声与固定起点噪声的策略差之差。每格 102,400 局。按 25 个库和任务组合等权，组合内按初态槽同步配对重抽 5,000 次，14 项同时 95% 区间。分任务数字仅作描述。')
    print('\n这一比较包含续训、加份、重开和训练随机性的共同影响。两端的原噪声和六成噪声成绩在设计前已知，区间仅覆盖固定训练轨迹的评测误差。对照外推需新训练和独立初态验证。')
    print('\n[预先登记的交叉对照](RETURN_NOISE_CN.md) · [所有配对结果](noiseSwapCheck97.json) · [模型校验](noiseSwap97both.json)')

if __name__=='__main__':
    report(Path(sys.argv[1]))
