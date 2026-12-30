"""Single-seed trajectories. Positive estimates and positive simultaneous lower bounds are distinct."""
from pathlib import Path
import numpy as np
import json,sys,hashlib
from road_stats import CODES,PAIRS,NATIVE,SCALE,contrast

NAME={'P':'原库','DR':'提前八步','A':'动态时点'}


def read(root,mode):
    f='roadFull117'+mode+'.json'
    scaled=mode=='scale'
    d=json.loads((root/f).read_bytes())
    assert d['family']==18 and d['scaled'] is scaled and tuple(d['codes'])==CODES
    assert d['seed']==(1171166 if scaled else 117116) and d['draws']==5000
    ages=SCALE if scaled else NATIVE
    assert tuple(d['ages'])==ages and d['slots']==37530 and d['trials']==102400
    assert len(d['inputs'])==len(ages)
    for n,h in d['inputs'].items():
        assert hashlib.sha256((root/n).read_bytes()).hexdigest()==h
    data=np.array(d['counts'])
    assert data.shape==(3,5,len(ages),3) and np.all(data.sum(0)==20480)
    wins=data[0].sum(0)
    point=contrast(wins/1024,scaled)
    assert point.keys()==d['items'].keys()
    for k,u in point.items():
        item=d['items'][k]
        assert abs(item['pp']-u)<1.e-10
        lo,hi=item['joint']
        assert abs((lo+hi)/2-u)<1.e-10 and abs((hi-lo)/2-item['se']*d['critical'])<1.e-10
        assert item['direction']==('positive' if lo>0 else 'negative' if hi<0 else 'unresolved')
    w=np.asarray(d['window'])
    np.testing.assert_allclose(w,data.reshape(3,5,5,-1,3).mean(3))
    for m in CODES:
        ok=all(d['items'][m+'_'+k]['joint'][0]>0 for k in ('gain','slope'))
        assert d['status'][m]==dict(improved=ok,still_growing=ok and d['items'][m+'_recent']['joint'][0]>0)
    for l,r in PAIRS:
        m=l+'_'+r
        ok=all(d['items'][m+'_'+k]['joint'][0]>0 for k in ('all','late'))
        assert d['status'][m]==dict(advantage=ok,expanded=ok and d['items'][m+'_change']['joint'][0]>0)
    return f,d,w,wins


def render(root,mode):
    f,d,w,wins=read(root,mode)
    scaled=d['scaled']
    segment='检查点' if scaled else '四点平均'
    first='100' if scaled else '97–100'
    last='116' if scaled else '113–116'
    prior='112' if scaled else '109–112'
    noise='六成推理噪声' if scaled else '原推理噪声'
    def row(*args):
        print('| '+' | '.join(args)+' |')
    def header(*args):
        row(*args)
        row(*(['---']*len(args)))
    def interval(key,name):
        q=d['items'][key+'_'+name]
        lo,hi=q['joint']
        p=5 if name=='slope' else 4
        return f"{q['pp']:+.{p}f} [{lo:+.{p}f}, {hi:+.{p}f}]"
    print(f'# 从十万轮续训至 11.6 万轮，{noise}下的表现')
    print()
    print(f'每点五库 102,400 局。表中每列取{segment}，后续差值配对同一初态和试次。')
    if scaled:
        print('推理时把各模型自己的八维动作标准差乘 0.6。使用同一张卡，逐张量核对策略，并在 9,600 个固定输入上核对动作均值。稀疏点不能代表相邻四千轮的均值。')
    else:
        print('比较各自从十万轮接着练的三组。每段四千轮，独立 36 轮短测，正式段从原父模型重新载入，保持优化器、价值、学习率和风险模型。每组新增 4,194,304,000 个仿真步。')
    print('原库组每次都从头开始。两组重开使用同一份加七倍初态库，遇到合格失败后保存中途状态。固定组回到失败前八步，动态组随上一次指定重试的结果在二、四、八步间移动。评测时三组都从原始初态出发。')
    print()
    print('## 五库成功率')
    print()
    names=[str(a) for a in SCALE] if scaled else [str(a)+'–'+str(a+3) for a in NATIVE[::4]]
    header('开局方式',*[v+' 千轮' for v in names])
    wm=w[0].sum(0)
    for i,m in enumerate(CODES):
        row(NAME[m],*[f'{v/1024:.4f}%' for v in wm[:,i]])
    print()
    peak,j=np.unravel_index(wins.argmax(),wins.shape)
    best=wins[peak,j]
    print(f"全表单点最高为{NAME[CODES[j]]}组第 {d['ages'][peak]} 千轮的 {best/1024:.4f}%（{best:,} 次成功，{102400-best:,} 次失败）。",end='')
    print('达到筛查线，仍须独立初态确认。' if 102400-best<=102 else '尚未达到每 102,400 局至多 102 次失败的 99.9% 目标。')
    print()
    print('## 同一条曲线是否继续提高')
    print()
    print(f'每项以百分点计。末段指第 {last} 千轮，起点为第 {first} 千轮，上段为第 {prior} 千轮。'+('用五点拟合每千轮斜率。' if scaled else '斜率只用 101–116 千轮的十六个新增点拟合。'))
    print()
    header('开局方式','末段减起点','末段减上段','每千轮斜率','判定')
    for m in CODES:
        a=d['status'][m]
        tag='末段仍增长' if a['still_growing'] else '有增长，末段未确认' if a['improved'] else '未确认持续增长'
        row(NAME[m],*[interval(m,k) for k in ('gain','recent','slope')],tag)
    print()
    print('末段减起点和斜率的同时区间下端均大于零才判为持续增长。末段减上段也满足才判为最后一段仍有增长。未过线仍可能有改善。')
    print()
    print('## 相同轮次下的优势是否扩大')
    print()
    header('前组减后组','新增点均差','末段均差','末段减起点的差距变化','判定')
    for l,r in PAIRS:
        key=l+'_'+r
        a=d['status'][key]
        tag='优势扩大' if a['expanded'] else '保持优势' if a['advantage'] else '未确认优势'
        row(NAME[l]+'减'+NAME[r],*[interval(key,k) for k in ('all','late','change')],tag)
    print()
    print('正数有利于前组。新增点均差和末段均差的同时区间下端都大于零才称保持优势。差距变化也满足才称扩大。')
    print()
    print('## 与起点相比，末段每次评测多成功多少局')
    print()
    header('开局方式','大齿轮','16 毫米销','12 毫米销','圆杆','RJ45','其余四项','合计')
    delta=w[:,:,-1,:]-w[:,:,0,:]
    assert (delta.sum(0)==0).all()
    for i,m in enumerate(CODES):
        v=delta[0,:,i]
        row(NAME[m],*[f'{p:+.2f}' for p in [*v,v[:-1].sum(),v.sum()]])
    print()
    header('开局方式','安全失败变化','纯超时变化','失败数变化','失败相对减少')
    for i,m in enumerate(CODES):
        a,b=delta[1:,:,i].sum(1)
        row(NAME[m],f'{a:+.2f}',f'{b:+.2f}',f'{a+b:+.2f}',f'{-(a+b)*100/(102400-wm[0,i]):+.2f}%')
    print()
    print(f"方括号为本档 18 项同时 95% 区间。按五库和五任务分 25 层，对 37,530 个初态配对重抽 5,000 次，保留同槽全部轮次、组别和重复。层内按实抽试次数归一后等权汇总，种子 {d['seed']}，临界倍数 {d['critical']:.6f}。任务拆分和单点最高值仅供说明。")
    print()
    print('各组只有一条训练轨迹。区间反映五库初态的不确定性，不覆盖训练种子差异。相对原库同时改变开局库和重开方式，无法把收益归因于单一因素。动态对固定才能在同一份库上单独比较时点。')
    print()
    print(f'见[事先约定](ROAD_PLAN_CN.md)、[统计汇总]({f})和[复算程序](road_stats.py)。')


if __name__=='__main__':
    render(Path(sys.argv[1]),sys.argv[2])
