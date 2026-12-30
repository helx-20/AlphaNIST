"""Show simultaneous comparisons without ranking unresolved point differences."""
from pathlib import Path
import json,sys
import numpy as np
from nine_stats import METHODS,PAIRS,N,EXTRA,TASKS,ENDS,FIRST,LAST,distance,effects,windows
from dense_stage_note import read
from eleven_note import LABEL
from fixed_five import verify

UNITS=('大齿轮','16 毫米销','12 毫米销','8 毫米圆杆','RJ45')
BASE=('P','M','MR')
ARGS={'native':'nineLong97.json','scaled':'nineSmall97.json'}


def check(d,scaled):
    ages=(100,) if scaled else FIRST+LAST
    assert d['scaled'] is scaled and tuple(d['ages'])==ages and tuple(d['tasks'])==TASKS
    assert tuple(d['methods'])==METHODS and tuple(d['classes'])==ENDS
    assert d['trials']==N and d['slots']==37530 and d['draws']==5000
    assert d['seed']==(979902 if scaled else 979901)
    assert len(d['items'])==d['family']==(38 if scaled else 114) and d['critical']>0
    c=np.asarray(d['counts'])
    assert c.shape==(6,5,len(ages),9) and c.dtype.kind in 'iu'
    assert c.min()>=0 and (c.sum(0)==N//5).all()
    point=c[0].sum(0)*(100./N)
    for w,u in windows(point,scaled).items():
        z=d['means'][w]
        assert dict(zip(METHODS,u,strict=True))==z
        if w!='change':
            assert distance(z,d['items'],w)==d['gaps'][w]
    for key,pp in effects(point,scaled).items():
        r=d['items'][key]
        np.testing.assert_allclose(pp,r['pp'],atol=1.e-10,rtol=0)
        if r['se']<=1.e-11:
            assert r['joint'] is None and r['direction']=='undefined'
        else:
            h=r['se']*d['critical']
            np.testing.assert_allclose(r['joint'],[pp-h,pp+h],atol=1.e-10,rtol=0)
            assert r['direction']==('positive' if pp-h>0 else 'negative' if pp+h<0 else 'unresolved')
    return c


def validate(root,mode):
    d=read(root/ARGS[mode])
    scaled=mode=='scaled'
    c=check(d,scaled)
    files=set()
    seen={}
    for j,a in enumerate(d['ages']):
        seven,force=('sevenScaleCheck97.json','farScaleCheck105.json') if scaled else (
                    f'sevenPoint{a}.json',('force' if a<=92 else 'far')+f'Point{a}.json')
        for f,codes in ((seven,('D','DR','F','A')+BASE if not scaled else BASE+('D','DR','F','A')),
                        (force,BASE+('C','CR'))):
            files.add(f)
            p=read(root/f,d['inputs'][f])
            verify(p)
            if scaled:
                assert a==100 and p['scale']==.6
            else:
                assert p['at']==a*1000
            anchor=p['order'][0]
            assert [anchor,p['totals'][anchor]['sha']]==d['start']
            for m,k in zip(codes,p['order'][1:],strict=True):
                t=p['totals'][k]
                assert seen.setdefault(k,t['sha'])==t['sha']
                q=c[:,:,j,METHODS.index(m)]
                for x,col in ((q[0],'by_task'),(q[1:5].sum(0),'safety'),(q[5],'timeout')):
                    assert x.tolist()==t[col]
    assert seen==d['models'] and files==set(d['inputs'])
    return d,c


def show(item):
    ci=item['joint']
    s='不可估' if ci is None else f'[{ci[0]:+.4f}, {ci[1]:+.4f}]'
    return f"{item['pp']:+.4f} {s}"


def render(d,c):
    scaled=d['scaled']
    w='endpoint' if scaled else 'last'
    ages=d['ages'][-4:]
    name='十万轮六成噪声' if scaled else '第 97–100 千轮原噪声'
    q=c[:,:,-len(ages):]
    z=q.sum(1).mean(1)
    avg=d['means'][w]
    gap=d['gaps'][w]
    rank=sorted(METHODS,key=lambda m:-avg[m])
    high=rank[0]
    print(f'# 九种数据方案在{name}下的成功率')
    print()
    print(f'每点 102,400 局。{LABEL[high]}（{high}）的成功率点估计最高，'
          f'为 **{avg[high]:.4f}%**，每点平均失败 {N-z[0,METHODS.index(high)]:,.2f} 局。')
    print()
    if gap is None:
        print('有一对比较无法估计标准误，不给出全体排名范围。')
    else:
        print('同时比较后，尚未排除排在首位的有 **'+'、'.join(m for m in rank if not gap[m]['excluded_by'])+'**。'
              '差值区间包含零时，无法判定两者高低。')
    print()
    print('## 每点平均相差多少局')
    print()
    print('|组|训练数据|成功率|失败|距最佳的同时区间（局）|')
    print('|---|---|---:|---:|---:|')
    for m in rank:
        i=METHODS.index(m)
        span='不可估' if gap is None else '[%.1f, %.1f]'%tuple(x*N/100 for x in gap[m]['joint'])
        print(f'|{m}|{LABEL[m]}|{avg[m]:.4f}%|{N-z[0,i]:,.2f}|{span}|')
    print()
    print('区间逐组比较所有对手，包含自己与自己的零差。常规加份在原库外加一倍，'
          '超力计三倍只影响这些额外份数的分配。所有重开均发生在训练中，评测都从原始初态开始。')
    print()
    print('## 提前重开、额外份数和超力加权')
    print()
    print('每项为前组减后组的成功率差及同时 95% 区间，单位为百分点。'
          '两项交互分别把七倍表、超力表上重开的增量与常规表比较。')
    print()
    cols=['endpoint'] if scaled else ['first','last','change']
    print('|比较|'+('十万轮|' if scaled else '89–92 千轮|97–100 千轮|后窗减前窗|'))
    print('|---|'+'---:|'*len(cols))
    for k in ['A_CR','F_CR','A_F','A_DR','F_DR','DR_MR','CR_MR','DR_D','CR_C','MR_M',*EXTRA]:
        label={EXTRA[0]:'(DR−D)−(MR−M)',EXTRA[1]:'(CR−C)−(MR−M)'}.get(k,k.replace('_','−'))
        print('|'+label+'|'+'|'.join(show(d['items'][k+'_'+u]) for u in cols)+'|')
    print()
    def count(k):
        return d['items'][k+'_'+w]['pp']*(N/100)
    print(f'在{name}下，从 CR 到 A 每点平均净增 {count("A_CR"):+.2f} 次成功。'
          f'沿 CR → MR → DR → A，这个差值可拆成取消超力加权 {(-count("CR_MR")):+.2f} 次、'
          f'加一倍改为加七倍 {count("DR_MR"):+.2f} 次、动态调整时点 {count("A_DR"):+.2f} 次。'
          '这是一条比较路径，换顺序时单项贡献可能改变。')
    print()
    print('## 各点失败和原因')
    print()
    print('|组|'+'|'.join(str(a)+' 千轮' for a in ages)+'|前 5 步超力|6–32 步超力|此后超力|其他安全失败|纯超时|')
    print('|---|'+'---:|'*(len(ages)+5))
    for m in rank:
        i=METHODS.index(m)
        print('|'+m+'|'+'|'.join(f'{int(v):,}' for v in N-q[0,:,:,i].sum(0))+'|'+
              '|'.join(f'{v:.2f}' for v in z[1:,i])+'|')
    print()
    print('各点列为总失败数。后五列为所列时点的平均失败数，按终止原因互斥计数。')
    print()
    print('## 分任务平均失败数')
    print()
    print('|组|'+'|'.join(UNITS)+'|')
    print('|---|'+'---:|'*5)
    for m in rank:
        x=q[0,:,:,METHODS.index(m)].mean(1)
        print('|'+m+'|'+'|'.join(f'{v:.2f}' for v in N//5-x)+'|')
    print()
    print('## 重开与加份的交互是否在任务间抵消')
    print()
    print('按净增成功次数列出交互。每行前五项相加等于合计。正数表示换表后，重开相对从头训练的增量更大。')
    print()
    print('|交互|千轮|'+'|'.join(UNITS)+'|合计|')
    print('|---|---:|'+'---:|'*6)
    for title,new,own,key in [('七倍','DR','D','dose_interaction'),('超力','CR','C','contact_interaction')]:
        wins={m:c[0,:,:,i].T for i,m in enumerate(METHODS)}
        net=wins[new]-wins[own]-wins['MR']+wins['M']
        for age,delta in zip(d['ages'],net,strict=True):
            print(f'|{title}|{age}|'+'|'.join(f'{a:+,}' for a in (*delta,delta.sum()))+'|')
        by_age=net.sum(1)
        by_window={'endpoint':by_age[0]} if scaled else {
            'first':by_age[:4].mean(),'last':by_age[4:].mean(),
            'change':by_age[4:].mean()-by_age[:4].mean()}
        for col,total in by_window.items():
            assert abs(total-d['items'][key+'_'+col]['pp']*N/100)<1.e-8
    print()
    path=ARGS['scaled' if scaled else 'native']
    print(f"每个任务每点 20,480 局。按库和任务分层，37,530 个初态共同重抽 5,000 次。"
          f"{d['family']} 项使用同一个临界倍数 {d['critical']:.4f}。"
          "分任务和各失败类型只作描述。比较提出前已看过部分曲线，区间只反映初态抽样波动，"
          "无法涵盖更换训练种子后的波动。"
          f"详见[九组比较方案](NINE_LONG_CN.md)和[全部估计与输入摘要]({path})。")


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ARGS
    render(*validate(Path(sys.argv[1]),sys.argv[2]))
