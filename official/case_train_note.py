"""Render an auditable chart of candidate exposure. Use final-step weight, never infer a gradient."""
from pathlib import Path
import json,sys
from case_history_note import table,TASK

def q(x):
    return f'{x:,}'

def pc(x,y=1,d=3):
    if y==0:
        return '—'
    return f'{100*x/y:.{d}f}%'


def span(a,b):
    assert a<=b
    return q(a) if a==b else q(a)+'–'+q(b)


def price(a,where):
    return span(a['force1_low'],a['force1_high']) if where is None else a[where]


def limits(a,z,how='weight',digits=4):
    k=how+'_force1_'
    d=z['terminal_'+how]
    v,w=[pc(a[k+j],d,digits) for j in ('low','high')]
    return v if v==w else v+'–'+w


def render(here):
    d=json.loads((here/'caseLedger119all.json').read_bytes())
    f=json.loads((here/'caseMech119formal.json').read_bytes())
    b=d['by_group']
    x=d['totals']
    x0=x['A']
    whole=x0['all']['both']
    assert f['solver']==0 and len(f['per_test'])==4 and f['proof']['batches']==428
    assert f['proof']['bank']==d['bank'] and b['all']['slots']==sum(f['multiplicity'])==262144
    assert b['all4']['slots']==f['multiplicity'][4] and b['none']['slots']==f['multiplicity'][0]
    assert sum(f['multiplicity'][1:4])==b['some']['slots']
    assert b['mixed1']['slots']==1926 and b['all1']['slots']==8 and len(d['receipts'])==12
    assert whole['finish']==72271033 and whole['fail']==3321936 and whole['force1_low']==130318
    assert x0['all1']['retry']['acted']==0
    assert x0['mixed1']['both']['won']==1926
    names={'P':'原库常规','D':'只加份','A':'加份及动态重开'}
    print('# 十万轮剩余失败核查（二）可疑初态在训练里占多少')
    print()
    print('历史上有 8 个大齿轮初态共 8,437 次全在第一步超力。后续动态组又走了 1,268 次，全部在同一步失败，没有一次从存档重开。它们只占全部失败末步权重的 0.0123%。同一初态有时成功、有时第一步超力，更容易被训练集中抽到。')
    print()
    print('## 全库做四次机械检查')
    print()
    n=f['multiplicity']
    print('按两种排道方式，各做松爪和合爪。机械臂七个关节的相对目标位移均为零，每次只看第一个控制步后的工件接触力是否超过 50 牛。全库共 262,144 个初态，实际计入 1,048,576 次检查。没有用策略，没有用五库评测名单，也没有把诊断数据传入采样器。')
    print()
    table(['四次中超力几次','初态数','占训练库'],[[j,q(i),pc(i,sum(n),4)] for j,i in enumerate(n)])
    print(f"换道排列后，松爪、合爪的超力判断分别有 {q(f['changes'][0])} 和 {q(f['changes'][1])} 个初态变化。两种排列中有 {q(f['same_lane'])} 个初态碰巧在同一道。未报求解器故障。")
    print()
    pre=[w['changed_goal'] for w in f['angle_compare']]
    inc=[w['at_force'] for w in f['angle_compare']]
    print(f"两种夹爪指令前的位置逐项相同。首种排道有 453 处读到的出动作前角度略有差别，最大差 0.000051 弧度。两种排道分别有 {q(pre[0])} 和 {q(pre[1])} 处会改变起点几何达标判断。至少一种指令超力且起点角度有差异的分别有 {q(inc[0])} 和 {q(inc[1])} 处。")
    print()
    print('## 查后续训练中有没有成功和重开')
    print()
    hist=[('全部','all'),('历史全败','lost'),('每次首步超力','all1'),('成功过且有首步超力','mixed1'),('其中超力率至少一成','often1'),('存档几何达标（估计）','ready')]
    phys=[('四次全超力','all4'),('部分超力','some'),('四次都不过线','none')]
    def one(name,k):
        r=x0[k]
        a=r['both']
        return [name,q(b[k]['slots']),q(a['won']),q(a['finish']),q(a['fail']),q(r['retry']['finish']),pc(a['steps'],whole['steps'],6)]
    table(['历史或机械分组','初态','有成功的初态','完成次数','失败次数','读档完成','总步数占比'],
           [one(*pair) for pair in hist+phys])
    print('历史分组固定用 76–84 千轮的 35,728,420 次完成记录，后续训练统一看 84–100 千轮。历史各行可以交叉，机械三行互斥。两类对照和动态重开组都各用了 4,194,304,000 步。步数包括末尾走过但还没完成的部分。')
    print()
    print('## 原始复位和中途读档必须分开')
    print()
    for name in ('all','mixed1','all4','some'):
        r=x0[name]
        assert r['normal']['force1_low']+r['retry']['force1_high']==r['both']['force1_low']
    def show(name,k):
        r=x0[k]
        return [name,price(r['both'],None),price(r['normal'],None),price(r['retry'],None),limits(r['normal'],whole)]
    table(['分组','首步超力','其中从头','其中读档','从头首步超力权重占比'],
          [show(*pair) for pair in hist+phys])
    print('训练记录中的首步包括读档后的第一步。读档可能直接回到接触点附近。仅凭这个计数会高估原始初态的问题。每张卡的记录给出了每个初态的首步超力次数及所有安全失败发生的时刻、来源、权重。没有一一对应时，在同一卡、同一段、同一初态的首步安全失败中按权重从低到高和从高到低取足次数，给出范围。表中比例分母是动态重开组全部训练失败的末步权重之和，包含超时。')
    print()
    print('## 有些异常会被集中抽到，有些会被稀释')
    print()
    keypairs=[('每次首步超力','all1'),('成功过且有首步超力','mixed1'),('四次全超力','all4'),('部分超力','some')]
    def compare(label,k,m):
        w=x[m][k]['both']
        z=x[m]['all']['both']
        return [label,names[m],pc(x[m][k]['p'],1,4),pc(w['acted'],z['acted'],4),q(w['force1_low']),
                pc(w['terminal_weight'],z['terminal_weight'],4),limits(w,z)]
    table(['分组','训练方法','目标份额','实际开局','首步超力','全部失败权重','仅首步超力权重'],
          [compare(name,k,m) for name,k in keypairs for m in ('P','D','A')])
    print('目标份额按任务内份数还原。实际开局按至少走了一步统计，包含读档。两列权重占比都用各自方法的全部失败末步作分母。各方法训练出了不同的策略，横向差异不能全部归因于抽样。')
    print()
    print('## 怎样解释对训练的影响')
    print()
    print('加份规则偏向有过成败分歧的初态。历史全败的初态只保留原份，历史上既成功过又首步超力的 1,926 个初态，目标份额从 0.732% 增至 2.596%。这些初态在动态组后续全部都有成功，不能整组判坏。')
    print()
    print('失败末步按实际进入损失时的归一化权重统计。没有把早先动作的优势、价值网络误差和后续参数更新算进去。因此可以量化训练看到了多少这类样本，无法由此推算删去它们会提升多少成功率。诊断在 2,560 道中进行，原训练每卡 4,096 道。零位移指令下控制器仍然施力，检查不能证明任意策略都必败。')
    print()
    print('## 逐例看四次检查和实际训练结局')
    print()
    src=json.loads((here/'caseTrain119exposure.json').read_bytes())['rows']
    obs=json.loads((here/'caseTrain119relate.json').read_bytes())
    rows=obs['rows']
    out=[]
    for key,a in rows.items():
        if not key.startswith('T'):
            continue
        r=src[key]
        n,f1=r['history'][1:3]
        hist=n-f1
        assert r['task']==a['task'] and a['mask']==r['mask']
        assert a['new_lane'] and a['obj_speed']==a['speed0']==a['obj_angular']==0
        y=r['A']['both']
        def pair(i):
            return ' / '.join(f'{v:.1f}' for v in a['force'][i:i+2])
        out.append([key,TASK[r['task']],pair(0),pair(2),q(hist)+' / '+q(n),q(y['finish']-y['fail'])+' / '+q(y['finish']),r['copies']])
    assert len(out)==18
    table(['编号','任务','首次松 / 合（牛）','另一道松 / 合（牛）','历史成功 / 完成','后续成功 / 完成','总份数'],out)
    print('编号仅用于本次训练库核查。每行四次都从同一条存档复位，指令相同的两次换了道。18 个初态存档中手臂与工件初速度均为零。表中总份数含原来一份，训练按此构造目标分布，再按风险抽取和回权。')
    print()
    r=src['train_only']
    assert (r['tasks'],r['history'][1:3],r['history'][5])==([10,0,0,0,0],[10890,10890],10833)
    assert all(r[tag]['both']['won']==0 for tag in ('P','D','A'))
    assert r['A']['both']['fail']==1722 and r['A']['both']['force1_low']==1644 and r['A']['retry']['steps']==0
    assert x0['all4_mixed1']['normal']['won']==4
    assert r['A']['both']['steps']==1898
    for k in ('T02','T03','T04','T13'):
        assert src[k]['mask']==15 and src[k]['A']['normal']['won']==1
    print('最值得先回查生成过程的是 T01、T05、T06、T07、T10、T11、T12、T15、T16、T17。它们全是大齿轮，历史 10,890 次全败，10,833 次第一步就超力。三种后续训练都没有成功。动态组 1,722 次失败中，1,644 次首步超力，合计只用 1,898 步，零次读档。它们合计占失败末步权重的 '+pc(r['A']['both']['terminal_weight'],whole['terminal_weight'],4)+'。')
    print()
    print('T02、T03、T04、T13 四次机械检查也都超力，但后续均有从头走成功的记录。T02 在四次检查中均超过 130 牛，动态组训练仍成功 8,843 次。T14 首次松爪和合爪都超过 80 牛，换道以后都低于 50 牛。仅凭一次或几次超力直接剔除初态，会连这些可以成功的样本一起丢掉。')
    print()
    print('## 速度超限和复核范围')
    print()
    vel=[(k,v) for k,v in rows.items() if k.startswith('V')]
    assert len(vel)==4 and all(v['mask']==0 and v['speed0']==0 for k,v in vel)
    table(['编号','任务','松一','合一','松二','合二','几何达标次数'],[
        [k,TASK[v['task']],*[f'{z:.3f}' for z in v['ratio']],sum(v['reached'])] for k,v in vel])
    print('四列数值是首步末七关节中最大的速度绝对值与各自软限速之比。大于 1 即触发速度超限。四个初态均未报工件超力。V04 四次都达到几何目标，其中一次同时超速，按现行规则仍判安全失败。')
    print()
    e=[max(col) for col in zip(*obs['position_checks'],strict=True)]
    assert e[1]<1e-5 and e[2]<3e-5 and e[3]<2e-5
    print('检查按训练库原始顺序把四次超力与否压成一个字节，从低位依次为第一种排道的松、合，第二种排道的松、合。跨机按库摘要和整串字节摘要核对。原始状态编号、任务、夹爪指令和终止标志均逐项核验。速度和接触力均读取执行后的记录。')
    print()
    print(f'复位精度另作核对。离线归一化四元数后推算的横向距离与场内值最多相差 {1e6*e[0]:.2f} 微米。扣除距离的 0.005%后，余差最大 {1e6*e[1]:.3f} 微米，有两条记录超过初设的 8 微米，比对容差改为 10 微米加距离的 0.005%。高度最大差 {1e6*e[2]:.2f} 微米，工件根位置最大差 {1e6*e[3]:.2f} 微米。只用于确认复位，所有力、速度和成功判据保持不变。')


if __name__=='__main__':
    render(Path(sys.argv[1]))
