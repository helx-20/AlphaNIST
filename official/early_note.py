"""Render all three registered primary early-fork tests, including signed prefix terms."""
from pathlib import Path
import sys,json
import numpy as np
from early_choice import RULES,AGES,PRICE
from early_stats import analyze,WIDTH,REPS,METRICS,LABELS
from early_report import PIN,CODE,FITTED,FIT_LOG,FIRST,POLICY,LAW,NETS,RISK
from early_evidence import CREDIT,TASKS
from cycle_rule import POP,REF

NAMES={'ratio':'学习比值','binary':'加权失败方差','price':'学习净收益','unweighted':'失败方差','random':'随机'}
TASK=('大齿轮','16 毫米插销','12 毫米插销','8 毫米插杆','RJ45')


def close(x,y):
    np.testing.assert_allclose(x,y,rtol=1.e-9,atol=2.e-9)


def same(x,y):
    if isinstance(x,dict):
        assert set(x)==set(y)
        for k in x:
            same(x[k],y[k])
    elif isinstance(x,list):
        for a,b in zip(x,y,strict=True):
            same(a,b)
    elif isinstance(x,float):
        close(x,y)
    else:
        assert x==y


def sums(z):
    n=z['n']
    assert n==sum(z['by_failed'])
    assert sum(z['actual'])==z['by_failed'][1]+2*z['by_failed'][2]
    assert 0<=z['d']<=350*n
    f,s,p,c=z['raw']
    close(f,s+p+c)
    a,b,u,v=z['adam']
    close(a,b+u+v)
    x,y,t=z['binary']
    close(x+y,t)
    return np.r_[z['d'],z['raw'],z['adam'],z['binary']]


def checked(d,pilot=False):
    assert (d['mode'],d['count'])==(('pilot',4) if pilot else ('formal',512))
    assert tuple(d['rules'])==RULES and tuple(d['columns'])==CREDIT and tuple(d['age'])==AGES
    assert tuple(d['tasks'])==TASKS and d['price']==PRICE
    for name,v in [('version',CODE),('policy',POLICY),('center',PIN),('head',FITTED),('fit',FIT_LOG),
                   ('prior',FIRST),('table',LAW),('risk',RISK),('nets',NETS)]:
        assert d[name]==json.loads(json.dumps(v)),name
    rec=d['records']
    assert len(rec)==d['count']*2==len({r['sha'] for r in rec})
    start=9900 if pilot else 9000
    assert {(r['index'],r['rank']) for r in rec}=={(i,j) for i in range(start,start+d['count']) for j in range(2)}
    assert all(r['age']==AGES[r['index']%4] for r in rec)
    x=np.array(d['measure'])
    assert x.shape==(d['count'],WIDTH) and np.isfinite(x).all()
    for j,t in enumerate(AGES):
        z=d['by_age'][str(t)]
        rows=[r for r in rec if r['age']==t]
        assert len(rows)*POP==z['openings'] and sum(r['union'] for r in rows)==z['union']
        assert sum(r['n'] for r in z['reference'])==len(rows)*REF
        a=x[j::4].mean(0)
        close(a[:4],z['base'])
        for k,m in enumerate(RULES):
            u=z['rules'][m]
            assert u['n']==z['overlap'][k][k]<=24*len(rows)
            expected=sums(u)
            close(a[4+k*12:16+k*12],expected/z['openings'])
            for row in ('tasks','outcomes'):
                assert sum(g['n'] for g in u[row])==u['n']
                close(expected,np.sum([sums(g) for g in u[row]],0))
            if t==32:
                close(u['raw'][2:],np.zeros(2))
                close(u['adam'][2:],np.zeros(2))
    if pilot:
        assert d['stats'] is None
        return
    stats=analyze(x.reshape(4,32,4,WIDTH).transpose(0,2,1,3))
    same(stats,d['stats'])
    assert stats['reps']==REPS==10000 and stats['primary']==[8,16,24]
    if stats['critical'] is not None:
        passed=[t for t in stats['primary'] if stats['estimates'][str(t)]['raw']['ratio']['joint'][1]<0.]
        assert stats['approved']==passed


def pct(x):
    return f'{100*x:+.4f}%' if abs(x)>=5.e-7 else '0.0000%'


def interval(row,kind='single'):
    if kind not in row:
        return '不可用'
    x,y=row[kind]
    return f'[{pct(x)}, {pct(y)}]'


def point(row):
    if 'value' not in row:
        return '分母非正'
    return pct(row['value'])


def mean(x,n):
    return f'{x/n:.2f}' if n else '—'


def pieces(u,c,v,n,full,scale='raw'):
    if c<=0. or v<=0.:
        return None
    d=u['d']/n
    alpha=-(1.+full['d']/n/c)/(n*v)
    f,s,p,h=np.array(u[scale])*alpha
    close(f,s+p+h)
    return np.array([d/c,s,p,h,d/c+f])


def table(headers,rows):
    print('\n| '+' | '.join(headers)+' |')
    print('|---|'+'---:|'*(len(headers)-1))
    for r in rows:
        assert len(r)==len(headers)
        print('| '+' | '.join(map(str,r))+' |')


def describe(d,pilot):
    checked(d,pilot)
    print('# 第 8、16、24 步分裂的固定步数方差检验')
    if pilot:
        print('\n只做短测核对，不并入正式结果。')
        for t in AGES:
            z=d['by_age'][str(t)]
            print(t,z['union'],z['base'])
        print(d['errors'])
        return
    stat=d['stats']
    rows=stat['estimates']
    ok=stat['approved']
    if ok is None:
        print('\n**主比较的同时区间不可用。** 保留原量和退化次数，不据此提前分裂。')
    elif not ok:
        print('\n**三个早期时点都没有通过预定检验。** 暂不把原模型直接提前用于连续训练。')
    else:
        print('\n**通过预定检验的候选时点为第'+'、'.join(' '+str(t)+' ' for t in ok)+'步。** 需要另测连续使用时的竞争和步数成本。')
    print("""
这里沿用[提前分裂方案](EARLY_FORK_CN.md)和第 72,000 轮的不分裂策略。每批只在一个时点选源，复制后走到首次终止。初态来自训练库。选源模型只在第 32 步及以后训练过，给更早的状态打分属于外推。

每个时点 128 个双卡批次，合计 512 批。每批每卡 3,840 个候选开局，每条规则最多 24 份副本。各规则的共同来源只复制一次。所有开局均计入分母。另有每卡 128 个独立参照开局，估计平均步数 C 和梯度方差迹 V。

## 主结果

比较按预计梯度收益除以时长排序与不分裂。按每个候选开局平均的额外步数和方差节省量记作 D、G。指标为 (C+D)(V−G)/(CV)−1，**负值代表相同总步数下方差更小**。包含共同前缀受后续影响的部分。只有前三项进入同时区间，第 32 步为对照。""")
    summary=[]
    for t in AGES:
        k=str(t)
        z=d['by_age'][k]
        u=z['rules']['ratio']
        r=rows[k]['raw']['ratio']
        summary.append((t,f"{u['n']:,}",mean(u['d'],u['n']),point(r),interval(r,'joint') if t<32 else '对照',
                        interval(r),interval(r,'deletion')))
    table(('已走步数','副本','每份额外步数','净变化','三项同时 95% 区间','单项 95% 区间','逐批删除范围'),summary)
    mult=stat['critical']
    print('\n四次采集内各时点分别按双卡批次重抽 10,000 次，所有规则共用同一批抽样。每次重算参照、额外步数和节省量。'
          +('三项最大绝对标准化偏差的 95% 分位数为 '+f'{mult:.4f}。' if mult is not None else '三项同时区间不可用。')
          +'逐批删除保留各次采集等权。下文为辅助诊断，单项区间未作多重比较校正。')
    print('\n## 共同前缀有多大影响')
    print('\n把步数代价记作 D/C，把后缀、前缀和两者的交叉项分别乘以 −(1+D/C)/V。四列相加为净变化。第 32 步已跨入下一个采样段，前一段优势不回传。')
    parts=[]
    for t in AGES:
        z=d['by_age'][str(t)]
        c,v,a,b=z['base']
        u=z['rules']['ratio']
        for j,met in enumerate(('raw','adam')):
            r=rows[str(t)][met]['ratio']
            y=pieces(u,c,(v,a)[j],z['openings'],u,met)
            if y is not None:
                close(y[-1],r['value'])
                parts.append((t,('原始','缩放')[j],*map(pct,y)))
    table(('已走步数','梯度','步数代价','后缀贡献','前缀自身','交叉项','合计'),parts)
    print('\n缩放使用第 72,000 轮 Adam 的固定分母，中心向量同样缩放。这里不含梯度裁剪、优势重新标准化和真实优化器更新。')
    print('\n## 各名单与步数成本')
    metrics=[]
    for t in AGES:
        k=str(t)
        z=d['by_age'][k]
        for j,m in enumerate(RULES):
            u=z['rules'][m]
            r=rows[k]['raw'][m]
            metrics.append((t,NAMES[m],f"{u['n']:,}",z['overlap'][j][1],mean(u['predicted_time'],u['n']),
                            mean(u['d'],u['n']),point(r),interval(r),point(rows[k]['adam'][m])))
    table(('已走步数','规则','副本','与比值重合','预测步数','实测步数','原始梯度','单项 95% 区间','固定分母缩放'),metrics)
    print('\n除随机组外，所有名单都用同一个网络预测时长。净收益名单只选预计节省大于时长代价的状态。加权失败方差用开局权重的平方，失败方差这一行去掉该权重。')
    diff=[]
    for t in AGES:
        for name,label in zip(LABELS[len(RULES):],('净收益减比值','加权失败减比值','去权重减加权失败','比值减随机'),strict=True):
            r=rows[str(t)]['raw'][name]
            diff.append((t,label,point(r),interval(r),interval(r,'deletion')))
    table(('已走步数','名单差','原始梯度差','单项 95% 区间','逐批删除范围'),diff)
    print('\n## 二值失败与可节省的方差')
    print('\n每个副本与原路组成一对。可省量以两路一成一败时的权重平方除以四计算。总残差还包含两路对同一风险预测的残差乘积项，乘积为负也保留。表中前三个量按每万候选开局折算，最后两列用各自节省量、相同额外步数和独立参照的加权失败指示方差计算。')
    binary=[]
    for t in AGES:
        z=d['by_age'][str(t)]
        for m in RULES:
            u=z['rules'][m]
            binary.append((t,NAMES[m],u['by_failed'][1],*(f"{x*10000/z['openings']:.4f}" for x in u['binary']),
                           point(rows[str(t)]['binary'][m]),point(rows[str(t)]['residual'][m])))
    table(('已走步数','规则','一成一败','可省量','乘积项','总残差','按可省量计算','按总残差计算'),binary)


    print('\n### 其余尺度的单项区间和逐批删除')
    print('\n下表保留主规则的所有辅助尺度。仅后缀项仍使用完整后续的额外步数。各规则的全部单项区间与逐批删除范围见数据中的 `stats.estimates`。')
    more=[]
    for t in AGES:
        for m,title in zip(METRICS[1:],('仅后缀','缩放','缩放后仅后缀','二值可省','总残差'),strict=True):
            r=rows[str(t)][m]['ratio']
            more.append((t,title,point(r),interval(r),interval(r,'deletion')))
    table(('已走步数','指标','变化','单项 95% 区间','逐批删除范围'),more)
    print('\n## 学习比值组按任务拆分')
    print('\n预测和实测均按两路折算为失败次数。净贡献的分母仍为该时点的全部开局。每个任务的步数代价与按全组 (1+D/C) 折算的节省相加，再对五个任务求和就得到该时点总差。')
    details=[]
    outcomes=[]
    for t in AGES:
        k=str(t)
        z=d['by_age'][k]
        c,v,a,b=z['base']
        u=z['rules']['ratio']
        for key,title,output in [('tasks',TASK,details),('outcomes',('两路都成功','一成一败','两路都失败'),outcomes)]:
            sub=[]
            for name,h in zip(title,u[key],strict=True):
                y=pieces(h,c,v,z['openings'],u)
                if y is not None:
                    sub.append(y)
                i,j=h['risk']
                output.append((t,name,f"{h['n']:,}",h['by_failed'][1],mean(h['weight'],h['n']),
                               f"{2*i:.1f}",h['actual'][0],f"{2*j:.1f}",h['actual'][1],f"{h['d']:,.1f}",
                               pct(y[-1]) if y is not None else '不可用'))
            if sub:
                close(np.sum(sub,axis=0),pieces(u,c,v,z['openings'],u))
    header=('已走步数','任务','副本','一成一败','平均权重','预测安全失败','实测','预测超时','实测','额外步数','净贡献')
    table(header,details)
    print('\n再按两路成败拆解。两路都成功时，动作与优势仍可能不同。下表按实际结局分组，不能用来判断同组内风险预测是否校准。')
    table(('已走步数','结果')+header[2:],outcomes)
    print('\n## 参照量和核对')
    truth=[]
    for t in AGES:
        k=str(t)
        z=d['by_age'][k]
        c,v,a,b=z['base']
        u=z['rules']['ratio']
        truth.append((t,f"{z['openings']:,}",f"{z['union']:,}",f'{c:.4f}',f'{v:.6g}',f'{a:.6g}',f'{b:.6g}',
                      f"{u['d']/z['openings']:.6g}",f"{u['raw'][0]/z['openings']:.6g}"))
    table(('已走步数','候选开局','并集来源','C','原始 V','缩放 V','二值 V','比值组 D','比值组原始 G'),truth)
    invalid=[]
    for t in AGES:
        for m in METRICS:
            for arm in LABELS:
                r=rows[str(t)][m][arm]
                if not r['defined']:
                    invalid.append((t,m,arm,f"{r['numerator']:.7g}",f"{r['denominator']:.7g}",r['invalid']))
    if invalid:
        print('\n以下各项参照非正或重抽退化，省略区间。')
        table(('已走步数','尺度','名单','未归一化变化','参照乘积','非正次数'),invalid)
    print(f"""
逐对核过名单、开局权重、首步分布、段内优势回传与首次终止。正式批次的前缀递推最大误差为 {d['errors']['gae']:.3g}。二值项的解释依赖给定状态下两路独立同分布。物理复制的差异也可能进入测量。这里的方差变化不能直接换算为训练斜率或五任务成功率。

[汇总和分批数据](early76formal.json) · [核验](early_report.py) · [统计](early_stats.py) · [逐对恒等式](early_evidence.py)""")


if __name__=='__main__':
    pilot=len(sys.argv)>2 and sys.argv[2]=='pilot'
    name='early76pilot.json' if pilot else 'early76formal.json'
    describe(json.loads((Path(sys.argv[1])/name).read_bytes()),pilot)
