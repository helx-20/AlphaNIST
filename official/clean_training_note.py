"""Describe the actual exposures and matched uniform counterfactual within each training pool."""
import json
from math import isclose
from pathlib import Path
import sys
from clean_quota_note import PARENT, MASK, SCORE, ORDERS

BANK='7b956cb0825e03b34334a2fb22e755da6a4b03bc908b2db01a630fb32d00f1b4'
CORE=('da7ef4ee1ef52d591a85690dfc4b2684e284e36d19ce16cff12a0540384be5cd',
      '503e1ebfd3f2cd65d581aa05384f671482bb9ed528a47bcd7b1fac685b72698a',
      '29cc2e3c5c5bec538ee36e5a7b35475e427b91e3a79472fa220009191c266b8d',
      '88a5fce04528e098cca78ad73794ee975545cb56963eee76acf6b5712453e45e')
METHOD=('base','rows','rows','both')
NAME=('原抽法','四批重抽','整数配额','配额加关键度')
FILES=('Base','Four','Rows','Both')
POOL=262144


def read(root,name):
    return json.loads((root/(name+'130.json')).read_bytes())


def audit(z,p,i,u,parent):
    extended=u==500
    rank=82 if extended else 80
    ids={str(rank),str(rank+1)}
    method=METHOD[i]
    code=('la','lb','lc','ld')[i] if extended else ('i','a','g','h')[i]
    assert z['run']==f'Clean{method.capitalize()}{code}GrowplainS{rank}U{u}'
    assert z['method']==method and z['steps']==u*POOL and z['updates']==u
    assert z['screen']==MASK and z['bank']==BANK and z['parent']==parent
    assert len(z['code'])==64 and (extended or z['code']==CORE[i])
    assert z['score']==(SCORE if i==3 else '-')
    ck=z['checkpoint']
    assert ck['iteration']==(86000 if extended else 84000)+u
    assert ck['adam']==(ck['iteration']+1)*20 and len(ck['sha'])==64
    assert 0<=ck['tail']<=350
    assert set(z['streams'])==set(z['seeds'])==ids
    streams=list(z['streams'].values())
    for field in ['lr_sha','last_lr','table']:
        assert streams[0][field]==streams[1][field]
    assert ck['lr']==streams[0]['last_lr']
    co=z['conditional']
    assert co['applied']==(i>0)
    v=co['overall']
    assert v['n']==(u if i else (1+u//100))
    for k in ('uniform','norm','full_error_est'):
        assert isclose(v[k],sum(q[k]*q['n'] for q in co['by_measurement_block'])/v['n'])
    assert v['uniform']>=v['norm']>=0 and isclose(v['reduction'],1.-v['norm']/v['uniform'])
    workers=list(z['seeds'].values())
    assert all(x['mask_hits']==0 for x in workers)
    assert sum(x['counts'][0] for x in workers)==POOL*u
    completed=sum(x['counts'][1] for x in workers)
    f=sum(x['counts'][2] for x in workers)
    assert completed>=f>0
    assert sum(sum(x['failure_multiplicity']) for x in workers)==f
    w=sum(x['weighted_failures'] for x in workers)
    expected=sum(x['expected_failure_draws'] for x in workers)
    n=sum(x['failure_draws'] for x in workers)
    assert n==sum(sum(k*m for k,m in enumerate(x['failure_multiplicity'])) for x in workers)
    once=sum(x['sampled_weighted_failures'] for x in workers)
    used=sum(x['unique_rows'] for x in workers)/(POOL*u)
    if i:
        assert isclose(used,co['unique_fraction'])
    else:
        assert w==expected==n==once==f and used==1.
    result=dict(name=NAME[i],sha=ck['sha'],table=streams[0]['table'],code=z['code'],lr=ck['lr'],
                completed=completed,f=f,w=w,used=used,batches=5*n,total=once,retained=used,
                omitted=sum(x['failure_multiplicity'][0] for x in workers),var=v,
                applied=bool(i),full_error=v['full_error_est'] if i==1 else 0.)
    if i<2:
        assert p is None and 'twenty' not in z
        return result
    assert set(z['twenty'])==ids and p['tag']==z['run'] and p['code']==z['code']
    assert p['updates']==[1,8]+[k for k in (100,500,1000,1500,2000) if k<=u]
    assert p['updates']==[x['update'] for x in p['points']]
    for x in p['points']:
        assert [r['rank'] for r in x['ranks']]==[rank,rank+1]
    groups=list(z['twenty'].values())
    for label,obs in [('all_rows',POOL*u),('failures',f)]:
        assert sum(sum(g[label]) for g in groups)==obs
    def visits(row):
        return sum(j*k for j,k in enumerate(row,1))
    assert sum(visits(g['all_rows']) for g in groups)==5*u*POOL
    assert all(g['failure_draws']==visits(g['failures']) for g in groups)
    restored=sum(g['reconstructed_weight'] for g in groups)
    assert isclose(w,restored,rel_tol=2e-7) and isclose(w,sum(g['failure_weight'] for g in groups),rel_tol=2e-7)
    assert max(x['max_rounding_error'] for x in groups)<=2.e-7
    av=p['average']
    for _,k in ORDERS:
        assert len(av[k]['prefix'])==20 and av[k]['prefix'][-1]==0
        for j in range(21):
            def stat(row):
                return row[k]['prefix'][j] if j<20 else row[k]['m20']
            assert isclose(stat(av),sum(stat(r['combined']) for r in p['points'])/len(p['points']),abs_tol=1e-14)
    assert isclose(p['ratio_m20'],av['phase']['m20']/av['repeat']['m20'])
    assert isclose(p['ratio_first'],av['phase']['prefix'][0]/av['repeat']['prefix'][0])
    result.update(batches=sum(g['failure_draws'] for g in groups),total=restored,omitted=0,retained=1.,
                  phase=av,moment=1.-p['ratio_m20'])
    return result


def read_stage(root,u,previous=None):
    block='Follow' if u==500 else 'Formal'
    out=[]
    for i,key in enumerate(FILES):
        base='clean'+key+block
        z=read(root,base+'Run')
        p=read(root,base+'Phase') if i>=2 else None
        out.append(audit(z,p,i,u,previous[i]['sha'] if previous else PARENT))
    assert len({r['sha'] for r in out})==4
    assert len({r['table'] for r in out[:3]})==1 and out[3]['table']!=out[0]['table']
    return out


def report(stages):
    print('# 同一批数据中，哪些行获得了更多学习机会\n')
    z=stages[0]
    red=[x['var']['reduction'] for x in z[1:]]
    print(f'从 84,000 轮续训到 86,000 轮，三种重抽方法各自将首个小批的条件方差降低了 {red[0]:.2%}、{red[1]:.2%} 和 {red[2]:.2%}。比较时把同一轮已经采好的轨迹、初始参数和四行分组都固定，只换抽法。这个百分比只描述小批抽样带来的波动。\n')
    print('原抽法每四批遍历一遍全池，共重复五遍。四批重抽按梯度大小分配概率，抽完四批再重复同一个名单。整数配额给每行至少一次机会，余下的次数按梯度大小分配，再把总权重按次数分摊。最后一组还改了开局概率，加入一半按微调后关键度分配的初态。\n')
    print('## 每轮第一批与整轮平均的区别\n')
    print('|训练区间|方法|同池均匀抽的方差|实际抽法的方差|降幅|原样本行在前四批出现过|二十批覆盖率|二十批均值的抽样误差平方估计|')
    print('|---|---|---:|---:|---:|---:|---:|---:|')
    for step,rows in zip(('84,000–86,000','86,000–86,500'),stages,strict=True):
        for x in rows:
            a=x['var']
            used=a['norm'] if x['applied'] else a['uniform']
            print(f"|{step}|{x['name']}|{a['uniform']:.6f}|{used:.6f}|{1-used/a['uniform']:.2%}|{x['used']:.2%}|{x['retained']:.2%}|{x['full_error']:.6f}|")
    print()
    print('方差取策略梯度的协方差迹，含熵项与开局权重，先对双卡平均梯度计算，再平均各轮。实际重抽组每轮有记录，原抽法只在首轮及每 100 轮作比较。各组轨迹会分开，降幅都只与本组同池的均匀抽法比较。\n')
    print('最后一列固定模型参数。四批重抽可能漏行，表中把各四行组的误差向量先算平方再相加，各组独立且误差均值为零，因此可估整池误差平方的期望。原抽法和整数配额都能把整轮平均梯度精确还原，忽略浮点舍入。参数逐批更新时，不能从这里推出整轮参数位移相同。\n')
    print('## 训练里的失败末行怎样分配\n')
    print('|区间终点|方法|完成局|其中失败局|遗漏失败末行|二十批使用失败末行次数|每次失败平均使用次数|原失败权重和|补权后折回一遍|')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|')
    for end,rows in zip(('86,000','86,500'),stages,strict=True):
        for x in rows:
            print(f"|{end}|{x['name']}|{x['completed']:,}|{x['f']:,}|{x['omitted']:,}|{x['batches']:,}|{x['batches']/x['f']:.3f}|{x['w']:,.3f}|{x['total']:,.3f}|")
    print()
    print('两段分开统计。每局只数结束时那一行，包含安全失败和纯超时。一次失败被取十次仍是同一个结局。每轮每行经过二十批后，把补权后的累计贡献除以五，与该行原开局权重对照。常规开局的权重是 1，关键度开局用目标概率除以实际抽取概率。训练内的失败数受开局难度、同卡完成局数和当前模型影响，五库测试另计。\n')
    print('## 给定次数后，先后顺序还有多大影响\n')
    print('|终点|方法|配额次序|前四批均值的方差|前十批均值的方差|末次一阶矩方差|')
    print('|---|---|---|---:|---:|---:|')
    for end,rows in zip(('86,000','86,500'),stages,strict=True):
        for x in rows[2:]:
            for label,key in ORDERS:
                y=x['phase'][key]
                print(f"|{end}|{x['name']}|{label}|{y['prefix'][3]:.7f}|{y['prefix'][9]:.7f}|{y['m20']:.7f}|")
    print()
    print('两组整数配额在前段第 1、8、100、500、1,000、1,500、2,000 轮、续段第 1、8、100、500 轮保留组内梯度内积。对每轮的随机起点或排列取期望，再在保留的轮次上平均。原顺序沿用每行五次，后两种顺序共用同一套整数次数。末次一阶矩取 β₁ = 0.9，固定梯度，不含偏差校正。\n')
    print('## 核对范围\n')
    print(f'同一父模型 {PARENT[:10]}，每组每轮 262,144 个仿真步，前段 524,288,000 步，续段 131,072,000 步。两段使用的卡内种子分别为 80、81 和 82、83。各组只有一条合格训练轨迹，续段沿用各自父模型、优化器状态与学习率。两段均从筛查后的初态开局，剔除名单摘要 {MASK[:10]}，关键度表摘要 {SCORE[:10]}。')
    print()
    print('常规组和关键度组首次运行分别在第 1,328、510 轮触发了 384 行约束上限。保护检查中止后，两组均扩到 512 行，从相同父模型重跑。表中只用重跑的记录。其余两组各保留 384 行。两种容量都要求全程通过溢出检查。容量变化可能影响浮点轨迹。\n')
    print('四行组内以概率 π 取一行，原权重乘 1/(4π)，因此给定数据池和任意固定参数时，每个指定小批平均梯度的期望等于原池平均梯度。开局处的补权另按每次开局计算，不能直接还原另一个随机长度、独立做了优势标准化的数据池。这里也没有把抽样方差的下降当作成功率的提升。\n')
    print('|方法|86,000 轮模型摘要|续段版本摘要|86,500 轮模型摘要|')
    print('|---|---|---|---|')
    for a,b in zip(*stages,strict=True):
        print(f"|{a['name']}|{a['sha'][:12]}|{b['code'][:12]}|{b['sha'][:12]}|")
    print()
    print('用 clean_training_note.py 读取 Base、Four、Rows、Both 的 Formal 和 Follow 训练记录。整数配额另核对 Phase 文件的次数、每卡顺序、二十批覆盖和每行权重。')


def main(root):
    a=read_stage(root,2000)
    b=read_stage(root,500,a)
    assert all(l['table']==r['table'] for l,r in zip(a,b,strict=True))
    report((a,b))


if __name__=='__main__':
    main(Path(sys.argv[1]))
