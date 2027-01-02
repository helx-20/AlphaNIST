"""Read-only 20-step decomposition from paired summaries at fixed update positions."""
from pathlib import Path
import json, sys
import numpy as np
from beta_position_raw import CUTS,LABELS,periods
from beta_motion import evidence,LOW,ZERO,LABEL,BETA,U
from beta_pressure import verify
from bridge_note import table,row


def audit(v,x,d,path):
    assert x['run']==d['run'] and x['coef']==d['pressure']['coefficient']==float(BETA[v])
    assert x['hashes']==[d['files'][f'global-{k}.pt'] for k in (96,97)]
    epochs=x['periods']
    assert [(p['begin'],p['end']) for p in epochs]==periods(d['updates'])
    windows=d['pressure']['windows']
    for p in epochs:
        i,j=p['begin'],p['end']
        w=windows[i//200:j//200]
        r=p['parts']
        for (l,h),s in zip(CUTS,r,strict=True):
            n=s['count']
            assert n==(h-l)*(j-i) and s['active']==n
            assert 0<=s['rising']<=n-s['falling']<=n
            assert 0<=s['against']<=n-s['zero']<=n
            assert s['log_abs']+1.e-11>=abs(s['log_change'])
            assert np.isfinite(s['grad']).all()
        delta=sum(s['log_change'] for s in r)
        assert abs(delta-np.log(path[j//200,3]/path[i//200,3]))<1.e-10
        for k,items in [('first',r[:1]),('all',r)]:
            grads=sum(np.array(s['grad']) for s in items)/sum(s['count'] for s in items)
            for g,name in zip(grads,['policy','entropy','applied_policy','applied_entropy'],strict=True):
                assert abs(g-np.mean([a[k][name][3] for a in w]))<1.e-10
    return epochs


def averages(s,coef):
    n=s['count']
    p,h,a,b=np.array(s['grad'])*1.e6/n
    return [p,p-coef*h,a-coef*b,1.e6*s['log_change']/n,s['against']/n]


def peak(r,c,j):
    a=np.array([averages(s,c)[j] for s in r])
    return LABELS[int(a.argmax() if j==3 else a.argmin())]


def show(z,path):
    print('# 同一批数据更新二十次，第四维噪声在哪几次上升？\n')
    print('每轮第一次更新前刚采完一批新数据。接下来的 19 次更新沿用这批数据，每次都重算梯度二范数并重新抽取小批。这里只读训练时留下的记录，没有再训练。\n')
    print('先看关熵时，第四维本身的变化。下表找出全池平均梯度最倾向于增噪、以及实际标准差平均上升最快的阶段。两列都按每次更新折算。\n')
    table('数据方法','前 1,000 轮标准差','策略增噪压力最大','实际增长最快','首更占对数增量')
    for v in ZERO:
        parts=z[v][0]['parts']
        total=sum(a['log_change'] for a in parts)
        ratio=f"{parts[0]['log_change']/total:.2%}" if total>0 else '未净增长'
        row(LABEL[v],f'{path[v][0,3]:.5f} → {path[v][5,3]:.5f}',peak(parts,0.,0),peak(parts,0.,3),ratio)
    print('\n“首更占对数增量”是每轮第一次更新的实际变化合计，除以全部变化合计。第一次只占 20 次中的一次，即 5%。这个占比只能定位变化发生的时刻，不能推算把每轮改为只更新一次会怎样。\n')
    print('## 先看梯度，再看参数\n')
    print('表中梯度都对第四维的对数标准差求导，负数推动噪声变大。策略项按全池目标权重求均值，全池合计再减去熵系数乘熵导数，抽样合计使用实际训练的逆概率补权。最后两列来自真实参数，正的变化表示增噪。\n')
    print('前三列数值和实际变化都乘了一百万，均为每次更新平均值。实际变化取更新后与更新前标准差之比的自然对数。末列统计参数运动方向与当次抽样负梯度相反的次数占比，两者任一为零时不计入分子。\n')
    for v in ZERO+LOW:
        p=z[v][0]
        print(f"### {LABEL[v]}，熵系数 {BETA[v]}，前 1,000 轮\n")
        table('更新位置','全池策略','全池合计','抽样合计','实际变化','反向占比')
        for s,l in zip(p['parts'],LABELS,strict=True):
            vals=averages(s,float(BETA[v]))
            row(l,*[f'{a:+.1f}' for a in vals[:3]],f'{vals[3]:+.2f}',f'{vals[4]:.2%}')
        print()
    print('## 熵系数 0.0024 继续到 120,000 轮\n')
    print('最后一千轮，按每次更新的平均值看，正数表示第四维实际标准差仍在增加。\n')
    table('数据方法','119,000 → 120,000 轮',*LABELS)
    for v in LOW:
        vals=[averages(s,float(BETA[v]))[3] for s in z[v][-1]['parts']]
        row(LABEL[v],f'{path[v][30,3]:.5f} → {path[v][35,3]:.5f}',*[f'{a:+.2f}' for a in vals])
    print('\n## 怎么核算\n')
    print('同一次更新，先核对两卡的标准差相同，再平均导数。每次更新后的数值来自下一次更新前的记录，最后一次由对应的模型文件补齐。逐次对数变化相加，必须还原两个检查点标准差比值的对数。每段的首更与全程梯度也分别核回每 200 轮的独立汇总。\n')
    print('Adam 会保留前面多次更新的动量，优化器也会调整步长。因此一次更新的实际变化可以和当次负梯度反向。用时间分组不能分离这些作用，也不能直接判断哪种噪声让成功率最高。原熵系数 0.006 组未记录每次更新前的标准差，本表只比较另外两档。')


if __name__=='__main__':
    folder=Path(sys.argv[1])
    path,run=evidence(folder,'all')
    logs=json.loads((folder/'betaPosition144.json').read_bytes())
    assert set(logs)==set(LOW+ZERO)
    z={}
    for v in logs:
        d=json.loads((folder/f'normTrain144{v}.json').read_bytes())
        verify(v,d,run[v],path[v])
        z[v]=audit(v,logs[v],d,path[v])
    show(z,path)
