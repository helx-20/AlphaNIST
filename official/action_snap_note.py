"""Describe signed forecasts at natural training cutoffs. Do not extrapolate to other batches."""
from pathlib import Path
import json,sys
import numpy as np
from action_snap import schedule,STATUS,TERMS
from action_train_end import ARMS,digest
from action_ledger_note import IDS,ratio,ledger

LOCK='1454f6bd25713745a27ac9be37a65cf5787f47ec63fd6969680de581e1d877b8'


def read(path):
    return json.loads(path.read_bytes())


def check(t):
    assert t.ndim==4 and t.shape[0]==2 and t.shape[-2:]==(len(STATUS),len(TERMS))
    assert np.isfinite(t).all()
    n,f,align,opp,ties,ab,x2,xy,z2,se,h=np.moveaxis(t,-1,0)
    for z in (n,f,align,opp,ties,h):
        assert (z==np.floor(z)).all() and (z>=0).all()
    assert np.all((2*n<=h)&(h<=16*n)) and np.all(align+opp+ties==f) and np.all(f<=n)
    assert np.all((0<=ab)&(ab<=n)&(0<=x2)&(x2<=ab))
    assert np.all((0<=z2)&(z2<=x2)&(z2<=n-f))
    assert np.all(ab*ab<=n*x2+1.e-9) and np.all(xy*xy<=f*(x2-z2)+1.e-9)
    assert np.all((xy[:,:,:3]>=0)&(opp[:,:,:3]==0))
    assert np.all(xy[:,:,0]==f[:,:,0]) and np.all(se[:,:,0]==0)
    assert np.all(z2[:,:,0]==0) and np.all(align[:,:,0]==f[:,:,0])
    np.testing.assert_allclose(se,f+x2-2*xy,atol=1.e-10,rtol=0.)
    assert (se>=0).all() and np.all(n.sum(-1)<=160)


def data(root,first,n=4000):
    path=root/f'actionSnapS{first}U{n}.json'
    z=read(path)
    assert digest(root/'action_snap.py')==z['code'] and digest(root/'action_train_end.py')==z['base']
    assert z['first']==first and z['updates']==n and tuple(z['status'])==STATUS and tuple(z['terms'])==TERMS
    assert z['ticks']==schedule(n) and tuple(z['groups'])==ARMS
    full,records=ledger(root,first,n)
    arrays={}
    for tag,g in z['groups'].items():
        assert g['proof']==full[tag]['proof'] and g['model']==records[tag]['model']['sha']
        assert [r['seed'] for r in g['ranks']]==[first,first+1]
        assert all(r['checked']==([32,512,64000] if n==4000 else [32,512]) for r in g['ranks'])
        raw=np.asarray([r['rows'] for r in g['ranks']])
        assert raw.shape[1]==len(z['ticks'])
        check(raw)
        for a,r in zip(raw,full[tag]['ranks'],strict=True):
            counts=a[:,:,0].sum(0)
            flips=a[:,:,1].sum(0)
            for row,fields in [(counts,('fully_closed','one_closed','none_closed')),
                               (flips,('visible','one_open','two_open'))]:
                assert all(num<=sum(u[key] for u in r['groups'].values())
                           for num,key in zip((row[0],row[1]+row[2],row[3]),fields,strict=True))
        arrays[IDS[tag]]=raw.sum((0,1))
    return arrays


def scales(root):
    path=root/'bootScale85.json'
    assert digest(path)==LOCK
    z=read(path)
    g=np.asarray(z['train'])
    a=np.asarray(z['coef'])
    assert a.shape==(2,) and g.shape==(2,4)
    np.testing.assert_allclose(a,np.clip(g[:,1]/g[:,2],0,1),rtol=0.,atol=1.e-13)
    return dict(A=a[1],B=a[0],C=a[1],D=a[0])


def error(row,c):
    n,f,_,_,_,ab,xx,xy,same,se,_=row
    assert n>0
    assert abs(se-(xx-2*xy+f))<1.e-8
    return 1000*(xx*c*c-2*c*xy+f)/n


def constant(row):
    n,f,_,_,_,ab,xx,xy,same,se,_=row
    assert n>0
    mean=f/n
    cov=xy/n-ab*mean/n
    var=xx/n-(ab/n)**2
    gain=1000*mean*(1.-mean)-error(row,1.)
    assert abs(1000*(2*cov-var-(ab/n-mean)**2)-gain)<1.e-8
    return 1000*mean*(1.-mean),gain


def render(root):
    lo=data(root,74)
    hi=data(root,76)
    together={name:lo[name]+hi[name] for name in lo}
    alpha=scales(root)
    print('# 训练中用段末风险分数预测两路成败，误差有多大？')
    print()
    print(f"""只读四条实训曲线原本留存的快照，不追加仿真。每卡每段固定取第 100、200、…、3,900 次更新的 39 个段末。覆盖 {int(sum(v[:,0].sum() for v in together.values())):,} 对分裂。每组两段、每段两卡，每个时点只取刚过去的 32 步内新建的配对。不是随机抽取，不能据此断言所有时刻都一样。训练和[八点成功率判据](ACTION_TRAIN_CN.md)保持原样。

段末若某路已结束，用该路的真实成败，若仍在进行，使用留存的成功分数 1−p。X 为原道减副本道，Y 为两路首次真实终止时的成功差。所有快照都留足 350 步。对每个快照逐卡核回实际训练的分裂数、已结束路数、前八步有效长度、差值绝对值之和、差值平方和和附加项绝对值及平方和。另在每段第 1、16、2,000 次更新核对全部 4,096 道的段末预测与下一段开头的记录。只使用原始 p，不从排序分反推符号。

## 两路均未结束时，预测差是否比直接猜零更好

误差为每对的均方误差乘 1,000，越小越好。猜零的误差等于实际分歧率乘 1,000。缩小一列只把 X 乘上[先前冻结对照](bootScale85.json)的固定系数，A、C 取 {alpha['A']:.4f}，B、D 取 {alpha['B']:.4f}。各组均未按实训记录重拟合。A 和 B 记录了估计值，只有 C 和 D 把原幅差加到策略优势中。

| 组别 | 千轮 | 配对数 | 实际分歧 | 猜零 | 原幅 | 缩小 | 原幅减猜零 | 缩小减猜零 | 同结局占预测平方和 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|""")
    for k in 'ABCD':
        for period,block in [('72–76',lo),('76–80',hi),('合计',together)]:
            r=block[k][3]
            y,raw,shrunk=[error(r,c) for c in (0,1,alpha[k])]
            print(f'| {k} | {period} | {int(r[0]):,} | {int(r[1]):,} | {y:.3f} | {raw:.3f} | {shrunk:.3f} | '
                  f'{raw-y:+.3f} | {shrunk-y:+.3f} | {ratio(r[8],r[6])} |')
    print("""
同结局占比是 Y=0 的配对贡献的 X² 总和占全部 X² 的比例。它只解释逐对误差的来源。即使两路这次都成功，也不能推出两路的成功概率完全相同。

## 只有一路结束时，已知的结局给出了可能的方向

已结束一路若成功，另一道最好也成功，否则两道有分歧。若已结束一路失败，另一道最差也失败。因此 XY 必定非负。用 |X| 预测实际分歧 |Y|，分开列已结束一路成功或失败两种情况。对照用每行实际分歧率作常数，只是同一批样本内的参照。误差仍乘 1,000，常数减预测为正表示预测的均方误差更小。

| 组别 | 已结束一路 | 配对数 | 平均预测分歧 | 实际分歧率 | 常数误差 | 预测误差 | 常数减预测 |
|---|---|---:|---:|---:|---:|---:|---:|""")
    for k,v in together.items():
        for j,title in enumerate(('成功','失败'),1):
            r=v[j]
            ref,gain=constant(r)
            print(f'| {k} | {title} | {int(r[0]):,} | {ratio(r[5],r[0])} | {ratio(r[1],r[0])} | '
                  f'{ref:.3f} | {error(r,1):.3f} | {gain:+.3f} |')
    print("""
## 统计范围

按配对等权，没有把前八步样本数、重要性权重或 PPO 裁剪带入。两路当段都结束时直接用真实成败，逐对验证 X=Y，故不列入误差表。两路跨段后会受到策略更新和后续噪声的影响。这里只回答预测与后来观测是否相符，不把分歧都归给前八步动作，也不能用误差变化代替实际成功率。

[前四千轮分项](actionSnapS74U4000.json) · [后四千轮分项](actionSnapS76U4000.json) · [逐对复算](action_snap.py) · [误差表](action_snap_note.py) · [全量分裂统计](ACTION_LEDGER80_CN.md)""")


if __name__=='__main__':
    render(Path(sys.argv[1]))
