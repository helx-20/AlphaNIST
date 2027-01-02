"""Relate the all-minibatch coverage to the non-diagonal sampling error bound."""
from pathlib import Path
import sys, json
import numpy as np
from global_mass import LAYOUT, check


SETS=[LAYOUT["original"][0],*LAYOUT["warm"]]
BINS=[(1,1),(2,4),(5,9),(10,19),(20,20)]


def metric(z,spec,u=2000):
    v=check(z,spec,u)
    a=z['conditional']
    assert a['ranks']==2 and a['rollout_rows']==262144
    h,f,e=(np.array(a[k]) for k in ('uses','failures','energy'))
    n=np.arange(1,21)
    trace=(20/n-1)*e/(u*a['rollout_rows']**2)
    assert np.isclose(trace.sum(),a['proxy'],rtol=1.e-9,atol=0)
    assert trace[-1]==0 and np.all(trace[:-1]>=0)
    ranges=np.array([[(w[(n>=l)&(n<=r)]).sum() for w in (h,f,e,trace)] for l,r in BINS])
    np.testing.assert_allclose(ranges.sum(0),np.array([w.sum() for w in (h,f,e,trace)]))
    pct=ranges/ranges.sum(0)
    assert abs(pct[-1,1]-v['share'])<1.e-10
    assert np.isclose(pct[-1,2],v['mass'])
    blocks=np.array([[b['bound'][0],*b['reference']] for b in a['blocks']])
    assert (blocks>=0).all() and (blocks[:,1]>0).all()
    return dict(**v,base=spec[1],p=pct,diag=float(trace.sum()),drawn=float(n@f/f.sum()),
                per=1-blocks[:,0]/blocks[:,1])


def row(*args):
    print('| '+' | '.join(map(str,args))+' |')


def head(*args):
    print()
    row(*args)
    row('---',*(['---:']*(len(args)-1)))


def emit(root):
    rows=[metric(json.loads((root/f'mass{s[4]}130.json').read_bytes()),s) for s in SETS]
    print('# 三个起点的按梯度补权抽样，什么样的数据每批都用？')
    print()
    print(f"从 84,000 轮出发，在后续 2,000 轮中，每小批都使用的行只占 {rows[0]['rows']:.2%}，却占策略梯度平方和的 {rows[0]['mass']:.2%}。给定各轮训练池，首小批的梯度方差相对同池均匀抽样至少下降 {rows[0]['improvement']:.2%}。")
    print()
    print("这是修正版仿真器已经启动的最后一组单池记录。将早先两个高分模型的同类训练放在旁边，每组都从各自起点开始。三个起点模型、数据和学习率路径有差别，仅作方法诊断。后续主线已经回到原版。")
    print()
    print('## 每轮 20 个小批里，每一行分到几次')
    print()
    print("每卡每轮采 131,072 行，两卡合计 262,144 行。每批共取 65,536 行，20 批平均每行 5 次。按策略梯度平方范数分配 1 至 20 次，记次数为 n，每次乘 5/n。固定数据和参数，每行进指定小批的概率为 n/20，因此在小批平均梯度里的期望系数等于整池行数的倒数。")
    head("起点轮数","失败终止行","其中每批必用","占失败终止行","每个失败行平均用几次","每批必用行占全部行","占梯度平方和")
    for r in rows:
        row(f"{r['base']:,}",f"{r['total']:,}",f"{r['failed']:,}",f"{r['share']:.2%}",f"{r['drawn']:.2f}",f"{r['rows']:.2%}",f"{r['mass']:.2%}")
    print()
    print('失败终止行只算出现安全失败或纯超时的那一步。平均使用次数增加时，一行分到每次的权重同步减小。梯度平方和按全部行的未中心化范数计算，包含熵项。')
    print()
    print('## 固定训练池后，首批波动还剩多少')
    head('起点轮数','均匀方差下界','新方差上界','至少下降','每百轮降幅下界最小值','每百轮降幅下界最大值')
    for r in rows:
        row(f"{r['base']:,}",f"{r['lower']:.6f}",f"{r['upper']:.6f}",f"{r['improvement']:.2%}",f"{min(r['per']):.2%}",f"{max(r['per']):.2%}")
    print()
    print('方差按策略平均梯度的协方差迹计算。先对全程各轮的上界、下界分别取均值，再计算 1 减两者之比。末两列把每百轮单独计算后取两个端点。均匀抽样参照为每张卡内无放回。新抽法的上界计入同次数类内的打乱和循环起点变化。')
    print()
    print('## 哪一档造成剩下的单行波动')
    print()
    print('一行入选时，相对这行原本的整池贡献，倍率为 20/n，未入选时为零。其均值为 1，方差为 20/n − 1。把行梯度平方乘该值再按组求和，得到单行波动项。各行相互关联，表内最后一列只分解单行项，行与行的协方差由上表的界处理。')
    head('起点轮数','次数','行数占比','失败终止行占比','梯度平方和占比','单行波动项占比')
    for r in rows:
        for (l,h),x in zip(BINS,r['p'],strict=True):
            row(f"{r['base']:,}",str(l) if l==h else f'{l}–{h}',*(f'{q:.2%}' for q in x))
    print()
    print('同一行每批都用，它对这个抽样步骤的直接波动为零。下一轮新采样的轨迹会变，同一轮的 20 次更新也会改变参数。以上结果不涵盖这两类变化，不能把首批的降幅换算成最终成功率。')
    print()
    print('输入为 massgsb130.json、massgsy130.json、massgsx130.json。复算用 global_mass.py 和 mass_anchor_note.py。')


if __name__=='__main__':
    emit(Path(sys.argv[1]))
