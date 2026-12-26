"""Break the existing held-out contrasts down by outcome using paired slot-level evidence."""
import sys
import numpy as np
from pathlib import Path
from failure_parts import cross,CLASSES
from failure_design_note import read,NAME,header,line
from failure_design import source,ARMS,VAL,AXES


def assemble(raw,ratios,totals):
    assert raw.ndim==4 and raw.shape[-2:]==(3,2)
    assert ratios.shape==(3,raw.shape[1]-1) and np.all(ratios>0.)
    assert np.equal(ratios[0],1.).all()
    # A class total in the chosen law already has h/q_0. Keep h itself separate.
    mapped=np.einsum('bgct,kg->bkct',raw[:,:-1],1./ratios)
    ledger=np.concatenate((mapped,raw[:,[-1]]),axis=1)
    np.testing.assert_allclose(ledger.sum(2),totals[:,:,[4,5]],rtol=1.e-10,atol=1.e-6)
    denom=totals[:,:,3].sum(0)
    np.testing.assert_array_equal(denom,np.full(4,denom[0]))
    cost=totals[:,:,1].sum(0)/totals[:,:,0].sum(0)
    means=ledger.sum(0)/denom[:,None,None]
    result=means*cost[:,None,None]
    base=result[0].sum(0)
    assert np.all(base>0.)
    diff=(result-result[0])/base
    # Ordered decomposition. First change the moments at C_0, then the global cost.
    only=(means-means[0])*cost[0]/base
    time=(cost-cost[0])[:,None]*means.sum(1)/base
    np.testing.assert_allclose(diff.sum(1),only.sum(1)+time,rtol=1.e-10,atol=1.e-12)
    return diff,only,time


def report(root,pin):
    review,fit=read(root)
    parts=source(root/'failureParts81.json',pin)
    assert tuple(parts['classes'])==CLASSES and parts['measures']==['raw','adam']
    assert parts['source']==review['files'][VAL]
    obs=source(root/VAL,parts['source'])
    g=np.asarray(parts['values'])
    assert g.shape==(96,31,3,2) and np.isfinite(g).all()
    cross(g,obs)
    r=np.asarray(fit['layout']['mass'])
    ratios=np.vstack([np.ones_like(r)]+[fit['solutions'][k]['mass']/r for k in ARMS[1:3]])
    diff,only,time=assemble(g,ratios,np.asarray(review['batch_moments']))
    print('# 哪类开局改变了换表后的梯度波动')
    print()
    print('用逐槽表独立留出的 96 个双卡批回读每局初态、结局和两种梯度二阶矩。三类互斥，成功和安全失败同时出现时计入安全失败。'
          '每一行只解释[原有比较](FAILURE_DESIGN_RESULT_CN.md)的一个点估计。没有按结局筛选训练样本，也没有增加检验。')
    print()
    print('## 各类的贡献，已计入局长变化')
    print()
    print('分母统一取十档表同一尺度的总量。每列用新方案的平均步数乘以该类的二阶矩贡献，再扣除十档对应量。'
          '前三个数字加起来是总变化，负数表示降低。')
    print()
    for second in (False,True):
        if second:
            print('## 先换权重，再换局长')
            print()
            print('为区分权重和局长的影响，先把所有方案都按十档表的局长计算，再换成各自的局长。两步相加仍是同一个总变化。'
                  '最后一步含两者交互，换顺序会改变拆分。')
            print()
        header('梯度尺度','开局方案','成功','安全失败','纯超时',*(['再换局长'] if second else []),'合计')
        for j,t in enumerate(('原始','固定 Adam 分母')):
            for i,name in enumerate(ARMS[1:],1):
                y=review['intervals']['rows'][name+':'+AXES[j+1]]['value']
                np.testing.assert_allclose(diff[i,:,j].sum(),y,atol=1.e-11)
                values=[*only[i,:,j],time[i,j]] if second else diff[i,:,j]
                line(t,NAME[name],*[f'{v:+.3%}'.replace('-','−') for v in [*values,y]])
        print()
    print('记初态实际抽样概率为 h，新方案概率为 q。按步中心化的原逐局量已含目标权重平方，换表只乘 h/q。'
          '三类都按全体参照开局数作分母。先按每批和每个风险组核回两列总量，再逐批按结局核回原记录。最后与九项表中的六个梯度差逐项核对。')
    print()
    print('结局用于事后记账，不能作为动作前的关键性标签。各分项没有单独估计区间，不据此改变方案选择。')
    print()
    print('[原有九项](FAILURE_DESIGN_RESULT_CN.md) · [交叉汇总](failureParts81.json) · [读取程序](failure_parts.py) · [计算程序](failure_parts_note.py)')


if __name__=='__main__':
    report(Path(sys.argv[1]),sys.argv[2])
