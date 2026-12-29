"""Exact decomposition of the slot-match probability on observed failure weights."""
from pathlib import Path
import math
import sys
from wide_real_note import read,ZH,line


def indices(rows,cross):
    def one(r):
        v=r['cells']['all']['all']['loss']
        a,b,q=(v['left'],v['right'],v['cross']) if cross else (v['mass'],v['mass'],v['square'])
        assert a>0 and b>0
        return a,b,q
    x,y,c=one(rows[-1])
    pairs=[]
    for t in rows[:-1]:
        a,b,q=one(t)
        pairs.append(((a/x)*(b/y),q/(a*b)))
    total=c/(x*y)
    assert math.isclose(sum(z*w for z,w in pairs),total,rel_tol=1e-10)
    return total,pairs


def split(new,old,cross=False):
    a,c=indices(new,cross)
    b,d=indices(old,cross)
    by_task=[]
    for (s,u),(t,v) in zip(c,d,strict=True):
        mass=(s-t)*(u+v)/2
        within=(s+t)*(u-v)/2
        assert math.isclose(s*u-t*v,mass+within,abs_tol=1e-16)
        by_task.append([mass,within,s*u-t*v])
    total=[sum(r) for r in zip(*by_task,strict=True)]
    assert math.isclose(total[2],a-b,abs_tol=1e-15)
    return by_task+[total]


def sources(r):
    d=r['cells']
    a,b,c=[d[k]['all']['loss'] for k in ('fresh','restarted','all')]
    u,v,w=a['square'],b['square'],c['square']
    cross=w-u-v
    assert -1e-9<=cross<=2*(u*v)**.5+1e-8
    assert math.isclose(c['mass'],a['mass']+b['mass'])
    return b['mass']/c['mass'],u/w,cross/w,v/w


def numbers(a):
    return [f'{x*1e6:+.2f}' for x in a]


def report(base,full):
    arms=['M','MR']+(['V','VR'] if full else [])
    tables=read(base,arms)
    links=[('MR','M')]+([('V','M'),('VR','MR'),('VR','V')] if full else [])
    print('# 失败权重的集中来自任务之间还是任务内部？\n')
    print('从同一段训练的失败中，按终止行的归一化损失权重有放回抽两次。'
          '两次命中相同原始初态的概率等于有效初态数的倒数。'
          '另列前后半段各抽一次。表内均为每百万对，正数表示换组后更集中。'
          '同一原始初态可能在读档后从不同物理位置开始。\n')
    print('任务 t 在两次抽取中权重份额的乘积记 s，已知两次都抽到该任务时，抽到同一原始初态的概率记 u。'
          '总概率是各任务 su 的和。两组之差按 Δs × 两组 u 的平均值，加上两组 s 的平均值 × Δu 分解。'
          '全段两抽时 s 是份额平方，前后各抽一次时 s 是前后份额乘积。表内按未舍入值相加。\n')
    print('## 对照和任务分项\n')
    line('千轮','比较','任务','全段份额','全段任务内','全段合计','跨半段份额','跨半段任务内','跨半段合计')
    line('---','---','---',*['---:']*6)
    for k in (88,92):
        for a,b in links:
            p,q=[split(tables[k,a],tables[k,b],x) for x in (False,True)]
            for j in (5,0,1,2,3,4):
                line(f'{k-4}–{k}',a+'−'+b,ZH[j],*numbers(p[j]+q[j]))
    print('\n## 两次抽取中读档的作用\n')
    print('首列比例为读档产生的失败权重份额。后三列只看全段两抽且命中同一初态的配对，'
          '按从头、读档分解。各初态两类失败权重为 x、y，三项依次累加 x²、2xy、y²，再除以合并后的平方和。\n')
    line('千轮','组','任务','读档权重份额','两次从头','一次从头一次读档','两次读档')
    line('---','---','---',*['---:']*4)
    for k in (88,92):
        for m in arms:
            if not m.endswith('R'):
                continue
            for j in (5,0,1,2,3,4):
                line(f'{k-4}–{k}',m,ZH[j],*[f'{v:.2%}' for v in sources(tables[k,m][j])])
    f='RESULT' if full else 'BASE'
    print(f'\n[覆盖表与原始汇总](WIDE_EXPOSURE_{f}_CN.md)给出各组定义、有效数和失败量。'
          '这项分解没有把训练记录当成独立复训，也不能把集中度变化解释为梯度方差或成功率变化。')


if __name__=='__main__':
    assert sys.argv[2] in ('base','full')
    report(Path(sys.argv[1]),sys.argv[2]=='full')
