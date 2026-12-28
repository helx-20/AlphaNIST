"""Reconcile native and fixed-scale policy contrasts with the five paired banks."""
from pathlib import Path
import sys
import numpy as np
from dense_stage_note import read,heading,row
from fixed_five import TASKS
from common_noise_panel import ORDER,SEED,PLAN,SOURCES,PAIR,effects,verify

def entry(v):
    if v['joint'] is None:
        return '未定'
    l,h=v['joint']
    return f"{v['pp']:+.3f} [{l:+.3f}, {h:+.3f}]"

def report(root):
    r=read(root/'noiseCommonCheck97.json')
    verify(r)
    assert r['order']==list(ORDER) and r['seed']==SEED and r['reps']==5000
    assert r['family']==len(r['items'])==9 and r['plan']==PLAN and r['inputs']==SOURCES
    assert tuple(r['tasks'])==tuple(TASKS) and r['slots']==37530 and r['trials']==102400
    for k,h in SOURCES.items():
        read(root/k,h)
    labels=['加份重开减加份','加份重开减原库','加份减原库']
    before=np.array([r['totals'][k]['success'] for k in ORDER])
    assert list(before[[3,3,2]]-before[[2,1,1]])==[56,131,75]
    m=np.array(r['counts'])
    assert m.shape==(3,5,7) and (m.sum(0)==20480).all()
    np.testing.assert_array_equal(m[0].sum(0),before)
    print('# 统一到第 84 千轮的动作噪声，三组相差多少？\n')
    x=r['items']
    found=[name for name,k in zip(labels,PAIR,strict=True) if x[k]['joint'] and x[k]['joint'][0]>0]
    print(('固定噪声后，同时区间下端大于零的组间比较有'+ '、'.join(found)+'。' if found else '固定噪声后，三项组间差的同时区间下端均未高于零。')+'这次只看第 88 千轮。原噪声下的四点均值仍按[短段方案](RETURN_RESULT_CN.md)解读。\n')
    heading(['训练线','轮次（千）','标准差来源（千）','成功数','成功率','安全失败','纯超时'])
    for i,k in enumerate(ORDER):
        g=r['totals'][k]
        row([['起点','原库','加份','加份重开','原库','加份','加份重开'][i],
             88 if i else 84,88 if 0<i<4 else 84,g['success'],f"{g['success']/102400:.4%}",sum(g['safety']),sum(g['timeout'])])
    print('\n加份指每个任务的训练初态总份数翻倍，额外份数按历史成败分歧程度分配。重开仅在训练中使用，每次评测都从原始初态开始。统一噪声只替换推理副本里八维动作标准差，保留每个模型自身的均值网络和观测归一化。\n')
    heading(['固定噪声下的比较','净增成功数','成功率差（百分点）与同时区间','安全失败减少','超时减少'])
    names=[*labels,'原库减起点','加份减起点','加份重开减起点',*['与各自原噪声之差，'+s for s in labels]]
    for name,(k,mat) in zip(names,effects(m).items(),strict=True):
        v=x[k]
        np.testing.assert_array_equal(mat,v['parts'])
        a,b,c=mat.sum(1)
        assert v['net']==a and a+b+c==0 and abs(v['pp']-a/1024)<1.e-10
        row([name,f'{a:+.0f}',entry(v),f'{-b:+.0f}',f'{-c:+.0f}'])
    print('\n末三行各为固定噪声组间差减去原噪声组间差。正值表示统一到起点噪声后，前者相对后者多赢了几局。\n')
    heading(['固定噪声下净增成功数','大齿轮','16 毫米销','12 毫米销','8 毫米杆','RJ45'])
    for name,k in zip(labels,PAIR,strict=True):
        row([name,*[f'{v:+.0f}' for v in x[k]['parts'][0]]])
    print('\n每格 102,400 局，五库五任务内按 37,530 个初态槽配对重抽 5,000 次，九项同时 95% 区间。分任务只列描述。设计时已知各自原噪声成绩。区间只涵盖这批模型的评测误差，未覆盖重复训练。')
    print('\n[比较计划](COMMON_NOISE_CN.md) · [两端交叉](RETURN_NOISE_RESULT_CN.md) · [逐项数据](noiseCommonCheck97.json) · [派生模型核对](noiseCommon97both.json)')

if __name__=='__main__':
    report(Path(sys.argv[1]))
