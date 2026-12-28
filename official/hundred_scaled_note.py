"""Single common multiplier, not identical action-standard-deviation vectors."""
from pathlib import Path
import sys
import numpy as np
from hundred_scaled_stats import ALL,effects,SEED,START,CELLS,CODES,PAIRS
from hundred_note import read,N,heading,row,NAME,fmt,pairname,entry
from fixed_five import verify


def check(root):
    d=read(root/'hundredScaleStats103.json')
    assert d['source']=='hundredScaleCheck103.json'
    a=read(root/d['source'],d['sha'])
    verify(a)
    assert d['family']==len(d['items'])==12 and d['seed']==SEED and d['draws']==5000
    assert d['trials']==N and d['slots']==37530 and a['scale']==.6
    assert list(d['keys'])==list(ALL) and list(d['keys'].values())==a['order']==[START,*CELLS]
    assert d['successes']['start']==101793
    t={m:a['totals'][k] for m,k in d['keys'].items()}
    assert {m:r['success'] for m,r in t.items()}==d['successes']
    x=np.array([[t[m][k] for m in ALL] for k in ('by_task','safety','timeout')]).transpose(0,2,1)
    assert x.shape==(3,5,10) and (x.sum(0)==20480).all()
    pieces=effects(x)
    assert list(pieces)==list(d['items'])
    for key,v in pieces.items():
        assert (v.sum(0)==0).all()
        assert abs(d['items'][key]['pp']-v[0].sum()/1024)<1.e-9
    return d,t,pieces


def main(d,records,parts):
    print('# 推理噪声降到各自的六成，十万轮表现如何？\n')
    print('第 100 千轮，'+ '，'.join(NAME[m]+f"失败 {N-records[m+'100']['success']} 局" for m in CODES)+'。每组五库 102,400 局，起点失败 607 局。只在推理副本上乘 0.6，各组八维标准差仍可不同。评测均从原始初态开局。\n')
    print('## 同一倍率下的结果\n')
    heading(['训练线','千轮','成功率','失败','安全失败','纯超时'])
    for label in ALL:
        m=label.rstrip('0123456789')
        a=label[len(m):] or '84'
        v=records[label]
        row([NAME[m],a,f"{v['success']/N:.4%}",N-v['success'],sum(v['safety']),sum(v['timeout'])])
    print('\n## 预先列出的 12 项比较\n')
    heading(['比较','净增成功数','成功率差和同时区间（百分点）','安全失败减少','超时减少'])
    names={l+'_'+r:pairname(l,r)+'（100 千轮）' for l,r in PAIRS}
    for m in CODES:
        for a in (84,88,92):
            key='start' if a==84 else m+str(a)
            names[m+'100_'+key]=NAME[m]+f' 100 减 {a} 千轮'
    assert list(names)==list(parts)
    for key,name in names.items():
        a,b,c=parts[key].sum(1)
        row([name,fmt(a),entry(d['items'][key]),fmt(-b),fmt(-c)])
    print('\n同一初态槽的不同道和不同模型共同重抽，分五库五任务 25 层，37,530 个槽，5,000 次，12 项同时 95% 区间。区间只覆盖这些训练轨迹的评测抽样。这里只比较固定轮次，不代替原噪声下的末四点主比较。')
    print('\n[辅助计划](HUNDRED_SCALE_CN.md) · [原噪声长训结果](HUNDRED_RESULT_CN.md) · [逐项区间](hundredScaleStats103.json) · [五库记录核对](hundredScaleCheck103.json)')


if __name__=='__main__':
    main(*check(Path(sys.argv[1])))
