"""Count repeated errors without calling different checkpoints independent training replicates."""
import sys
from pathlib import Path
import numpy as np
from dense_stage_note import read,heading,row,TASKS,N
from hundred_history import CODES,PAIRS,WINS,WINDOWS,LABELS
from hundred_note import NAME,PERIOD,fmt,pairname
from fixed_five import verify

LIMIT=102


def check(root,last):
    data=read(root/f'hundredRepeat{last}.json')
    assert data['slots']==37530 and data['trials']==N and data['end']==last
    assert tuple(data['labels'])==tuple(LABELS)
    span=data['windows']
    assert tuple(span)==WINS[:len(span)] and max(WINDOWS[span[-1]])==last
    expected=None
    for w in span:
        for m in CODES:
            g=data['groups'][m+'_'+w]
            hit,events,once=[np.array(g['slot_view'][k]) for k in ('ages','events','only_once')]
            h=np.array(g['repeat'])
            c=np.array(g['counts'])
            assert (hit.sum(-1)*np.arange(hit.shape[1])).sum()==N
            if expected is None:
                expected=hit.sum(-1)
            np.testing.assert_array_equal(hit.sum(-1),expected)
            assert hit.sum()==37530 and hit[:,1,:].sum()==8383
            assert (hit[:,:,1]>=once).all() and h.shape==(5,5) and c.shape==(5,4,5)
            assert (h.sum(1)==20480).all() and (c.sum(2)==20480).all()
            assert g['eligible']==94017 and events.sum()==g['events']+g['singletons']
            np.testing.assert_array_equal(h@np.arange(5),events.sum((1,2)))
            np.testing.assert_array_equal(h@np.arange(5),c[:,:,1:].sum((1,2)))
        for i,a in enumerate(WINDOWS[w]):
            name=f'hundredPoint{a}.json'
            r=read(root/name,data['inputs'][name])
            verify(r)
            for m,k in zip(CODES,r['order'][1:],strict=True):
                y=np.array(data['groups'][m+'_'+w]['counts'])[:,i,:]
                u=r['totals'][k]
                np.testing.assert_array_equal(y[:,0],u['by_task'])
                np.testing.assert_array_equal(y[:,1:4].sum(1),u['safety'])
                np.testing.assert_array_equal(y[:,4],u['timeout'])
    for k,v in data['changes'].items():
        i,j,q=k.split('_')
        if i in CODES:
            x,y=i+'_'+j,i+'_'+q
        else:
            x,y=q+'_'+i,j+'_'+i
        t=np.array(v['matrix'])
        assert t.shape==(5,5) and t.sum()==N and t.min()>=0
        np.testing.assert_array_equal(t.sum(1),np.sum(data['groups'][x]['repeat'],axis=0))
        np.testing.assert_array_equal(t.sum(0),np.sum(data['groups'][y]['repeat'],axis=0))
        assert v['net']==sum(v['per_point'])==(t.sum(1)-t.sum(0))@np.arange(5)/4
    return data


def show(data):
    span=data['windows']
    groups=data['groups']
    v=data['changes']
    print('# 哪些失败会在四个检查点里重复出现？\n')
    print('每个窗口为四个不同模型，每个模型都评测相同的 102,400 个试次。先按初态看，合并同库、同任务、同槽的所有试次。再按固定试次看，额外要求同一评测批、同一并行道。一个初态可能出现在多次试验中。\n')
    w=span[-1]
    r=groups['MR_'+w]
    once=np.sum(r['slot_view']['only_once'])
    n=r['events']+r['singletons']
    print(f"**第 {PERIOD[w]} 千轮的加份重开组**共记录 {n:,} 次失败，其中 {once:,} 次（{once/n:.1%}）对应的初态在四个检查点、所有重复试次合计只失败过一次。")
    if once>4*LIMIT:
        print(f"\n即使把其他初态上的失败全消掉，原来仅出现一次的失败全都保留，每点平均仍有 {once/4:,.2f} 次失败。若要求这四个点都不超过 {LIMIT} 次失败，至少还要解决 {once-4*LIMIT:,} 次、即这部分的 {1-4*LIMIT/once:.1%}。这是假设不新增失败的计数例子，不是未来策略的上限，也不限制单个模型能否达标。")
    print('\n## 同一初态的所有试次合并\n')
    print('原库组保持原训练数据，加份组将每个任务的初态总份数翻倍，新增份数集中在历史上有成有败的初态。重开组在加份基础上允许从训练失败前八步重开。表内都用各自原始动作噪声。\n')
    heading(['千轮','训练线','失败总次数','失败过的初态数','只失败一次','其中每点测试不止一次','至少两个检查点失败的初态数'])
    for w in span:
        for m in CODES:
            a=groups[m+'_'+w]['slot_view']
            hits=np.array(a['ages'])
            one=np.array(a['only_once'])
            row([PERIOD[w],NAME[m],np.sum(a['events']),hits[:,:,1:].sum(),one.sum(),one[:,2:].sum(),hits[:,:,2:].sum()])
    print('\n同一个初态在每点试了几次，决定了它有多少次机会被记为重复失败。37,530 个初态中有 8,383 个每点只试一次。下表仅取每点试了多次的初态。对每次失败，在其余三个检查点上分别算原试次的失败比例，以及同一初态其他试次的平均失败比例，再按最初的失败次数平均。\n')
    heading(['千轮','训练线','纳入失败次数','同一试次再失败','同初态其他试次失败'])
    for w in span:
        for m in CODES:
            g=groups[m+'_'+w]
            den=g['events']*3
            row([PERIOD[w],NAME[m],g['events'],*[f'{g[k]/den:.2%}' if den else '无失败' for k in ('same','other')]])
    print('\n## 按固定试次看失败次数\n')
    heading(['千轮','训练线','0 次','1 次','2 次','3 次','4 次'])
    for w in span:
        for m in CODES:
            row([PERIOD[w],NAME[m],*np.sum(groups[m+'_'+w]['repeat'],axis=0)])
    print('\n以下用同一试次失败次数的转移拆分平均成功数变化。原先失败过、后来四次全成功，记在第一列。原先全成功、后来出现失败，记负数。两边都失败过，只算次数差。每一项先合计再除以四。组间比较由对照组换到左组，时间比较由前窗换到后窗。\n')
    heading(['比较','原有失败消失','新出现失败','两边都失败过','每点净增成功'])
    for w in span:
        for l,r in PAIRS:
            x=v[w+'_'+l+'_'+r]
            row([PERIOD[w]+' '+pairname(l,r),*map(fmt,x['per_point']),fmt(x['net'])])
    for w,u in zip(span,span[1:]):
        for m in CODES:
            x=v[m+'_'+w+'_'+u]
            row([NAME[m]+' '+PERIOD[w]+' → '+PERIOD[u],*map(fmt,x['per_point']),fmt(x['net'])])
    print('\n## 每点平均失败发生在哪里\n')
    heading(['千轮','训练线','安全失败 1–8 步','安全失败 9–32 步','安全失败 33–375 步','纯超时'])
    for w in span:
        for m in CODES:
            cnt=np.sum(groups[m+'_'+w]['counts'],axis=(0,1))/4
            row([PERIOD[w],NAME[m],*[f'{z:.2f}' for z in cnt[1:]]])
    if len(span)>1:
        print('\n## 本窗与上一窗的对应关系\n')
        w,u=span[-2:]
        print(f'下表每行是第 {PERIOD[w]} 千轮失败次数，每列是第 {PERIOD[u]} 千轮失败次数。单位为固定试次数。')
        for m in CODES:
            print()
            heading([NAME[m]+'，前窗 ↓  后窗 →','0','1','2','3','4'])
            for i,y in enumerate(v[m+'_'+w+'_'+u]['matrix']):
                row([i,*y])
    print('\n四个检查点有共同训练历史，试次间也可能相关。这是事后统计，不把仅见一次的失败认定为不可学习的随机事件。所有测试记录只用于分析，不进入训练。')
    print(f"\n[长训设计](LONG_RUN_CN.md) · [逐项计数和转移表](hundredRepeat{data['end']}.json) · [复算程序](hundred_history.py)")


if __name__=='__main__':
    show(check(Path(sys.argv[1]),int(sys.argv[2])))
