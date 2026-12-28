"""Report coverage and concentration separately. Keep the natural testing exposure."""
import json,sys
from pathlib import Path
import numpy as np
from dense_stage_note import TASKS,heading,row
from hundred_partner import digest
from hundred_partner_note import NAMES


def detail(d):
    total=np.array(d['groups']).sum(0)
    assert total.shape==(3,3,6)
    a=total.sum(1)
    np.testing.assert_array_equal(a[:,3],d['by_native'])
    assert a[2,3]+d['hypothetical_remaining']==d['scaled']
    return a


def cumulative(label,v):
    a=detail(v)
    c,f=a[2,1],a[2,3]
    row([label,*v['repeat'],*v['by_native'],int(c),
         f'{f/c:.2%}' if c else '—',f'{f/v["scaled"]:.2%}' if v['scaled'] else '—'])


def cols(title):
    heading([title,'原噪声重复槽','六成重复槽','两档都重复','六成失败来自 0 次','来自 1 次','来自 ≥2 次','≥2 次组试次','该组失败率','该组覆盖率'])


def main(root,end):
    p=root/f'hundredOverlap{end}.json'
    r=json.loads(p.read_bytes())
    assert r['end']==end
    for f,h in r['inputs'].items():
        assert digest(root/f)==h
    d=r['rows']
    z=d['MR']
    a=detail(z)
    k=z['hypothetical_remaining']
    print(f'# 原噪声下的失败名单能覆盖多少六成噪声下的失败？第 {end} 千轮\n')
    print(f'对加份重开组，原噪声下有 **{z["repeat"][0]} 个初态槽至少失败两次**。同一模型将推理噪声降至六成后，'
          f'这些初态的 {int(a[2,1]):,} 次评测里失败 {int(a[2,3]):,} 次，占全部 {z["scaled"]:,} 次失败的 {a[2,3]/z["scaled"]:.1%}。'
          f'原噪声下从未观察到失败的 {int(a[0,0]):,} 个槽则有 {int(a[0,3]):,} 次失败。'
          '按槽观察到的失败率和对全部失败的覆盖率，回答的是两个不同问题。\n')
    print('## 加份重开组的三类初态\n')
    heading(['原噪声失败次数','初态槽','评测试次','原噪声失败','六成噪声失败','六成失败率','占六成全部失败'])
    for name,(s,n,x,y,*_) in zip(['0','1','至少 2'],a,strict=True):
        row([name,f'{int(s):,}',f'{int(n):,}',int(x),int(y),f'{y/n:.3%}' if n else '—',f'{y/z["scaled"]:.1%}'])
    print(f'\n假设能消除原噪声重复槽对应的全部六成噪声失败，其余试次不变，仍剩 {k} 次失败，'
          f'距离不超过 102 次还需减少 {max(0,k-102)} 次。'
          f'如果改用[六成自身的重复名单](HUNDRED_PARTNER_{end}_CN.md)，则是另一组初态。这个算例依赖已观察到的评测结果，不能当成未来训练的上限。\n')
    print('## 两档名单的交集\n')
    print('重复槽指在本档至少失败两次的初态槽。第四到第六个数按原噪声的失败次数拆分六成噪声的失败局数。末三列只看原噪声至少失败两次的那组。失败率以该组试次为分母，覆盖率以该行六成噪声下全部失败为分母。\n')
    cols('训练数据')
    for label,v in NAMES.items():
        cumulative(v,d[label])
    print('\n## 加份重开组分任务\n')
    cols('任务')
    for t,v in zip(TASKS,z['by_task'],strict=True):
        cumulative(t,v)
    print('\n## 只比较同一槽内不同试次\n')
    print('两档噪声共享评测初态和道号。下表先取六成噪声失败且同槽测过多次的试次，再查看原噪声下同一个试次、或同槽内均匀选的另一个试次是否失败。后一列按每个失败一票折算，未把同一初态的有序对当成独立样本。\n')
    heading(['训练数据','六成失败','只测一次','可配对失败','原噪声同一试次也失败','原噪声另一试次也失败（折算）'])
    for label,v in NAMES.items():
        s=d[label]
        row([v,s['scaled'],s['singleton_scaled'],s['eligible_scaled'],s['same_failure'],f'{s["other_failure"]:.2f}'])
    print('\n每组五库共 102,400 局、37,530 个初态槽，按库、任务、槽配对。测试次数不等，测一次的槽永远不会落入重复槽。两档均用同一批测试初态，这些比例只作描述，不能解释为跨库预测精度。没有把测试名单用于训练。')
    print(f'\n[分项汇总]({p.name}) · [复算脚本](hundred_overlap.py) · [枚举检查](test_hundred_overlap.py)')


if __name__=='__main__':
    main(Path(sys.argv[1]),int(sys.argv[2]))
