"""Read-only endpoint report, separate from the two-point comparisons."""
from pathlib import Path
import sys
import numpy as np
from dense_stage_note import read,N,ci,heading,row,TASKS


def report(root,stage):
    assert stage in ('base','all')
    f='packetScaled97'+stage+'.json'
    x=read(root/f)
    d=read(root/x['source'],x['sha'])
    v=read(root/x['native'],x['native_sha'])
    assert x['family']==len(x['items'])==(12 if stage=='base' else 42)
    assert x['tests']==d['trials']==N and d['slots']==x['slots']==37530
    assert x['draws']==5000 and d['scale']==.6 and x['successes']['S']==101793 and x['raw']['S']==101378
    assert list(x['keys'].values())==d['order']
    desc={'S':'84 千轮起点','P':'原库常规','B':'原库平衡分组','R':'原库随机分组',
          'D':'加七倍常规','DB':'加七倍平衡分组','DRand':'加七倍随机分组'}
    print('# 平衡分组训练到第 86 千轮，推理噪声统一乘 0.6\n')
    print('按[事先写下的方案](PACKET_SCALE_CN.md)，每组只把自己的八维动作标准差乘以 0.6。'
          '各组绝对噪声仍可能不同。S 是共同起点。其他组均从这个起点训练 2,000 轮。'
          '七关节限幅均为 0.9 倍。测试从原始初态开始。'
          '这张表只看末点，原噪声下的两点均值仍是主要结果。\n')
    heading(['组','训练数据','原噪声成功率','六成噪声成功率','六成失败','其中安全失败','其中纯超时','六成比起点多成功'])
    for (k,label),name in zip(x['keys'].items(),v['order'],strict=True):
        r=d['totals'][label]
        s=r['success']
        assert s==x['successes'][k] and s+sum(r['safety'])+sum(r['timeout'])==N
        assert x['raw'][k]==v['totals'][name]['success']
        row([k,desc[k],f'{x["raw"][k]/N:.4%}',f'{s/N:.4%}',N-s,sum(r['safety']),sum(r['timeout']),f'{s-101793:+,}'])
    print('\n## 同倍率下的成功率差，以及改变倍率后的差异\n')
    print('列内先用左组减右组。倍率影响等于这两个组在六成噪声下的差减去原噪声下的差。'
          '正值表示调小噪声后左组相对更有利。两列都用百分点，方括号内给出 95% 同时区间。'
          '各任务列为六成噪声下的成功局数差。\n')
    heading(['比较','六成差','倍率影响',*TASKS,'合计'])
    for k,t in x['items'].items():
        if k.startswith('change_'):
            continue
        a,b=k.split('_')
        l,r=[d['totals'][x['keys'][key]] for key in (a,b)]
        u=np.subtract(l['by_task'],r['by_task'])
        assert u.sum()==l['success']-r['success'] and np.isclose(u.sum()/1024,t['pp'])
        change=x['items']['change_'+k]
        assert np.isclose(change['pp'],t['pp']-(x['raw'][a]-x['raw'][b])/1024)
        row([k.replace('_','−'),ci(t),ci(change),*[f'{i:+,}' for i in u],f'{u.sum():+,}'])
    print(f'\n按库、任务分层，37,530 个初态槽内保留全部试次、组和两档噪声。配对重抽 5,000 次，种子 {x["seed"]}，'
          f'{x["family"]} 项共同临界倍数 {x["critical"]:.5f}。'
          '这五个库此前也用于比较不同噪声倍率。区间仅量化评测抽样波动，未覆盖档位选择和不同训练种子的变化。'
          +('同一初态的原库结果沿用前表，本次扩大比较范围后重新计算区间。' if stage=='all' else ''))
    print(f'\n[配对统计]({f}) · [六成记录]({x["source"]}) · [原噪声记录]({x["native"]}) · '
          '[计算脚本](packet_scaled_stats.py)')


if __name__=='__main__':
    report(Path(sys.argv[1]),sys.argv[2])
