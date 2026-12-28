"""Generate a secondary endpoint report independently of full-scale results."""
from pathlib import Path
import sys
import numpy as np
from dense_stage_note import read,N,ci,heading,row,TASKS


def report(root,stage):
    assert stage in ('base','all')
    f='denseScaled97'+stage+'.json'
    x=read(root/f)
    d=read(root/x['source'],x['sha'])
    assert x['family']==len(x['items'])==(6 if stage=='base' else 14)
    assert x['tests']==d['trials']==N and d['slots']==x['slots']==37530
    assert x['draws']==5000 and d['scale']==.6 and x['successes']['S']==101793
    assert list(x['keys'].values())==d['order']
    desc={'S':'84 千轮起点','P':'原库','M':'加一倍','D':'加七倍','PR':'原库重开','MR':'加一倍重开','DR':'加七倍重开'}
    print('# 88 千轮，推理动作噪声统一乘 0.6\n')
    print('只改变测试时的八维动作标准差，使用各组自己学到的数值乘同一比例。'
          '各组的绝对噪声仍可能不同。七关节限幅保持 0.9 倍。'
          '各组仍从五库的原始初态测试。与原噪声主结果分开解释。')
    print('\nP、M、D 分别用原库、按历史成败混合程度增加一倍和七倍的训练初态。'
          +('带 R 的各组在相应训练库上允许从安全失败前八步的存档重开。' if stage=='all' else '')
          +'基准 S 是同倍率的 84 千轮模型。\n')
    heading(['组','训练数据','成功率','失败数','安全失败','纯超时','比起点多成功（局）'])
    for k,label in x['keys'].items():
        v=d['totals'][label]
        s=v['success']
        assert s==x['successes'][k] and s+sum(v['safety'])+sum(v['timeout'])==N
        row([k,desc[k],f'{s/N:.4%}',N-s,sum(v['safety']),sum(v['timeout']),f'{s-101793:+,}'])
    print('\n## 同倍率下的配对比较\n')
    print('先列各组相对 84 千轮起点的变化，再列同轮组间差。'
          '成功率差按左组减右组，单位为百分点。五个任务列分别为多成功的局数。\n')
    heading(['比较','成功率差及 95% 同时区间',*TASKS,'合计'])
    for k,t in x['items'].items():
        l,r=[d['totals'][x['keys'][key]] for key in k.split('_')]
        v=np.subtract(l['by_task'],r['by_task'])
        assert v.sum()==l['success']-r['success'] and np.isclose(v.sum()/1024,t['pp'])
        row([k.replace('_','−'),ci(t),*[f'{u:+,}' for u in v],f'{v.sum():+,}'])
    print(f'\n按库、任务分层，37,530 个初态槽内保留全部试次。配对重抽 5,000 次，种子 {x["seed"]}，'
          f'本表 {x["family"]} 项共同临界倍数 {x["critical"]:.5f}。'
          '该倍率下的区间为补充分析，未纳入原噪声主检验。'
          '同一批五库曾用于比较噪声档位。区间仅量化评测抽样波动，不能覆盖选择档位和训练种子的变化。'
          +('前面三组与起点的测量沿用第一张表，合并后重新计算 14 项区间。' if stage=='all' else ''))
    print(f'\n[统计]({f}) · [五库原件核验]({x["source"]}) · [配对脚本](dense_scaled_stats.py)')


if __name__=='__main__':
    report(Path(sys.argv[1]),sys.argv[2])
