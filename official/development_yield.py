"""Compare sampling yield with final successes, retaining the development boundary."""
import json
import math
from pathlib import Path
import sys

from development_table import checked,REFS
from five_banks import BASE
from five_development import ARCHIVE,plan
from fixed_five import verify
from search_training import pair
from seed_selection import WAVES,signature,read_model,BASELINE
from state_risk import digest
from trials_index import LABEL


ROOT=Path(__file__).parent


def metrics(d):
    total=d['total']
    n=total['steps']
    assert n==262144000 and n==sum(t['actions'] for t in d['trace'])
    assert total['failed']==total['safety']+total['timeout']<total['done']
    assert math.isclose(total['failed_per_10k'],10000.*total['failed']/n)
    assert d['solver_faults']==d['entropy']==0 and d['start']==BASE
    assert d['updates']==1000 and [x['seed'] for x in d['ranks']]==[66,67]
    q=d['coefficients']['any']
    assert q['events']==total['failed']>=q['roots']>=q['slots']>0
    for k,size in [('leaf','events'),('root','roots'),('slot','slots')]:
        a=q[k+'_ess']
        assert math.isclose(a,q['mass']**2/q[k+'_sq'],rel_tol=1.e-10)
        assert 0<a<=q[size]+1.e-7
    assert q['leaf_ess']+1.e-7>=q['root_ess']>=q['slot_ess']-1.e-7
    if d['arm']=='control':
        assert q['roots']==total['failed']
    return dict(total=total,coefficients=q,arm=d['arm'],log=d['log'],model=d['model']['sha'])


def read(root,z,m):
    folder=root/'transport50'/'review' if z['machine']=='eight' else Path('.')
    stem=f'Search{m.capitalize()}S66U1000'
    path=folder/(stem+'.json')
    rec=json.loads(path.read_bytes())
    ref=z['training'][m]
    assert rec['log']==digest(folder/(stem+'.log'))==ref['log']
    assert rec['model']['sha']==z['totals'][m]['sha']==ref['sha']
    assert rec['name']==m and rec['stem']==stem
    if m!='ordinary':
        assert digest(path)==ref['training']
    return rec


def build(root):
    controls={}
    rows=[]
    for w in (*WAVES,*ARCHIVE):
        archive=w in ARCHIVE
        p=ROOT/(f'retrospective{w}.json' if archive else f'develop{w}.json')
        if not p.exists():
            continue
        z=json.loads(p.read_bytes())
        verify(z) if archive else checked(z,w)
        host=z['machine']
        assert (host,z['order'])==plan(w) and z['wave']==w
        assert signature(read_model(z,'ordinary'))==BASELINE[host]
        ref=read(root,z,'ordinary')
        base=metrics(ref)
        assert controls.setdefault(host,base)==base
        for m in z['order'][1:]:
            r=read(root,z,m)
            pair(ref,r)
            v=metrics(r)
            q=z['contrasts'][m]
            net=z['totals'][m]['success']-z['totals']['ordinary']['success']
            assert q['net']==net==q['wins']-q['losses']==sum(q['by_bank'])==sum(q['by_task'])
            assert math.isclose(net/1024,q['macro']['pp'],abs_tol=1.e-10)
            rows.append(dict(wave=w,name=m,machine=host,archive=archive,report=digest(p),
                             file=p.name,**v,net=net,macro=q['macro'],success=z['totals'][m]['success'],
                             relative_failures=v['total']['failed']/base['total']['failed']))
    assert len({r['name'] for r in rows})==len(rows)>0
    return dict(controls=controls,rows=rows)


def render(d):
    out=['# 同样训练步数内的失败样本和最终成功率','',
         '每个模型从第 53,000 次更新开始，训练 262,144,000 个环境步。原始失败包括安全失败和纯超时。'
         '同一次开局可能分裂出多条失败路径，所以还列出至少失败一次的开局数。'
         '每个模型使用同一套五库评测，净增局数相对同机普通 PPO。训练轨迹和终点评测分开计数。','',
         '有效样本量先把每条失败路径终止步的 PPO 归一化权重按同一开局相加，得到 $w_i$，'
         '再算 $(\\sum_i w_i)^2/\\sum_i w_i^2$。它描述权重集中度，不衡量梯度质量或独立训练次数。'
         '不同开局可来自同一个初态槽。最后的槽数只统计至少有一条失败路径的槽。','']
    def line(name,r,extra):
        t,q=r['total'],r['coefficients']
        return (f"| {name} | {t['failed']:,} | {t['safety']:,} | {t['timeout']:,} | {t['failed_per_10k']:.3f} | "
                f"{q['roots']:,} | {q['root_ess']:,.0f} | {q['slots']:,} | {extra} |")
    out+=['![候选方法的失败样本数量及其评测成功率](yield53.png)','']
    for host in ('eight','original'):
        if host not in d['controls']:
            continue
        out+=[f"## {REFS[host][2]}的候选配置",'',
              '| 方法 | 原始失败 | 安全失败 | 纯超时 | 每万步失败 | 失败开局 | 有效样本量 | 失败槽数 | 评测净增局数 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
              line('普通 PPO',d['controls'][host],'基准')]
        for r in d['rows']:
            if r['machine']==host and not r['archive']:
                out.append(line(f"[{r['wave']} · {r['name']}]({r['file']})",r,f"{r['net']:+d}"))
        out.append('')
    earlier=[r for r in d['rows'] if r['archive']]
    if earlier:
        out+=['## 历史策略补测','',
              '这些策略在本轮筛选前已经训练。保留原来的 8741 结果，补齐另外四张表。'
              '它们与八卡机普通 PPO 采用同一组训练种子 66、67，不参加本轮 48 种配置的排名。'
              '每个区间只反映固定策略在同一测试库上按初态槽配对重抽的波动。','',
              '| 方法 | 每万步失败 | 失败开局 | 五库成功局数 | 净增局数 | 增益及 95% 区间（百分点） |',
              '|---|---:|---:|---:|---:|---:|']
        for r in earlier:
            a,b=r['macro']['interval']
            out.append(f"| [{LABEL[r['name']]}]({r['file']}) | {r['total']['failed_per_10k']:.3f} | "
                       f"{r['coefficients']['roots']:,} | {r['success']:,} | {r['net']:+d} | "
                       f"{r['macro']['pp']:+.3f} [{a:+.3f}, {b:+.3f}] |")
    out+=['','[最终成功率排名](DEVELOPMENT_CN.md) · [数字和摘要](yield53.json) · [复算](development_yield.py)','']
    return '\n'.join(out)


if __name__=='__main__':
    if len(sys.argv)==2:
        print(json.dumps(build(Path(sys.argv[1])),indent=2,allow_nan=False))
    else:
        assert len(sys.argv)==1
        print(render(json.loads((ROOT/'yield53.json').read_bytes())),end='')
