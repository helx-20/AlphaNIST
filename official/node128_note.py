"""Regenerate the matched continuation comparison from public point summaries and training receipts."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np
from node128_stats import ARMS,AGES,SEED,PAIRS,effects
from node128_panel import METHOD
from reason_manifest import verify_reasons

N=102400
SIM='2b21af59b17d7dd645db68b61eb457d396cfbf9f'
LABEL={'DR':'提前八步，等权','A':'动态重开，等权','XR':'提前八步，超力计三次','XA':'动态重开，超力计三次'}


def read(path,h=None):
    raw=path.read_bytes()
    if h is not None:
        assert sha256(raw).hexdigest()==h
    return json.loads(raw)


def inputs(folder):
    q=read(folder/'nodeResults128.json')
    assert q['draws']==5000 and q['seed']==SEED and q['family']==len(q['items'])==10
    assert len(q['files'])==len(AGES) and q['trials']==N
    rows=[]
    train=[]
    for a in AGES:
        name=f'nodePoint{a}.json'
        d=verify_reasons(read(folder/name,q['files'][name]))
        assert d['trials']==N and d['slots']==37530 and d['at']==a*1000
        assert d['scale']==1 and d['runtime']=='cu126-warp12' and tuple(d['codes'])==ARMS
        x=np.asarray([d['counts'][k] for k in ARMS])
        assert x.shape==(4,6,5) and x.min()>=0 and np.all(x.sum(1)==N//5)
        rows.append(x)
        train.append(d['training'])
    starts=read(folder/'nodeStarts128.json')['runs']
    assert len({s['tag'] for s in starts})==len(starts)==8
    links={}
    for m in ARMS:
        grp=METHOD[m].capitalize()+'GrowplainS82U'
        records=[]
        for n in (36,4000):
            stem=grp+str(n)
            s,=[v for v in starts if v['tag']==stem]
            filename='node128'+stem+'.json'
            u=read(folder/filename,s['receipt'])
            assert u['sim']==SIM and u['stem']==stem and s['log']==u['log']
            assert s['failed']==len(s['history']) and u['solver_faults']==0
            assert u['age']==88000+n and u['entropy_on']==n and u['entropy_off']==0
            assert u['total']['steps']==262144*n and [i['seed'] for i in u['actions']]==[82,83]
            assert all(len(v['before'])==len(v['after'])==len(v['actions'])==32 for v in u['actions'])
            records.append((s,u,filename))
        (sp,p,fp),(sr,r,fr)=records
        assert all(t[m]['pilot']==sp['receipt'] and t[m]['parent']==p['parent'] for t in train)
        assert all(t[m]['age']==a*1000 for t,a in zip(train,AGES,strict=True))
        assert r['model']['sha']==train[-1][m]['sha']
        assert p['parent']==r['parent']==d['training'][m]['parent'] and p['bank']==r['bank']
        for i,j in zip(p['actions'],r['actions'],strict=True):
            assert all(i[key][0]==j[key][0] for key in ('before','after','actions'))
        links[m]=(sp['failed'],sr['failed'],fp,fr)
    return q,np.stack(rows),links


def value(it):
    lohi=it['joint']
    mid=f"{it['pp']:+.4f}"
    return mid+'（无法估计区间）' if lohi is None else mid+f" [{lohi[0]:+.4f}, {lohi[1]:+.4f}]"


def report(q,rows,links):
    s=rows.sum(-1)
    vals=effects(np.stack([s[:,:,0],N-s[:,:,1:4].sum(2)],axis=-1)*100/N)
    assert vals.keys()==q['items'].keys()
    for k,x in vals.items():
        assert abs(x-q['items'][k]['pp'])<1e-9
    avg=s.mean(0)
    extra=avg[3]-avg[1]
    assert np.isclose(extra.sum(),0)
    print('# 超力加权在另一台训练机上表现如何')
    print()
    print(f'动态重开时，超力计三次相对等权，每 102,400 次评测平均成功次数变化 {extra[0]:+.2f} 次。'
          f'超力次数变化 {sum(extra[1:4]):+.2f}，其他安全失败 {extra[4]:+.2f}，纯超时 {extra[5]:+.2f}。')
    print()
    print('**'+('两项同时改善。' if q['both'] else '成功率提高，未能确认超力也减少。' if q['sustained'] else '这组对照尚未证明加权提高成功率。')+'**')
    print()
    print('新增训练机使用 PyTorch 2.11.0 的 CUDA 12.6 版本和 Warp 1.20.1 的 CUDA 12 版本，原训练机用 CUDA 13。'
          '两组加权和两组等权都在新机运行，四组各自从原来的 88 千轮模型续训 4,000 轮，每组 1,048,576,000 个仿真步。'
          '种子仍为 82 和 83，保留原策略、奖励、学习率规则、分布校正和评测判定。每次评测回原评测机，按各自原噪声从五库初态起步。')
    print()
    print('每个初态都保留一份，任务内再分配七倍份数。超力计三次只影响分配。动态重开从提前四步开始，读档成功就更靠近原失败时刻，读档失败就离远一档，可选提前二、四、八步。四组在 88 千轮都清空重开存档。')
    print()
    print('## 各组成功率')
    print()
    print('| 训练数据 | 89 千轮 | 90 千轮 | 91 千轮 | 92 千轮 | 四点平均 | 平均超力次数 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for i,m in enumerate(ARMS):
        line=' | '.join(f'{x/N:.4%}' for x in s[:,i,0])
        print(f'| {LABEL[m]} | {line} | {avg[i,0]/N:.4%} | {sum(avg[i,1:4]):.2f} |')
    print()
    print('## 四点平均差与同时区间')
    print()
    print('单位为百分点。正数表示成功更多或超力更少。最后一行用前两行的差衡量动态重开是否改变加权效果。')
    print()
    print('| 比较 | 成功率差 | 未超力率差 |')
    print('|---|---:|---:|')
    keys=[a+'_'+b for a,b in PAIRS]+['interaction']
    titles=['动态重开，加权减等权','提前八步，加权减等权','超力计三次，动态减固定','等权，动态减固定','两种重开方式的加权效果差']
    for label,k in zip(titles,keys,strict=True):
        a,b=[value(q['items']['late_'+term+'_'+k]) for term in ('success','fewer_force')]
        print(f'| {label} | {a} | {b} |')
    print()
    print('按测试库和任务分层，将同一个初态下的重复试次和四个轮次一起抽取。共有 37,530 个初态。重抽 5,000 次，十项共用 95% 同时区间。'
          '区间只反映测试初态的抽样波动。两台训练机用相同种子，不能当成两次独立种子验证，也不能从两台结果推断驱动对训练的独立影响。')
    print()
    print('## 开始更新前的随机流核对')
    print()
    print('先短测 36 轮，正式训练再从原父模型起步。下表记录首个动作的随机状态与基准不一致、在第一次参数更新前退出的次数。'
          '只有首个动作抽取前后的随机状态与登记值相符、正式首动作与短测也相符时才继续。')
    print()
    print('| 训练数据 | 短测退出次数 | 正式退出次数 |')
    print('|---|---:|---:|')
    for m in ARMS:
        a,b,p,r=links[m]
        print(f'| {LABEL[m]} | [{a}]({p}) | [{b}]({r}) |')
    print()
    print('[原试验设计](CONTACT_LATE_CN.md) · [起始记录](nodeStarts128.json) · [四点逐组数据](nodeResults128.json) · [统计程序](node128_stats.py)')


if __name__=='__main__':
    report(*inputs(Path(__file__).resolve().parent))
