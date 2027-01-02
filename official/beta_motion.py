"""Link the interval-by-interval effective Gaussian scales to the issued training files."""
from pathlib import Path
import json,sys,math
import numpy as np
from beta_note import LABEL,BETA,OPEN,LOW,ZERO
from bridge_note import row,table

BASE='f8e2dbdf717b83c3d914daa2a2b1cc534670df9e1776dd260d346f1140b97fd5'
U={v:(1000 if v in ZERO else 7000) for v in LABEL}
BUILD={"fnhb":"547e43b9a03264786cd420ca2fe7dd2391e6862cae484c978ff7082aa0a1aca8","fcha":"23a2871ed05aaaceaa741092c6a22771339421c611c09ee372361cd165bed3b6","ffhb":"a85061a3ace8a89487a23768954d9732a5f46bfbe499e7075339510cc213526a","ffjz":"6b0ce8b0a29b432618a2acefc0e6b1bb59f93ccae45b9ffb1b80be26d86403df","fcjz":"4ccbd09c318fc06f7accbbe737010673476699a4b8610b6a01c0891f86c9cae5","fnhz":"9a1e463dce80f95683927ccc1121b6d233409c74bc7ae9aa7aa6955062fd4dd1","ffjd":"411fa31cccc487551542e37ebedd6191af9d4193919190d2576efbac8537b267","fcjd":"1558b415772e4de9cd10c8a98b8fd47c53189af58064821c2b3dc95b3b4e8150","fnhd":"f4885cee36e32308fb4511f6defd288ce829f004b9a8e20f0afa55eede95eb5e"}


def effective(sd):
    x=np.asarray(sd,dtype='f')
    assert x.shape==(8,) and np.all(np.isfinite(x))
    return (np.clip(x,1.e-6,1.e6)*np.float32(.4)).astype('d')


def timeline(v,run,t):
    u=U[v]
    assert run['parent']==BASE and run['age']==113000 and run['version']==BUILD[v]
    assert run['run']==f'CleanRows{v}GrowplainS96U{u}' and t==run['updates'] and t in (1000,u)
    assert run.get('entropy',.006)==float(BETA[v]) and (v in OPEN or 'entropy' in run)
    path=[effective(run['start'])]
    assert len(run['series'])==t//200 and len({r['sha'] for r in run['series']})==t//200
    for j,s in enumerate(run['series'],1):
        assert s['iteration']==113000+200*j and s['adam']==20*(s['iteration']+1)
        assert len(s['sha'])==64 and s['lr']>0
        path.append(effective(s['sd']))
    return np.stack(path)


def evidence(folder,tag):
    all_runs=json.loads((folder/f'betaPath144_{tag}.json').read_bytes())
    assert len(all_runs)==9 and set(all_runs)==set(LABEL)
    paths={}
    for v,trace in all_runs.items():
        t=U[v] if tag=='all' else 1000
        path=timeline(v,trace,t)
        if paths:assert np.array_equal(path[0],next(iter(paths.values()))[0])
        paths[v]=path
        for a in (114,115,117,119,120):
            i=(a-113)*5
            if i>=len(path):continue
            f=folder/f'bridge{v}{a}.json'
            if not f.exists():continue
            r=json.loads(f.read_bytes())
            assert r['name']==v+str(a) and r['model']==trace['series'][i-1]['sha'] and r['old']==BASE
            for rec in r['records']['test']['high']:
                assert np.array_equal(rec['scales'],np.stack([path[0],path[i]]))
    return paths,all_runs


def show(paths,tag):
    early=tag=='114'
    print('# 把熵系数调到 0.0024，哪些动作维度还在回升？\n')
    initial=paths[OPEN[0]][0,3]
    print(f'以此前观察到回升的第四维为例，113,000 轮的实际标准差为 **{initial:.5f}**。下表为各组从同一模型起步后的读数。\n')
    table('训练方法','关熵 1,000 轮','0.0024 训 1,000 轮','0.006 训 1,000 轮',*(() if early else ('0.0024 训 7,000 轮','0.006 训 7,000 轮')))
    for z,d,b in zip(ZERO,LOW,OPEN,strict=True):
        vals=[paths[v][5,3] for v in (z,d,b)]
        if not early:vals+=[paths[v][-1,3] for v in (d,b)]
        row(LABEL[z],*(f'{k:.5f}' for k in vals))
    print('\n动作来自八维独立高斯分布。读出每个模型中的可学习标准差，先按配置限制到 [0.000001, 1000000]，再乘相同的 0.4。下表均在动作限幅前。两卡使用相同的种子编号，但部分对照在第一次采动作前的 GPU 随机状态已不同。结果比较各自实际训练路径，不能将差额全部归因于熵系数。所有设置每 200 轮保存，逐点原数见配套汇总。标准差是否趋稳与成功率是否提高要分开看。')
    print('\n## 第四维在前 1,000 轮如何变化？\n')
    table('训练方法','熵系数','200 轮','400 轮','600 轮','800 轮','1,000 轮')
    for group in zip(ZERO,LOW,OPEN,strict=True):
        for v in group:row(LABEL[v],BETA[v],*(f'{x:.5f}' for x in paths[v][1:6,3]))
    if not early:
        print('\n## 继续训练后，第四维是否还在变化？\n')
        table('训练方法','熵系数',*(f'{k},000 轮' for k in range(1,8)))
        for group in zip(LOW,OPEN,strict=True):
            for v in group:row(LABEL[v],BETA[v],*(f'{x:.5f}' for x in paths[v][5::5,3]))
    for j in ([5] if early else [5,35]):
        print(f'\n## {113000+200*j:,} 轮的八维实际标准差\n')
        table('训练方法','熵系数',*(f'第{i+1}维' for i in range(8)))
        row('起点','—',*(f'{x:.5f}' for x in paths[OPEN[0]][0]))
        for group in zip(ZERO,LOW,OPEN,strict=True):
            for v in group:
                if j<len(paths[v]):row(LABEL[v],BETA[v],*(f'{x:.5f}' for x in paths[v][j]))


if __name__=='__main__':
    assert sys.argv[2] in ('all','114')
    p,q=evidence(Path(sys.argv[1]),sys.argv[2])
    show(p,sys.argv[2])
