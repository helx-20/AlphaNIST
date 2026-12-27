"""Summarize audited windows immediately before and after each mid-stage risk refit."""
import json
from pathlib import Path
import sys
import numpy as np
from fork_mix import job_stem,ARMS,COUNT,W,TASKS,validate,decompose,digest

NAMES=('大齿轮','16 毫米方销','12 毫米方销','8 毫米圆杆','RJ45')
IDS={89:'EFGH',93:'IJKL'}
PREFIX={89:'redo',93:'aim'}


def read(p):
    return json.loads(p.read_bytes())


def load(root,group,seed):
    f=f'{PREFIX[group]}MixS{seed}U4000.json'
    data=read(root/f)
    code='3240a29204ef2f1fa3ec4702c2bac1a7f474b4ffca39ba19e77be3f7c5d5bfa0' if (group,seed)==(89,74) else digest(root/'fork_mix.py')
    assert data['code']==code
    assert tuple(data['tasks'])==TASKS and tuple(data['fields'])==COUNT
    assert (data['group'],data['seed'],data['updates'],data['cut'],data['span'])==(group,seed,4000,64000,3200)
    assert tuple(data['runs'])==ARMS[group]
    out={}
    for t,i in zip(ARMS[group],IDS[group],strict=True):
        r=data['runs'][t]
        assert r['file']==job_stem(group,t,seed,4000)+'.json'
        path=root/r['file']
        assert digest(path)==r['source']
        receipt=read(path)
        assert receipt['stem']==path.stem and receipt['ticks']==128000 and receipt['solver_faults']==0
        q=np.asarray(r['mass'])
        assert q.shape==(2,5) and (q>0).all()
        np.testing.assert_allclose(q.sum(1),1.,rtol=0.,atol=1e-10)
        np.testing.assert_allclose(q[1],receipt['refresh'][0]['q'],rtol=0.,atol=1e-10)
        if seed==74 and out:
            np.testing.assert_allclose(q[0],next(iter(out.values()))[0][0],rtol=0.,atol=1e-13)
        x=np.asarray(r['ranks'])
        assert x.shape==(2,2,len(COUNT),5)
        for v in x:
            for b in v:
                validate(b,W*3200)
            np.testing.assert_array_equal(v[0,6],v[1,5])
        count=x.sum(0)
        assert not count[0,3].any()
        e=decompose(count)
        assert e==r['effects']
        out[i]=(q,count,e)
    return f,out


def line(*items):
    print('| '+' | '.join(map(str,items))+' |')


def header(*items):
    print()
    line(*items)
    line('---',*['---:']*(len(items)-1))


def render(root,group,end):
    assert group in ARMS and end in (76,80)
    p=print
    p('# 更新开局抽样表前后，训练成功率为什么会变？')
    p()
    if group==89:
        if end==80:
            p('H 的第二段取[完整复跑](FOCUS_RETRY_CN.md)记录。')
            p()
        p('E 只按动作敏感度选源，F 在 E 上增加两路成败差。G 和 H 都在每步加入线性动作项，G 按动作敏感度选源，H 按风险选源。')
    else:
        p('I、J 使用全维反馈，K、L 使用方向反馈。I、K 的目标是起点均值，J、L 的目标是沿起点建议移动一步。')
    p()
    p('以下只统计训练时实际完成的路径，包含分裂副本，不乘权重。五库测试独立计算。每个分界前后各取 100 轮，同样多的仿真步。将五个任务各自的完成占比记作 q，安全成功率记作 r。总变化可精确拆成两部分。占比项为各任务占比之差乘两窗平均成功率再求和，任务内项为各任务成功率之差乘两窗平均占比再求和。五项等权则直接对五个任务的成功率变化取平均。')
    p()
    p('任务内项同时受策略、任务内初态构成、分裂和跨窗路径影响。由于做的是相邻窗口比较，不能从它推断抽样表对策略的因果效应。')
    for s in (74,76)[:1 if end==76 else 2]:
        f,out=load(root,group,s)
        t=74000 if s==74 else 78000
        p(f'\n## 第 {t:,} 轮更新')
        p(f'\n前窗为 {t-99:,}–{t:,} 轮，后窗为 {t+1:,}–{t+100:,} 轮。变化列单位为百分点。[分卡记录]({f})')
        header('组别','前窗成功率','后窗成功率','总变化','占比项','任务内项','五项等权变化')
        for i,(q,x,e) in out.items():
            a,b=np.asarray(e['raw'])[:,0]
            line(i,f'{a:.3f}%',f'{b:.3f}%',f'{b-a:+.3f}',*(f"{sum(e[k][0]):+.3f}" for k in ('mix','within')),
                 f"{e['fixed'][1][0]-e['fixed'][0][0]:+.3f}")
        p('\n### RJ45 在各阶段的占比')
        p('\n表概率按该任务所有槽的开局抽样概率求和。新开局只计至少执行了一步的原始开局。完成统计包含副本。最后两列单独给出 RJ45 的成功率和安全失败率。')
        header('组别','窗口','表概率','实际新开局占比','完成占比','仿真步占比','成功率','安全失败率')
        for i,(q,x,e) in out.items():
            for label,y,a in zip(('前','后'),x,q,strict=True):
                line(i,label,f'{a[-1]:.3%}',*(f'{y[k,-1]/y[k].sum():.3%}' for k in (2,7,12)),
                     *(f'{y[k,-1]/y[7,-1]:.3%}' for k in (9,10)))
        p('\n### 逐任务还原完成数')
        p('\n重置后立即让位的道没有执行过原开局的动作。实际新开局等于抽到的开局减去未用的开局。后窗的第一步仍可能使用刷新前已抽好的开局，列在“边界旧表”内，已包含在新开局中。在跑数按陆续跨入、跨出窗口的路径计。完成数等于实际新开局加副本出生、加跨入、减跨出。副本完成已包含在完成数内。')
        header('组别','窗口','任务','抽到','未用','实际新开局','边界旧表','副本出生','跨入','跨出','完成','副本完成','成功','安全失败','纯超时')
        for i,(q,x,e) in out.items():
            for label,y in zip(('前','后'),x,strict=True):
                for name,row in zip(NAMES,y.T,strict=True):
                    line(i,label,name,*(f'{v:,}' for v in row[:12]))
    p('\n[按道还原](fork_mix.py) · [独立逐步枚举](test_fork_mix.py) · [汇总](fork_mix_note.py)')


if __name__=='__main__':
    assert len(sys.argv)==4
    render(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
