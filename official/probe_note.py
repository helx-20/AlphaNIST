"""Evidence checks and human-readable tables for the paired 0.6 diagnostic."""
import json,sys
from pathlib import Path
import numpy as np
from fixed_five import verify,TASKS,SEEDS
from state_risk import digest
from sprint_tasks import check as check_tasks
from probe_panel import FILES,KEY,KEYS,extra,check,native,end,dose
from probe_stats import (PRIMARY,ORDER,PAIRS,AGES,GROUPS,LEVELS,METRICS,METHODS,RESULTS,contrast)

TEXT={'sprint':'新版分裂','plain':'不分裂','price':'旧版分裂','overall':'五项等权','rj45':'RJ45',
      'scaled':'六成','native':'原噪声','interaction':'六成减原噪声','mean':'八点平均',
      'first7':'前七点平均','shift':'后四点减前四点','slope':'斜率差'}
HEADS=('大齿轮','16 毫米销','12 毫米销','8 毫米杆','RJ45')
COLS=('by_task','safety','timeout')


def verify_stats(a):
    assert tuple(map(tuple,a['order']))==ORDER and tuple(a['outcomes'])==RESULTS
    assert a['seed']==7341 and a['draws']==5000
    counts=np.asarray(a['counts'])
    assert counts.shape==(3,5,48) and counts.dtype.kind in 'iu'
    assert (counts>=0).all() and (counts<=20480).all() and (counts.sum(0)==20480).all()
    points=contrast(counts[0]*(100./20480))
    for name,keys in [('supplement',points),('primary',PRIMARY)]:
        v=a[name]
        assert len(keys)==v['family']==len(v['items']) and set(keys)==set(v['items'])
        q=v['critical']
        assert (q is not None)==any(row['se']>1.e-11 for row in v['items'].values())
        assert q is None or (np.isfinite(q) and q>0)
        for key in keys:
            row=v['items'][key]
            se=row['se']
            x=row['pp']
            assert np.isfinite(se) and se>=0 and np.isfinite(x)
            np.testing.assert_allclose(x,points[key],atol=1e-11,rtol=0)
            assert se==a['supplement']['items'][key]['se'] or abs(se-a['supplement']['items'][key]['se'])<1e-11
            if se<=1.e-11:
                assert row['joint'] is None and row['direction']=='undefined'
            else:
                lo,hi=x-se*q,x+se*q
                np.testing.assert_allclose(row['joint'],[lo,hi],atol=1e-11,rtol=0)
                assert row['direction']==('positive' if lo>0 else 'negative' if hi<0 else 'unresolved')
    return counts


def load(root):
    path=root/'probeScale76.json'
    d=json.loads(path.read_bytes())
    assert d['files']==FILES and d['order']==[KEY[m,a] for m in METHODS for a in AGES]
    assert d['multiplier']==.6 and d['devices']==dose.CARDS and d['machine']=='original'
    assert all(digest(root/f)==h for f,h in FILES.items())
    read=lambda f:json.loads((root/f).read_bytes())
    main=read(extra.FULL)
    tasks=read('sprintTasks80.json')
    last=read('sprintNoise80.json')
    prior=read('doseResult76.json')
    assert verify(main)==verify(last)==verify(prior)==verify(d)
    assert d['gate']==main['gate'] and tasks['source']==FILES[extra.FULL.name]
    check_tasks(tasks,main)
    a=d['stats']
    counts=verify_stats(a)
    check(a,main,tasks,last)
    jobs={}
    for f in FILES:
        if f.startswith(('probe76','dose76')):
            doc=read(f)
            assert not set(doc['models']).intersection(jobs)
            jobs.update(doc['models'])
    jobs[end.ID]=read(end.FILE)
    assert set(jobs)==set(KEYS)
    for i,(mode,m,t) in enumerate(ORDER):
        n=native.label(m,t)
        if mode=='native':
            row=main['totals'][n]
        else:
            k=KEY[m,t]
            f=jobs[k]
            row=d['totals'][k]
            assert (f['key'],f['multiplier'],f['name'],f['gpu'])==(k,.6,n,dose.CARDS)
            assert f['source']==main['totals'][n]['sha'] and f['sha']==row['sha']
            for j,b in enumerate(d['records']):
                log=b['logs'][k]
                assert b['seed']==SEEDS[j] and log['gpu']==dose.CARDS[j]
                assert all(len(log[key])==64 for key in ('log','summary'))
                if k in extra.KNOWN:
                    ref=last if k==end.ID else prior
                    assert ref['totals'][k]==row
                    assert all(ref['records'][j][c][k]==b[c][k] for c in ('models','logs'))
        for j,c in enumerate(COLS):
            np.testing.assert_array_equal(counts[j,:,i],row[c])
    return a,counts.reshape(3,5,2,3,8)


def cell(row):
    ci=row['joint']
    label=f"{row['pp']:+.4f}"
    return label+('（退化）' if ci is None else f" [{ci[0]:+.4f}, {ci[1]:+.4f}]")


def verdict(key,row):
    if key.endswith('_scaled_first7'):
        return dict(positive='平均领先',negative='平均落后',undefined='退化',unresolved='未分出')[row['direction']]
    return dict(positive='相对表现改善',negative='相对表现变差',undefined='退化',unresolved='未分出')[row['direction']]


def main_table(a):
    out=['| 比较范围 | 衡量内容 | 差值及同时 95% 区间（百分点） | 判断 |','|---|---|---:|---|']
    for key in PRIMARY:
        task=TEXT[key.split('_')[0]]
        name='六成下新版减不分裂' if key.endswith('_scaled_first7') else '减噪后上述差值的变化'
        row=a['primary']['items'][key]
        out.append(f'| {task} | {name} | {cell(row)} | {verdict(key,row)} |')
    return out


def table(c,i):
    assert i in (0,1)
    out=['| 千轮 | 不分裂 | 旧版分裂 | 新版分裂 | 新版减不分裂（局） | 其中 RJ45（局） |',
         '|---:|---:|---:|---:|---:|---:|']
    y=c[0,:,i]
    for j,t in enumerate(AGES):
        rates=' | '.join(f'{k/1024:.3f}%' for k in y[:,:,j].sum(0))
        diff=y[:,2,j]-y[:,0,j]
        out.append(f'| {t} | {rates} | {diff.sum():+} | {diff[-1]:+} |')
    return out


def by_task(c):
    out=['下表每格为净成功、安全失败、纯超时的局数变化，按这个顺序列出。三项相加为零。累计只用于分解差值，同一测试槽会在多个轮次重复。','']
    for i,l in enumerate(LEVELS[:2]):
        out+=['<details>',f'<summary>{TEXT[l]}逐任务计数</summary>','']
        for u,v in PAIRS:
            gap=c[:,:,i,METHODS.index(u)]-c[:,:,i,METHODS.index(v)]
            assert gap.shape==(3,5,8) and not gap.sum(0).any()
            out+=[f'**{TEXT[u]}减{TEXT[v]}**','','| 千轮 | '+' | '.join(HEADS)+' |','|---:|'+'---:|'*5]
            for j,t in [*enumerate(AGES),(8,'前七点合计'),(9,'八点合计')]:
                z=gap[:,:,j] if j<8 else gap[:,:,:j-1].sum(-1)
                out.append(f'| {t} | '+' | '.join(' / '.join(f'{k:+}' for k in col) for col in z.T)+' |')
            out.append('')
        out+=['</details>','']
    return out


def supplemental(a):
    out=[]
    for g in GROUPS:
        for left,right in PAIRS:
            title=f'{TEXT[g]}，{TEXT[left]}减{TEXT[right]}'
            out+=['<details>',f'<summary>{title}</summary>','',
                  '| 千轮或统计量 | 原噪声 | 六成 | 六成减原噪声 |','|---|---:|---:|---:|']
            for t in METRICS:
                cells=[cell(a['supplement']['items'][f'{g}_{left}_{right}_{l}_{t}']) for l in LEVELS]
                out.append('| '+TEXT.get(t,t)+' | '+' | '.join(cells)+' |')
            out+=['','</details>','']
    return out


def render(a,c):
    out=['# 降低推理噪声后，分裂与不分裂的差距','',
         '三条开熵训练曲线各取第 73 至 80 千轮，每个检查点只把自身八维动作标准差乘 0.6。各组绝对标准差可不同。每个点均在同一批 102,400 局上比较，所有成绩按五任务等权。','',
         '第 80 千轮的结果促成了这次补测。按[补测前的约定](SPRINT_PROBE_CN.md)，主表只用 73 至 79 千轮。第一项看新版在六成噪声下是否领先，第二项看降低噪声后新版相对不分裂的差值是否增大。','',
         '## 前七点平均','',*main_table(a),'',
         '同一批初态槽配对计算以上四项的同时区间。减噪后差值改善仍可能伴随平均落后。这里检验的是执行方式对已有检查点的影响。[原噪声的训练加速判据](SPRINT_RESULT_CN.md)维持原判。','',
         '![原噪声和六成噪声下逐千轮的差值及前七点比较](probeScale76.png)','',
         '## 逐千轮测试成功率','','### 六成噪声','',*table(c,1),'','### 原噪声','',*table(c,0),'',
         '## 失败类型','',*by_task(c),
         '## 补充比较','',
         '下列 216 项另成一组，单位为百分点，斜率为百分点每千轮。八点平均只作描述。斜率拟合含截距，排除共同起点。表中各差值先在同轮相减，再计算汇总。','',
         *supplemental(a),
         '## 能说明什么','',
         '原噪声全程、六成下的第 80 千轮和两组在第 76 千轮的六成结果已知。补测其余 19 个检查点，每个检查点 5 张表。固定时限 15 秒、限幅 0.9、卡序 0、0、1、0、1。用 9,600 个存档输入核对动作均值和标准差替换。','',
         '37,530 个不同初态槽在库和任务内分别重抽 5,000 次，随机种子 7341。同槽所有模型、轮次和噪声倍率使用相同抽取次数，分母为当次抽到的局数。库和任务分别等权。以重抽标准误归一化的最大绝对偏差计算同时区间。测试库重复使用，训练每组一次，区间只覆盖测试槽抽样波动。','',
         '[汇总与区间](probeScale76.json) · [逐局核验](probe_panel.py) · [配对计算](probe_stats.py) · [原噪声分任务结果](SPRINT_TASKS_CN.md)']
    return '\n'.join(out)


if __name__=='__main__':
    print(render(*load(Path(sys.argv[1]))))
