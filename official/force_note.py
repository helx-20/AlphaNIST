"""Describe paired terminal causes and report only the registered family of 18 intervals."""
import json,sys
from pathlib import Path
from hashlib import sha256
import numpy as np

ARMS=('P','M','MR','C','CR')
AGES=tuple(range(85,93))
TASKS=('大齿轮','16 毫米销','12 毫米销','8 毫米圆杆','RJ45')
PAIRS={'C_M':'从头走，C − M','CR_MR':'允许重开，CR − MR','CR_C':'超力表加重开，CR − C',
       'interaction':'重开增益之差 (CR − C) − (MR − M)','C_P':'C − 原库','CR_P':'CR − 原库'}
ENDS=('success','first','two_five','later','other_safety','timeout')
LINKS=(('M','C'),('MR','CR'))


def read(p,h):
    body=p.read_bytes()
    assert sha256(body).hexdigest()==h
    return json.loads(body)


def verify(root):
    d=json.loads((root/'forceFull105.json').read_bytes())
    assert (d['seed'],d['draws'],d['slots'],d['trials'],d['family'])==(105092,5000,37530,102400,18)
    assert d['groups']==[['start',84]]+[[m,a] for a in AGES for m in ARMS]
    assert set(d['items'])=={k+'_'+w for w in ('first','second','change') for k in PAIRS}
    assert set(d['inputs'])=={f'forcePoint{a}.json' for a in AGES}
    p={}
    for a in AGES:
        f=f'forcePoint{a}.json'
        p[a]=q=read(root/f,d['inputs'][f])
        assert q['at']==1000*a
        assert tuple(q['reasons']['order'])==ENDS
        for m,n in zip(('start',*ARMS),q['order'],strict=True):
            j=d['groups'].index([m,84 if m=='start' else a])
            c=np.array(q['reasons']['counts'][m])
            assert c.shape==(6,5) and np.all(c>=0) and np.all(c.sum(0)==20480)
            ref=q['totals'][n]
            for i,(key,v) in enumerate(zip(('by_task','safety','timeout'),[c[0],c[1:5].sum(0),c[5]],strict=True)):
                assert ref[key]==v.tolist()==[t[j] for t in d['counts'][i]]
            assert ref['success']==c[0].sum()
            flags=q['flags'][m]
            np.testing.assert_array_equal(flags['force'],c[1:4].sum(0))
            np.testing.assert_array_equal(np.add(flags['outside_no_force'],flags['abnormal_only']),c[4])
        for m,n in LINKS:
            x=np.array(q['reasons']['transfers'][m+'_to_'+n])
            assert x.shape==(5,6,6) and (x>=0).all()
            np.testing.assert_array_equal(x.sum(1).T,q['reasons']['counts'][n])
            np.testing.assert_array_equal(x.sum(2).T,q['reasons']['counts'][m])
    for a in (88,92):
        stream=json.loads((root/f'forceStream{a}.json').read_bytes())
        assert len(stream['inputs'])==11 and stream['at']==a*1000
        assert set(stream['rows'])==set(ARMS)
        for f,h in stream['inputs'].items():
            read(root/f,h)
    return d,p


def cell(x):
    ci=x['joint']
    return f"{x['pp']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci else f"{x['pp']:+.4f}（区间不可估）"


def row(*x):
    print('| '+' | '.join(map(str,x))+' |')


def head(*x):
    print()
    row(*x)
    row('---',*['---:' for _ in x[1:]])


def shifts(matrix):
    x=np.asarray(matrix)
    d=x.sum(0)-x.sum(1)
    changed=d[1:4].sum()
    solved=x[1:4,0].sum()
    lost=x[0,1:4].sum()
    to=x[1:4,4:].sum()
    fro=x[4:,1:4].sum()
    assert changed==lost-solved+fro-to
    assert d.sum()==0
    return [int(a) for a in (*d,changed,solved,lost,to,fro)]


def render(d,p):
    def cnt(m,a):
        return np.asarray(p[a]['reasons']['counts'][m])
    def cross(m,n,ages):
        z=np.sum([p[a]['reasons']['transfers'][m+'_to_'+n] for a in ages],0)
        assert z.sum()==102400*len(ages)
        return z
    print('# 超力记录在分配额外练习机会时占更大比重，能让更多试次装好吗？')
    print()
    items=d['items']
    for m,n in LINKS:
        key=n+'_'+m
        top=items[key+'_second']
        x=shifts(cross(m,n,AGES[4:]).sum(0))
        y=shifts(cross(m,n,AGES[:4]).sum(0))
        assert np.isclose(top['pp'],x[0]/4096)
        assert np.isclose(items[key+'_change']['pp'],(x[0]-y[0])/4096)
        outcome={'positive':'成功率提高','negative':'成功率下降'}.get(top['direction'],'成功率差异未确定')
        label='始终从头走' if m=='M' else '允许失败前八步重开'
        print(f"**{label}（{n} 相对 {m}）**。后四点共 409,600 局，成功 {x[0]:+d} 局，超力 {x[6]:+d} 局，其他安全失败 {x[4]:+d} 局，纯超时 {x[5]:+d} 局。按同时区间判断，{outcome}。")
        print()
    print('五组均从同一份 84 千轮模型继续训练，每组共 8 千轮。P 用原库，M 和 MR 将一倍额外初态份数分配给过去成败都有的起点，C 和 CR 将其中超力项的分数乘三。MR 和 CR 均允许从安全失败前八步重开。总份数与任务占比不变，改动的是训练数据。所有评测都从原始初态开始，使用模型自身的原推理噪声。')
    print()
    print('## 成功率变化')
    print()
    print('单位为百分点。中括号为 18 项同时 95% 区间。最后一列为后四点均差减前四点均差。')
    head('比较','85–88 千轮','89–92 千轮','两段之差')
    for k,v in PAIRS.items():
        row(v,*[cell(items[k+'_'+w]) for w in ('first','second','change')])
    head('千轮数',*ARMS)
    for a in AGES:
        row(a,*[f"{cnt(m,a)[0].sum()/1024:.4f}%" for m in ARMS])
    print()
    print('## 分开看五种失败')
    print()
    print('以下为同轮四点评测合计的局数差。正数表示换表后该列的局数增加。前五步按动作次数计算，超力优先于其他安全失败，所有安全失败优先于成功。最后一步安全终止不计作纯超时。')
    head('千轮数','比较','成功','首步超力','第 2–5 步超力','第 6 步起超力','其他安全','纯超时','超力合计')
    for w,ages in [('85–88',AGES[:4]),('89–92',AGES[4:])]:
        for m,n in LINKS:
            x=shifts(cross(m,n,ages).sum(0))
            row(w,n+' − '+m,*[f'{v:+d}' for v in x[:7]])
    print()
    print('## 原来超力的试次后来怎样了？')
    print()
    print('按同一轮、库、初态和道号配对。其他失败包括没有超力的其他安全终止和纯超时。超力净增等于转入减去转出。')
    head('千轮数','比较','超力转成功','成功转超力','超力转其他失败','其他失败转超力','超力净增')
    for w,ages in [('85–88',AGES[:4]),('89–92',AGES[4:])]:
        for m,n in LINKS:
            x=shifts(cross(m,n,ages).sum(0))
            row(w,n+' − '+m,*x[7:],f'{x[6]:+d}')
    head('千轮数','比较','任务','成功','首步超力','第 2–5 步超力','第 6 步起超力','其他安全','纯超时')
    for w,ages in [('85–88',AGES[:4]),('89–92',AGES[4:])]:
        for m,n in LINKS:
            for lab,z in zip(TASKS,cross(m,n,ages),strict=True):
                row(w,n+' − '+m,lab,*[f'{v:+d}' for v in shifts(z)[:6]])
    print()
    print('## 如何解释这些数')
    print()
    print('原始评测同时记录超力、越界、异常、装配和时间标志。下表给出其中带越界标志且未超力的次数，及只触发异常这一安全标志的次数。两列之和等于其他安全失败。最后两列可与其他列重叠。')
    head('85–92 千轮','越界未超力','仅异常','同时达成装配和安全终止','同时超力和越界')
    for m in ARMS:
        row(m,*[sum(sum(p[a]['flags'][m][k]) for a in AGES)
                for k in ('outside_no_force','abnormal_only','goal_safety','force_outside')])
    print()
    print('每点五个任务共 102,400 局。所有模型共享测试初态，四点合计不能当作 409,600 个独立样本。按库和任务分 25 层，将同初态所有试次、组和轮次一起重抽 5,000 次，每层按抽到的试次数归一。区间只反映固定模型的评测初态抽样，未覆盖独立训练波动。五库此前用于发现问题，这轮比较具有探索性。分项、任务和单点作描述。')
    print()
    print('[分配方案](FORCE_DATA_CN.md) · [汇总](forceFull105.json) · [前段核对](forceStream88.json) · [后段核对](forceStream92.json)')
    print()
    print('逐轮分项和转移表见 '+'、'.join(f'[{a} 千轮](forcePoint{a}.json)' for a in AGES)+'。')


if __name__=='__main__':
    render(*verify(Path(sys.argv[1])))
