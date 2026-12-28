"""Report pre-specified success contrasts with scores kept on the common test distribution."""
import json,sys
from pathlib import Path
import hashlib
import numpy as np

N=102400
AGED=(85,86,87,88)
CODES=('P','M','D','PR','MR','DR')
COMPS=(('M','P'),('D','P'),('D','M'))
RECOVERY=(('PR','P'),('MR','M'),('DR','D'),('MR','P'),('DR','P'))
TASKS=['大齿轮','16 毫米销','12 毫米销','8 毫米杆','RJ45']


def read(path,sig=None):
    b=path.read_bytes()
    assert sig is None or hashlib.sha256(b).hexdigest()==sig
    return json.loads(b)


def load_panel(root,mode):
    assert mode in ('dense','return')
    back=mode=='return'
    names=CODES if back else CODES[:3]
    comp=RECOVERY if back else COMPS
    q=read(root/(mode+'Full88.json'))
    assert q['trials']==N and q['slots']==37530 and q['seed']==(97848 if back else 97084)
    assert q['family']==len(q['items'])==5*len(comp)
    assert q['groups']==[[n,a] for n in names for a in AGED]
    counts=np.asarray(q['counts'])
    assert counts.shape==(3,5,4*len(names))
    assert (counts>=0).all() and (counts.sum(0)==N//5).all()
    records={}
    for a in AGED:
        f=mode+'Point'+str(a)+'.json'
        p=read(root/f,q['inputs'][f])
        assert p['at']==1000*a and p['trials']==N and p['slots']==37530
        assert p['order'][0]=='s84plain84'
        if back:
            prior=read(root/f'densePoint{a}.json')
            assert p['order'][:4]==prior['order']
            assert all(p['totals'][k]==prior['totals'][k] for k in prior['order'])
        for i,(n,k) in enumerate(zip(('start',*names),p['order'],strict=True)):
            t=p['totals'][k]
            c=np.stack([t[j] for j in ('by_task','safety','timeout')])
            assert (c>=0).all() and (c.sum(0)==N//5).all() and c[0].sum()==t['success']
            if n=='start':
                assert t['success']==101378 and c[1].sum()==954 and c[2].sum()==68
                assert records.setdefault((n,84),t)==t
                continue
            assert p['target'][n]==(N-t['success']<=102)
            np.testing.assert_array_equal(c,counts[:,:,(i-1)*4+a-85])
            records[n,a]=t
    for l,r in comp:
        v=np.array([records[l,a]['success']-records[r,a]['success'] for a in AGED])*100/N
        for j,x in zip((*AGED,'mean'),[*v,v.mean()],strict=True):
            u=q['items'][f'{l}_{r}_{j}']
            np.testing.assert_allclose(u['pp'],x,atol=1e-10)
            if u['joint'] is not None:
                np.testing.assert_allclose(u['joint'],x+np.array([-1.,1.])*q['critical']*u['se'],atol=1e-10)
        f,g=[N-records[k,88]['success'] for k in (l,r)]
        ratio=q['end_failure_ratio'][l+'_'+r]
        if min(f,g)==0:
            assert ratio is None
        else:
            np.testing.assert_allclose(ratio,f/g,atol=1e-10)
    return q,names,comp,records


def heading(cols):
    print('| '+' | '.join(cols)+' |')
    print('|---|'+'---:|'*(len(cols)-1))


def row(cells):
    print('| '+' | '.join(str(x) for x in cells)+' |')


def ci(x):
    if x['joint'] is None:
        return f'{x["pp"]:+.3f}（无区间）'
    a,b=x['joint']
    return f'{x["pp"]:+.3f} [{a:+.3f}, {b:+.3f}]'


def task_rows(records,l,r):
    result=[]
    for a in AGED:
        left,right=records[l,a],records[r,a]
        v=np.subtract(left['by_task'],right['by_task'])
        assert v.shape==(5,) and v.dtype.kind=='i' and v.sum()==left['success']-right['success']
        assert np.array_equal(v,np.add(right['safety'],right['timeout'])-np.add(left['safety'],left['timeout']))
        result.append((a,v))
    return [*result,('合计',np.sum([v for a,v in result],axis=0))]


def summary(q,names,pairs,records,mode):
    back=mode=='return'
    cand=names[3:] if back else names
    def wins(n):
        return np.array([records[n,a]['success'] for a in AGED],dtype=int)
    best=max((int(h),n,a) for n in cand for a,h in zip(AGED,wins(n),strict=True))
    vals=[(n,N-int(wins(n)[-1])) for n in names]
    title='从失败前八步重开' if back else '提高成败混合初态的份额'
    print(f'# {title}，第 85,000–88,000 轮的五库结果\n')
    print(('**出现达到目标的检查点，需要独立确认。**' if N-best[0]<=102 else '**没有检查点达到 99.9%。**')+
          f' 本轮所测的{"三个存档组" if back else "三组"}中，单点最高为 {best[1]} 在第 {best[2]},000 轮的 '
          f'{best[0]/N:.3%}，失败 {N-best[0]:,} 局。共同起点为第 84,000 轮的 99.002%，失败 1,022 局。'
          '最高点只作描述。所有模型各保留自己的原始动作噪声。\n')
    print('P 沿用原训练库。M、D 分别按历史上有时成功、有时失败的程度加一倍、七倍初态。'
          '三组都保留全部原初态，采用相同的风险抽样规则。'
          +('PR、MR、DR 同时允许从此前安全失败前八步的存档开始，R 表示重开。' if back else '')+
          '各组从同一模型重开，未改变训练算法和超参数，全程开熵、关闭分裂。'
          '每组共 1,048,576,000 仿真步。测试在原初态分布上进行。')
    print('\n## 成功率\n')
    heading(['组',*[f'{a},000' for a in AGED],'四点均值','末点失败数'])
    for n,f in vals:
        v=wins(n)/N
        row([n,*(f'{x:.3%}' for x in v),f'{v.mean():.3%}',f'{f:,}'])
    print('\n## 同轮逐局比较\n')
    print(f'数值为左组减右组的成功率差，单位为百分点。括号内为 {q["family"]} 项共同校正的 95% 同时区间。'
          '四点均值给每个检查点相同权重。\n')
    heading(['比较','四点平均差','88,000 轮失败率之比'])
    for l,r in pairs:
        ratio=q['end_failure_ratio'][l+'_'+r]
        row([l+'−'+r,ci(q['items'][l+'_'+r+'_mean']),'—' if ratio is None else f'{ratio:.3f}'])
    print()
    heading(['比较',*(f'{a},000' for a in AGED)])
    for l,r in pairs:
        row([l+'−'+r,*(ci(q['items'][f'{l}_{r}_{a}']) for a in AGED)])
    print('\n每个模型测五库共 102,400 局。每个库内按五任务分层，对 37,530 个初态槽配对重抽 5,000 次，'
          '同一槽的所有测试道、组别和检查点同步保留。'
          f'临界倍数 {q["critical"]:.5f}。这些区间仅反映测试抽样误差，不含重新训练的变异。')
    print('\n## 五个任务各多成功多少局\n')
    print('同轮左组减右组。各任务每个点 20,480 局。末行是四点合计，重复初态未去重。任务拆分只描述差异来源，不另作显著性判定。\n')
    heading(['比较','千轮',*TASKS,'合计'])
    for l,r in pairs:
        for a,vec in task_rows(records,l,r):
            row([l+'−'+r,str(a),*(f'{x:+,}' for x in vec),f'{sum(vec):+,}'])
    print('\n## 末点失败分布\n')
    print('前五列为各任务内失败总数，每项各测 20,480 局。最后两列将全体失败按结局拆开。\n')
    heading(['组',*TASKS,'安全失败','纯超时'])
    for n in ['start',*names]:
        t=records[n,84 if n=='start' else 88]
        row(['84 千轮起点' if n=='start' else n,*[N//5-x for x in t['by_task']],sum(t['safety']),sum(t['timeout'])])
    print('\n## 核对资料\n')
    intro=('存档开局','RETURN_STATE_CN.md') if back else ('加密训练初态','DENSE_BANK_CN.md')
    print(' · '.join([f'[{intro[0]}方案]({intro[1]})',
           f'[配对结果]({mode}Full88.json)',*[f'[{a} 千轮]({mode}Point{a}.json)' for a in AGED]]))


if __name__=='__main__':
    root=Path(sys.argv[1])
    mode=sys.argv[2]
    summary(*load_panel(root,mode),mode)
