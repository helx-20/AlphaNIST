"""Post hoc timing breakdown. Do not equate time of failure with time of control."""
from pathlib import Path
import sys
import numpy as np
from dense_stage_note import read,N,TASKS,heading,row

def report(root):
    r=read(root/'returnTimes88.json')
    f=read(root/'returnFull88.json',r['source'])
    assert r['inputs']==f['inputs']
    assert r['trials']==f['trials']==N and r['slots']==37530 and r['seed']==97848
    assert r['reps']==5000 and r['family']==len(r['items'])==18
    codes=r['codes']
    assert codes==['P','M','D','PR','MR','DR'] and r['ages']==[85,86,87,88]
    base=np.array(r['start'])
    by=np.array(r['by_task']).mean(1)
    counts=np.array(r['counts']).mean(2)
    assert counts.shape==(5,5,6) and by.shape==(5,3,6) and base.shape==(5,5)
    assert (counts.sum(0)==20480).all() and (base.sum(0)==20480).all()
    assert np.array_equal((counts[1:,:,:3]-counts[1:,:,3:]).transpose(1,2,0),by[:,:,:4])
    assert np.array_equal(by[:,:,:4].sum(-1),by[:,:,4:].sum(-1))
    def show(tag):
        u=r['items'][tag]
        e=u['pp']*N/100.
        lo,hi=np.array(u['joint'])*N/100
        return f'{e:+.2f} [{lo:+.2f}, {hi:+.2f}]'
    for j,p in enumerate(r['pairs']):
        for k,n in enumerate(r['fields']):
            assert abs(r['items'][p+'_'+n]['pp']*N/100-by[:,j,k].sum())<1e-9
        assert abs(f['items'][p+'_mean']['pp']*N/100-by[:,j,:4].sum())<1e-9
    assert by[:,1,:].sum(0).tolist()==[16.25,13.75,80.25,-7.5,-6.25,109]
    assert (counts[1,:,4].sum(),counts[1,0,4])==(165.75,100.25)
    assert counts[3,4,[0,1,4]].tolist()==[286.25,356.25,296.5]
    print('# 从安全失败前重开后，少掉的是哪些失败？')
    print('\n**加一倍初态并重开（MR），比同一张表从头走（M）每点平均多成功 102.75 局。** 其中，安全失败在前八步少 16.25 局，第 9–32 步少 13.75 局，第 33 步及以后少 80.25 局，纯超时多 7.50 局。四项中，只有第 33 步及以后的安全失败减少具有明确证据。')
    print('\n换一个角度看，MR 在 84 千轮成功过的试次中，少新增 109 局失败。在 84 千轮失败的试次中，反而少救回 6.25 局，后者区间跨零。这两种拆法各自合计 102.75，不能相加。84 千轮的成败仅用于事后解释，评测槽和结果均未用来生成训练数据。')
    print('\n## 各组还剩多少失败\n')
    print('沿用[原噪声的五库对照](RETURN_RESULT_CN.md)。起点列实际局数，其余每行是第 85–88 千轮四个点的平均，每点 102,400 局。按实际发生安全失败的动作编号分段，纯超时单列。\n')
    heading(['组别','第 1–8 步','第 9–32 步','第 33–375 步','纯超时','失败合计'])
    for k,v in zip(['84 千轮',*codes],[base,*(counts[:,:,j] for j in range(6))],strict=True):
        t=v[1:].sum(1)
        row([k,*[f'{x:.2f}' for x in t],f'{t.sum():.2f}'])
    print('\nMR 每点仍有 165.75 次前八步安全失败，其中大齿轮 100.25 次。只消掉第 9 步起的失败，其他试次结局不变，平均也达不到每点最多 102 次失败的目标。这是对现有结果的算术分解。训练可能改变更早的动作，不能据此判定早期失败不可避免。')
    print('\n## 同一开局表下，重开与从头走的差异\n')
    print('正数均表示重开组成功更多。每列给每点平均净增局数，方括号为事后 18 项同时 95% 区间。在 25 个库和任务组合内，按同一个初态槽配对重抽 5,000 次，同槽各轮、各组和所有试次一起移动。仅反映评测误差。[启动检查](RESTART_INITIAL_CN.md)中 D、DR 有一卡的训练首抽不一致。\n')
    heading(['计入的成功差',*[p.replace('_','−') for p in r['pairs']]])
    for n,k in zip(('少发生第 1–8 步安全失败','少发生第 9–32 步安全失败','少发生之后的安全失败','少发生纯超时','多救回起点失败','少新增失败'),r['fields'],strict=True):
        row([n,*(show(p+'_'+k) for p in r['pairs'])])
    print('\n## 为什么需要同时看原库对照\n')
    print('同一组结果换参照，改善集中在不同阶段。下表按原噪声每点平均局数列两种差，正数表示少失败，前 32 步中的大齿轮已经计入前 32 步。这里只描述分布，不对跨表分项另作显著性检验。\n')
    heading(['参照','安全失败减少，前 32 步','其中大齿轮','安全失败减少，第 33 步起','超时减少','总计'])
    for k,ref in enumerate(['原库续训 P','加一倍从头走 M']):
        gap=counts[1:,:,k]-counts[1:,:,4]
        assert gap.sum()==counts[0,:,4].sum()-counts[0,:,k].sum()
        parts=[gap[:2].sum(),gap[:2,0].sum(),gap[2].sum(),gap[3].sum(),gap.sum()]
        row([ref,*[f'{v:+.2f}' for v in parts]])
    print()
    print('MR 相对 M 在 RJ45 的第 33 步及以后每点少失败 59.75 局。这部分失败数从原库 P 的 286.25 升到 M 的 356.25，再回到 MR 的 296.50。以原库为参照，重开主要抵消了加份后这一项的退步。下表按任务拆开 MR 减 M，未逐任务检验。\n')
    heading(['任务','前八步','9–32 步','之后','纯超时','合计','救回起点失败','避免新增失败'])
    for name,x in zip(TASKS,by[:,1],strict=True):
        row([name,*[f'{v:+.2f}' for v in [*x[:4],sum(x[:4]),*x[4:]]]])
    print('\n[分项结果](returnTimes88.json) · [统计程序](return_times.py) · [原始配对](returnFull88.json)')


if __name__=='__main__':
    report(Path(sys.argv[1]))
