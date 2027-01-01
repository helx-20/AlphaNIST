"""Describe the crossover of two post-rollout sampling methods. All inputs are case-matched."""
import sys
from pathlib import Path
import numpy as np
from dense_stage_note import TASKS,read,N
from phase_compare import contrast,ORDER,PATHS,METRICS,TRIALS,EFFECTS,SEED

LABEL={'N87':'原噪声 87','N88':'原噪声 88','N':'原噪声两点平均','S88':'六成噪声 88'}
REASONS=['成功','超力','其他安全失败','纯超时']
TERMS={'positive':'提高','negative':'降低','unresolved':'未分清','undefined':'未估计'}


def row(*xs):
    print('| '+' | '.join(map(str,xs))+' |')


def header(*xs):
    row(*xs)
    row(*(['---']*len(xs)))


def ci(v):
    if v['joint'] is None:return '恒定'
    x,y=v['joint']
    return f'[{x:+.4f}, {y:+.4f}]'


def checked(root):
    q=read(root/'phaseResults118.json')
    for f,h in q['files'].items():read(root/f,h)
    assert (q['slots'],q['trials'],q['draws'],q['seed'],q['family'])==(37530,N,5000,SEED,20)
    assert q['order']==list(map(list,ORDER))
    for m,n in PATHS.items():
        f=n.capitalize()+'GrowplainS82U2000.json'
        r=read(root/f,q['files'][f])
        assert q['motion'][m]==dict(initial=r['initial_lr'],final=r['lr'],std4=r['model']['std'][3])
        assert r['updates']==r['entropy_on']==2000 and not r['solver_faults'] and not r['entropy_off']
        assert r['model']['optimizer_steps']==1760020 and r['model']['observations']==17563779072
    return q


def render(q):
    counts=np.array(q['counts'])
    assert (counts.sum(0)==N//5).all() and counts.shape==(4,5,12)
    scores=contrast(counts[0].sum(0)*(100./N))
    for n,v in scores.items():
        r=q['items'][n]
        assert abs(r['pp']-v)<1e-10
        if r['joint'] is not None:
            np.testing.assert_allclose(r['joint'],v+r['se']*q['critical']*np.array([-1,1]),atol=1.e-11)
    print('# 到 86 千轮后，继续按优势挑数据还是切换？')
    print()
    print('前两千轮按优势挑选的模型，后两千轮改回随机抽取，和继续按优势挑选相比，'
          f'原噪声两点平均相差 {scores["WR_WW_N"]:+.4f} 个百分点（{TERMS[q["switch_back"]]}）。'
          '反过来，先随机抽取再按优势挑选，相对一直随机，'
          f'相差 {scores["RW_RR_N"]:+.4f} 个百分点（{TERMS[q["switch_to_priority"]]}）。')
    print()
    print('W 表示按优势抽片段，R 表示等概率抽片段。两个字母分别对应 84 至 86、86 至 88 千轮。'
          '每轮采 1,048,576 步，选 262,144 行更新，校正入选概率。每个后段从同一前段的策略和优化器存档开始。'
          '四条曲线的奖励、学习率调节规则和训练设置相同。')
    print()
    print('## 五库结果')
    print()
    print('每点每组各 102,400 次。安全失败与成功同帧出现时按安全失败计。超力独列，其余安全失败不重复计算。')
    print()
    header('千轮','顺序','成功','成功率',*REASONS[1:])
    for j,(t,m) in enumerate(ORDER):
        s,*bad=counts[:,:,j].sum(1)
        row(LABEL[t],m,f'{s:,}',f'{s/1024:.4f}%',*bad)
    print()
    print('## 只换其中一段')
    print()
    print('正值表示前者多成功。交互项为（WW 减 WR）减（RW 减 RR）。'
          '若交互为正，表示从先前按优势选片的模型出发，后段按优势相对随机的收益更大。')
    print()
    header('时点','比较','差值（百分点）','95% 同时区间')
    for t in ('N',*TRIALS):
        for metric in METRICS:
            r=q['items'][metric+'_'+t]
            row(LABEL[t],'交互' if metric=='interaction' else metric.replace('_',' 减 '),f'{r["pp"]:+.4f}',ci(r))
    print()
    print('按两点平均判断，'+('无论后段用哪种方法，都能看到前段按优势挑数据的收益。' if q['retained'] else '尚不能确认前段按优势挑数据的收益在两种后续方法下都保留。')+
          '六成噪声只改评测时的动作标准差。')
    print()
    print('## 各任务和失败转移')
    print()
    print('表内为原噪声两次评测加总的净成功局数。挽回指原来失败现在成功，丢失指相反变化。')
    print()
    header('比较',*TASKS,'挽回','丢失')
    for a,b in EFFECTS:
        x=sum(np.array(q['transitions'][f'{a}_{b}_{t}']) for t in TRIALS[:2])
        up=x[:,1:,0].sum(1)
        down=x[:,0,1:].sum(1)
        np.testing.assert_allclose((up-down).sum()/2048,scores[f'{a}_{b}_N'],atol=1.e-11)
        row(a+' 减 '+b,*[f'{z:+d}' for z in up-down],up.sum(),down.sum())
    print()
    print('## 训练轨迹')
    print()
    header('顺序','86 千轮学习率','88 千轮学习率','88 千轮第四关节标准差')
    for m in PATHS:
        v=q['motion'][m]
        row(m,f'{v["initial"]:.7f}',f'{v["final"]:.7f}',f'{v["std4"]:.5f}')
    print()
    print('学习率和标准差随训练变化。这个实验只交换取样方法，不能单独归因给这两个量。'
          '按库、任务分层，在层内配对重抽 37,530 个初态槽 5,000 次，保留各槽全部重复。'
          '20 项共用同时区间。区间反映所测初态的波动，未覆盖重新训练的种子差异。')
    print()
    print('[预先登记](PICK_PHASE_CN.md) · [配对复算](phase_compare.py) · [统计记录](phaseResults118.json)')


if __name__=='__main__':
    render(checked(Path(sys.argv[1])))
