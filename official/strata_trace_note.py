"""Compare orderings after fixing the remainder membership of each quota class."""
from pathlib import Path
import sys,json
import numpy as np
from strata_read import validate,POINT,METRICS,METHODS

root=Path(sys.argv[1])
def get(n):return json.loads((root/(n+'.json')).read_bytes())
def row(*args):print('| '+' | '.join(map(str,args))+' |')
def head(*args):
    print()
    row(*args)
    row(*['---']*len(args))
d=get('strataExact97')
r=get('strataRun97')
assert d['methods']==METHODS and d['metrics']==METRICS and d['checks']==list(POINT)
assert r['parent']=='f8e2dbdf717b83c3d914daa2a2b1cc534670df9e1776dd260d346f1140b97fd5' and r['screen']=='8a39d2abd3999ab73c34db2476849cddf303ce389b35826850f9a700589b4a90'
assert r['run']==d['name']=='CleanRowsgsjGrowplainS96U40' and d['updates']==r['updates']==40
assert r['sha_launch']=='0e45d4d2c3e501616c33d63eb7e5f986bbfb109d0bbcb2f812fe05c850fc6be1' and r['code']=='7de7f9f7fa2cf5d6a168305fc653b639d860803b8c3830f443397b49f3dd15b7'
assert r['steps']==10485760 and r['checkpoint']['iteration']==113040 and r['checkpoint']['adam']==2260820
assert r['conditional']['error_max']<=2.e-7 and set(r['streams'])==set(('96','97'))
assert len(d['cards'])==2
allrows=[]
for j,card in enumerate(d['cards']):
    assert card['ledger']==r['files'][f'global-{j+96}.pt']
    assert [z['update'] for z in card['rows']]==list(POINT)
    for z in card['rows']:
        assert z['seed']==910096+j and z['fields']==METRICS and z['methods']==METHODS
        for h in (4,8,16):validate(z['values'][str(h)],h)
        allrows.append(z)
assert len(allrows)==10
X=np.asarray([[a['values'][str(h)]['variance'] for a in allrows] for h in (4,8,16)])
L=np.asarray([[a['values'][str(h)]['border'] for a in allrows] for h in (4,8,16)])
assert X.shape==(3,10,4,5,6) and L.shape==(3,10,5,6)
assert X[:,:,:,3,:].max()<1.e-17
A=X.sum(1)
B=L.sum(1)
den=A[:,0]
def pct(v):return '无波动' if not np.isfinite(v) else f'{v:.2%}'
def text(r):
    if not np.isfinite(r):return '基准为零，比例不适用'
    return f"下降 {1-r:.2%}" if r<1 else f"增加 {r-1:.2%}"
ratio=np.divide(A,den[:,None],out=np.full_like(A,np.nan),where=den[:,None]>1.e-24)
names=['同次数内随机','只排标准差','先排标准差再排均值','只排均值']
size=(4,8,16)
terms=['首批','前 4 批均值','前 10 批均值','整轮平均','一阶矩新梯度项']
print('# 同样的数据和次数，按第四维梯度分块后能少多少波动')
print()
print(f"在实际每批抽四分之一的比例下，先排第四维标准差梯度、再排第四维均值梯度，首批第四维标准差梯度方差{text(ratio[0,2,0,2])}，均值梯度方差{text(ratio[0,2,0,3])}，完整策略梯度方差{text(ratio[0,2,0,0])}。")
print()
print('首次 40 轮任务在第一次更新前被熵系数的轮数检查拦住。将 40 加入允许的总轮数，逐轮熵系数仍为 0.006，重做短测和正式采集。下列数据从原版 113,000 轮模型开始，短测 8 轮后独立跑了 40 轮，共 10,485,760 行。实际使用两级排序，测量第 1、10、20、30、40 轮，两张卡共 10 份池。每卡保留相同数据、梯度和使用次数，比较四种排列。')
print()
print('## 每种排法还剩原排列多少方差')
print()
print('下表只看首批。同次数内随机排列为 100%。各列先跨卡、跨时点加总方差再除以同一列的基准。第四维均值是对该维高斯均值的导数，标准差是对可学习的标准差参数的导数。完整策略统计全网络参数。')
head('每批取数','排法','完整策略','八维标准差','第四维标准差','第四维均值','失败占比','平均优势')
for i,h in enumerate(size):
    for j in range(1,4):row('1/'+str(h),names[j],*map(pct,ratio[i,j,0]))
print()
print('1/8 和 1/16 都用同一张卡采到的这份数据，只改变假设的每批行数和由此分配的重复次数。它们无法代表真实四卡或八卡训练的最终效果。')
print()
print('## 前几批平均后还剩多少')
head('每批取数','聚合范围','标准差排序的完整策略','两级排序的完整策略','两级排序的第四维标准差','两级排序的第四维均值','均值排序的完整策略')
for i,h in enumerate(size):
    for p in (0,1,2,4):
        row('1/'+str(h),terms[p],*(pct(ratio[i,j,p,k]) for j,k in [(1,0),(2,0),(2,2),(2,3),(3,0)]))
print()
print('一阶矩一行按更新时序使用权重 0.1 × 0.9^(19−j)，j 从 0 开始。固定参数时 20 批平均对每行精确还原，四种排法方差均为零。参数更新后及梯度裁剪、Adam 分母变化后的效果仍需实训验证。')
print()
print('## 哪部分没有被分块改变')
head('每批取数','首批原完整方差','首批两级排序完整方差','余数占原完整方差','余数占原第四维标准差方差','完整方差下降的池数')
for i,h in enumerate(size):
    row('1/'+str(h),f'{den[i,0,0]:.6g}',f'{A[i,2,0,0]:.6g}',pct(B[i,0,0]/den[i,0,0]),pct(B[i,0,2]/den[i,0,2]),f"{int((X[i,:,2,0,0]<X[i,:,0,0,0]).sum())}/10")
print()
print('每种次数内先随机留下不足 20 行的余数，表中固定的是哪些行被留作余数。每种方法都对余数的内部顺序和 20 种循环起点做平均。余数贡献包括共同起点带来的各类间协方差。其余行按每 20 行一块重新排列，控制每批含有同一块中的行数。')
print()
print('完整方差以每张卡的小批均值为单位，按 10 份池加总，用于同池配对比较。选余数名单和换一批轨迹带来的变化未纳入。全程保留原环境、任务均匀的完整初态库、固定的整池标准化和每次入选的反向补权。没有用本段挑选评测模型。')
print()
print('逐层梯度内积按同一批原始观测和动作重算。完整块按组内离差计算，余数按所有余数类向量和的内积矩阵计算。复核脚本为 strata_actor.py、strata_dispersion.py、strata_read.py 和 strata_trace_note.py。')
