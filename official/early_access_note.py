"""Describe timing, opportunity and displacement separately from learning outcomes."""
import json
from pathlib import Path
import sys
import numpy as np
from renew_traffic import digest


def fmt(n):
    return f'{n:,.0f}'


def pct(a,b):
    return '—' if not b else f'{100*a/b:.2f}%'


def lift(a,b):
    return '—' if not b else f'{a/b:.2f} 倍'


def render(folder):
    report=json.loads((folder/'earlyAccess4000.json').read_bytes())
    assert report['access']==digest(folder/'renewAccess4000.json')
    print('# 把第一次分裂检查提前，能碰到更多失败吗？\n')
    print('把起查年龄从 32 步降到 8 步，学习打分组原道安全失败中有机会被检查的比例从 36.85% 增到 63.04%。直接把早期状态放入原名单，按同一名额重排，学习打分覆盖的安全失败少了 375 局，时长校正多了 391 局。RJ45 的风险分数能区分最终失败，最高分大部分对应超时。\n')
    print('使用两组各 4,000 轮的原道记录，按原开局去重，末尾保留 350 步观察期。每 8 步检查一次。所有重排保留完整竞争池，新名次只用于计算覆盖，训练轨迹和后续候选集合不变。原分裂收益预测器用 32、64、96、128 步训练，早期年龄特征截在 32。时长校正组也只查第 32 步的表。早期分数是外推。\n')
    for method,name in [('head','学习打分'),('duration','时长校正')]:
        g=report['groups'][method]
        cover=np.array(g['cover'])
        print('## '+name+'\n')
        print('### 抢在原道安全失败前的检查机会\n')
        print('只算符合年龄并且仍有至少一步可走的机会，未扣除名次和可用重置道数。提前量按首次可查时离终止还剩的动作数计。\n')
        print('|对象|起查年龄|安全失败总数|有机会|占比|按出生权重|至少剩 6 步|至少剩 16 步|')
        print('|---|---:|---:|---:|---:|---:|---:|---:|')
        for title,part in [('五项',cover.sum(1)),('大齿轮',cover[:,0]),('RJ45',cover[:,4])]:
            for a,v in zip([8,16,24,32],part,strict=True):
                n,m,s,u=v[:,0]
                print('|'+ '|'.join([title,str(a),fmt(n),fmt(m),pct(m,n),pct(v[1,1],v[0,1]),pct(s,n),pct(u,n)])+'|')
        print('\n### 每个年龄段单独排名\n')
        print('每卡每次检查在该段单独取前 20，仍受重置数一半约束。每个开局在每个年龄段至多出现一次。目标事件为从出生到第 32 个动作结束时已安全失败。调整倍数用实测事件数除以参照预期事件数。参照按所选者的任务、精确年龄和开局风险档构成，给每人配上同层全体候选的事件率。72,000 轮的初态表概率随首帧风险线性递增，按全库槽数的 50%、90%、99% 分位分档，并列归高档。粗分档不能排除档内风险差异。\n')
        young=np.array(g['young'])
        print('|年龄段|排序|开局数|32 步内安全失败|比例|调整倍数|按出生权重的比例|按出生权重调整倍数|')
        print('|---|---|---:|---:|---:|---:|---:|---:|')
        for t,table in zip((8,16,24),young.sum((3,4)),strict=True):
            for tag,((n,h,e),(nw,hw,ew)) in zip(('全部','实际分数','移除权重平方','初态概率'),table,strict=True):
                print('|'+ '|'.join([f'{t}–{t+7}',tag,fmt(n),fmt(h),pct(h,n),lift(h,e),pct(hw,nw),lift(hw,ew)])+'|')
        print('\n|年龄段|开局风险档|全体事件率|实际分数前列事件率|入选数|移除权重平方后事件率|初态概率前列事件率|')
        print('|---|---|---:|---:|---:|---:|---:|')
        for t,table in zip((8,16,24),young[:,:,0].sum(2),strict=True):
            for i,group in enumerate(('0–50%','50–90%','90–99%','99–100%')):
                allrates=[pct(h,n) for n,h,e in table[:,i]]
                print('|'+ '|'.join([f'{t}–{t+7}',group,*allrates[:2],fmt(table[1,i,0]),*allrates[2:]])+'|')
        print('\n### 让 8–31 步和 32–128 步竞争同一批位置\n')
        print('沿用真实排序分和原来的每卡上限 20。有些检查早先候选不足，加入早期状态可填原本空出的名额。实际入选只发生一次。重排可能反复选到同一来源，重复占位单列，绝不算成新覆盖。\n')
        print('|原道结果|原入选|重排名单|新增|失去|净变化|按出生权重的净变化|重复占位|')
        print('|---|---:|---:|---:|---:|---:|---:|---:|')
        x=np.array(g['mixed']).sum(1)
        for i,tag in enumerate(['成功','32 步内安全失败','纯超时','之后安全失败','安全失败合计']):
            m=x[:,i] if i<4 else x[:,1]+x[:,3]
            _,lost,new,both=m[0]
            print(f'|{tag}|{fmt(lost+both)}|{fmt(new+both)}|{fmt(new)}|{fmt(lost)}|{new-lost:+,.0f}|{m[1,2]-m[1,1]:+,.1f}|{fmt(m[2].sum())}|')
        print('\n### RJ45 在检查时有资格被选中的原道\n')
        print('每卡 39 张快照，间隔 3,200 步。排除在此之前已分裂的原道与副本，保留本次即将分裂的来源。分档用快照里直接存下的安全失败加超时概率。长局进入快照的机会更大，同一开局不会重复出现。下列分档在看结果后用于描述，不是路由阈值。\n')
        u=np.array(g['risk'])[:,4,3:]
        assert all(r['panels']==39 for r in g['ranks'])
        print('|年龄|预测总风险|原道数|32 步内安全失败|到终止安全失败|纯超时|加权 32 步内安全失败|加权到终止安全失败|加权纯超时|')
        print('|---|---|---:|---:|---:|---:|---:|---:|---:|')
        def line(a,b,v):
            assert np.all(v[:,1]<=v[:,2]) and np.all(v[:,2]+v[:,3]<=v[:,0]+1.e-8)
            print('|'+ '|'.join([a,b,fmt(v[0,0])]+[pct(t,n) for n,h,s,f,*_ in v for t in (h,s,f)])+'|')
        bins=['<0.5%','0.5%–2%','2%–5%','5%–10%','10%–25%','25%–50%','≥50%']
        for b,v in zip(bins,u.sum(1).transpose(1,0,2),strict=True):
            line('32–128',b,v)
        for a,rows in zip(['32–128','32–63','64–95','96–128'],[u.sum(1),*u.transpose(1,0,2,3)],strict=True):
            line(a,'<5%',rows[:,:3].sum(1))
            line(a,'≥5%',rows[:,3:].sum(1))
        print()
    print('## 下一步\n')
    print('提前检查能增加机会，但共用同一批名额时早期和晚期会互相挤占，时长校正还会少覆盖 1,513 局纯超时。两组都需重新估算早期副本能节省的梯度方差和实际步数。仅凭失败覆盖无法判断是否值得分裂。RJ45 需要区分安全失败、纯超时和剩余时间，单看总风险会把方向不同的信号混在一起。\n')
    print('[漏选分解](RENEW_ACCESS4000_CN.md) · [复算程序](early_access.py) · [正式数据](earlyAccess4000.json) · [短测](earlyAccess36.json)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
