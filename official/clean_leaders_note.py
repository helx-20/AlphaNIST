"""Publish matched reevaluations, separable from from-scratch treatment comparisons."""
from pathlib import Path
import sys,json
import numpy as np
from clean_leaders import RUNS,CRITICAL,CERT
from clean_noise_note import TITLES


def delta(m):
    return m.sum(0)-m.sum(1)


def show(root):
    a=json.loads((root/'cleanLeaders133.json').read_bytes())
    assert a['critical']==CRITICAL and a['screen']==CERT
    cases=[]
    for j,(v,x) in enumerate(zip(RUNS,a['rows'],strict=True)):
        assert x['actor']==v['sha'] and x['key']==v['old'] and x['job']==v['key']
        assert x['relative_to_training']==(.5 if j==0 else 1.) and x['noise']==1.
        assert x['previous_summary']==v['signature']
        assert all(int(c['after'])==c['before'] and c['node']=='original' for c in x['records'])
        assert len(x['records'])==5 and len(set(r['current'] for r in x['records']))==5
        s,t,m,i,p=map(lambda h:np.array(x[h]),('total','by_task','replaced','identical','retained'))
        assert t.shape==m.shape==i.shape==(5,4,4) and (t>=m+i).all()
        assert np.array_equal(t.sum(0),s) and np.array_equal((t-m).sum(0),p)
        assert i.sum()==81920 and p.sum()==102391 and m.sum()==9
        assert s.sum()==102400 and s[0].sum()==v['n']
        assert (t.sum((1,2))==20480).all()
        assert x['slots']==37528 and x['change']==delta(p)[0]
        np.testing.assert_allclose(x['pp'],delta(p)[0]*100/p.sum())
        np.testing.assert_allclose(x['ci_pp'],x['pp']+x['se_pp']*np.array([-CRITICAL,CRITICAL]))
        cases.append((('9.2 万轮，五成噪声','11.3 万轮，原噪声')[j],x,s,t,m.sum(0),i.sum(0),p))

    print('# 旧高分模型不再训练，换到改进后的仿真器能拿多少分')
    print()
    print('逐个模型复用此前评测时的权重文件、动作噪声、库、随机种子和显卡编号。只改变仿真设置和已登记的初态筛查。每组每版测试 102,400 次，99.9% 最多允许 102 次失败。')
    print()
    print('|冻结的模型|旧成功率|新成功率|新失败数|挽回|丢失|净增成功|距目标还须少失败|')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for name,x,s,t,m,i,p in cases:
        old=s[0].sum()
        new=s[:,0].sum()
        print(f'|{name}|{old/s.sum():.4%}|{new/s.sum():.4%}|{s.sum()-new}|{new-s[0,0]}|{old-s[0,0]}|{new-old:+d}|{max(0,s.sum()-new-102)}|')
    print()
    print('9.2 万轮模型在训练中给成败混合的初态加份，失败后根据重试结果改变重开位置。旧测试权重文件已经将八维动作标准差减半，这次直接载入，没有再减一次。11.3 万轮模型在重开基础上按优势选择训练片段，使用训练学出的噪声。两组测试从头开局。')
    print()
    print('两个模型是为了复查此前的高分才选的。两者的训练都用过中途重开，其采样权重没有完整还原原始开局的梯度。因此这里只在每行内对比同一策略，不能用两行的差判断哪种训练方法更好。')
    print()
    print('## 剔除换初态的影响')
    print()
    print('每组有 9 次位置换成新的合格初态，和 102,391 次沿用初态。下面第 2 列与第 3 列之和等于上表净增。最后一列只算整批初始观测摘要完全一致的 32 批，属于沿用初态中的 81,920 局。')
    print()
    print('|模型|替换位置净增|沿用位置净增|沿用位置成功率差，百分点|两项同时 95% 区间，百分点|整批一致净增|')
    print('|---|---:|---:|---:|---:|---:|')
    for name,x,s,t,m,i,p in cases:
        lo,hi=x['ci_pp']
        print(f"|{name}|{delta(m)[0]:+d}|{delta(p)[0]:+d}|{x['pp']:+.4f}|[{lo:+.4f}, {hi:+.4f}]|{delta(i)[0]:+d}|")
    print()
    for name,x,s,t,m,i,p in cases:
        lo,hi=x['ci_pp']
        effect='升高' if lo>0 else '降低' if hi<0 else '暂时分不出稳定升降'
        print(f'{name}，在沿用初态的试次上，按区间判断为{effect}。')
        print()
    print('## 哪些失败在变化')
    print()
    print('|模型和测试版本|超力|其他安全失败|纯超时|合计|')
    print('|---|---:|---:|---:|---:|')
    for name,x,s,t,m,i,p in cases:
        for title,v in [('旧',s.sum(1)),('新',s.sum(0))]:
            print(f'|{name}，{title}|{v[1]}|{v[2]}|{v[3]}|{sum(v[1:])}|')
    print()
    print('|任务，每组 20,480 次|五成噪声新失败|净增成功|原噪声新失败|净增成功|')
    print('|---|---:|---:|---:|---:|')
    for k,title in enumerate(TITLES):
        print('|'+title+'|'+''.join(f'{q.sum()-q[:,0].sum()}|{delta(q)[0]:+d}|' for q in (z[3][k] for z in cases)))
    print()
    print('## 统计和复核范围')
    print()
    print('以库、任务、初态槽、道号和试次配对。在每库每任务内把重复抽到同一个初态的成功差一起计算，沿用试次共有 37,528 个不同初态槽。区间用按槽聚类的标准误并对两个模型作 Bonferroni 校正，不含训练种子变动和事后选中高分模型的影响。')
    print()
    print('求解器启用重复运行模式，关闭内部传感器，仍未对碰撞排序。两版都按原七关节限幅、每 40 毫秒末 50 牛判定和 375 步时限。安全失败优先，越界和超力同时出现只计超力。这次测量无法分离各个仿真选项的独立作用。')
    print()
    print('clean_leaders.py 读取 apexGridCheck97.json 和 bendPoint113.json，绑定原模型、原 10 份记录和新 10 份记录。clean_bridge.py 核对分槽和初态替换，cleanLeaders133.json 留存两批的逐任务成败转移表。')


if __name__=='__main__':
    show(Path(sys.argv[1]))
