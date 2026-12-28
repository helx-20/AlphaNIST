"""Describe same-input shifts without fitting an outcome model."""
from pathlib import Path
from hashlib import sha256
import json,sys
import math
import numpy as np

LABEL={'P':'原库','M':'加一倍','MR':'加一倍并重开'}
AGES=[88,92,96,100]


def read(root,end):
    assert end in AGES
    previous=None
    for a in AGES:
        d=json.loads((root/f'hundredMotion{a}.json').read_bytes())
        assert d['end']==a and d['groups']==dict(before_safety=901,uniform=9600)
        assert len(d['limits'])==7 and min(d['limits'])>0
        if previous is not None:
            for k in ('groups','inputs','limits'):
                assert d[k]==previous[k]
            for k in ('panels','models','distance'):
                assert all(d[k][t]==w for t,w in previous[k].items())
        previous=d
        p=root/f'hundredPoint{a}.json'
        assert sha256(p.read_bytes()).hexdigest()==d['panels'][p.name]
        panel=json.loads(p.read_bytes())
        assert panel['at']==a*1000
        for t,lab in zip(['S']+[m+str(a) for m in LABEL],panel['order'],strict=True):
            v=d['models'][t]
            assert v['label']==lab and v['checkpoint']==panel['training'][lab]['sha']
            assert v['age']==(84 if t=='S' else a)
            assert len(v['std'])==8 and min(v['std'])>0
            assert all(r['std']==v['std'] for r in v['probes'].values())
        block=d['distance'][str(a)]
        assert set(block)=={'MR_M','MR_P','M_P'}|{m+'_'+s for m in LABEL for s in ('S','previous')}
        for pair,bins in block.items():
            x,y=pair.split('_')
            j=x+str(a)
            k='S' if y=='S' or y=='previous' and a==88 else (x+str(a-4) if y=='previous' else y+str(a))
            assert set(bins)==set(d['groups'])
            std=lambda tag:np.asarray(d['models'][tag]['std'])
            noise=((std(j)-std(k))/std('S'))**2
            if a==88 and y=='previous':
                assert block[pair]==block[x+'_S']
            for v in bins.values():
                assert min(v['mean2']+v['noise2']+v['capped2'])>=0
                np.testing.assert_allclose(noise,v['noise2'],atol=1.e-14)
                total=np.array(v['mean2'])+noise
                assert (np.array(v['capped2'])<=total+1e-10).all() and total[7]==v['capped2'][7]
                for measure in ('mean','noise','capped'):
                    np.testing.assert_allclose(v[measure]**2,np.mean(v[measure+'2']))
                np.testing.assert_allclose(v['raw']**2,np.mean(total))
                np.testing.assert_allclose(v['arm']**2*7+v['grip']**2,8*v['capped']**2)
        if a==end:
            break
    return d


def share(v):
    n=sum(v['capped2'])
    return f"{100*v['capped2'][6]/n:.1f}%" if n else '—'


def brief(a):
    z={str(t):a['distance'][str(t)] for t in AGES if t<=a['end']}
    def values(x,m):
        return '、'.join(f"{v[m]['capped']:.3f}" for v in [z[k][x] for k in z])
    def table(cols):
        print('| '+' | '.join(cols)+' |')
        print('|---'+'|---:'*(len(cols)-1)+'|')
    print('# 长训后，同一输入上的动作还在变吗？\n')
    print('比较加一倍初态的两条线，一条允许从失败前八步重开，另一条每次从头走。'
          '在第 '+'、'.join(z)+' 千轮，普通输入上的限幅动作差依次为 '+values('MR_M','uniform')+
          '，原安全失败前的输入上依次为 '+values('MR_M','before_safety')+'。'
          '这些值是相对于起点各坐标动作标准差的均方根差。差值越大，说明相同输入下的动作相差越远。'
          '它不衡量哪条策略更好，不能用来分配成功率提升的来源。胜负仍按[五库长训方案](LONG_RUN_CN.md)判断。\n')
    print('## 三条线在同轮相差多远\n')
    print('原库记为 P，混合初态加一倍记为 M，相同加份表上允许重开记为 MR。两组输入分别为'
          '旧策略存档里的 9,600 个普通状态和 901 个距原安全失败五步的状态。'
          '后者按旧轨迹的结局选择，不代表新策略在同一处也会失败。两类输入的任务构成不保证相同。\n')
    for s,name in [('uniform','普通输入'),('before_safety','旧安全失败前')]:
        print(f'### {name}\n')
        table(['千轮','比较','均值项','噪声项','限幅前合计','限幅后合计','仅七关节','第七维占比'])
        for t,block in z.items():
            for key in ('MR_M','MR_P','M_P'):
                v=block[key][s]
                print('| '+t+' | '+key.replace('_',' 与 ')+' | '+' | '.join(f"{v[p]:.3f}" for p in
                      ('mean','noise','raw','capped','arm'))+' | '+share(v)+' |')
        print()
    print('## 各自训练四千轮后改变多少\n')
    table(['千轮','训练线','普通相对起点','普通相对上一点','失败前相对起点','失败前相对上一点'])
    for t,block in z.items():
        for m,label in LABEL.items():
            row=[block[m+'_'+other][s]['capped'] for s in ('uniform','before_safety') for other in ('S','previous')]
            print('| '+t+' | '+label+' | '+' | '.join(f'{q:.3f}' for q in row)+' |')
    print('\n## 模型原有的动作标准差\n')
    table(['千轮','训练线',*[str(i) for i in range(1,8)],'夹爪'])
    for t in ('84',*z):
        for m in (['S'] if t=='84' else LABEL):
            v=a['models']['S' if m=='S' else m+t]
            print('| '+t+' | '+LABEL.get(m,'共同起点')+' | '+' | '.join(f'{q:.4f}' for q in v['std'])+' |')
    print('\n## 口径与核验\n')
    print('每个模型用自己的观测归一化和均值网络。每一维的均值差和标准差之差，都除以第 84 千轮该维的动作标准差。'
          '各项先在输入和坐标上平均平方，最后开根号。共享同一份标准正态随机数时，限幅前合计的平方等于前两项平方之和。'
          '第七维占比用该维的限幅后归一化平方差除以八维之和，不是实际关节位移或力矩的占比。\n')
    print('对前七维，按两模型的正负限幅点把标准高斯变量分段。段内动作差是一次函数，直接积分平方，'
          '避免额外抽样误差。第八维保留原动作。各维核对了限幅只会缩小或保持差异，另用独立数值积分核对 487 例。'
          '没有追加仿真，没有借用五库评测选择模型。\n')
    print('本次数据为[逐维结果](hundredMotion'+str(a['end'])+'.json)。'
          '代码见[固定输入](hundred_motion.py)、[分段积分](hundred_distance.py)与[数值核对](test_hundred_distance.py)。')


if __name__=='__main__':
    brief(read(Path(sys.argv[1]),int(sys.argv[2])))
