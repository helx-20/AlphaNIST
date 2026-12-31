"""Verify each segment, identify releases by model signature, and compare movement in common units."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from pick_rate_note import PINS

CAP=float(np.float32(.00001))
START='717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa'
SOURCE='0c1bc012d09e7479d14487224ccdb7a90ee27d24ffd290c7710b3783fe45a088'
GROUPS={'P':'常规','A':'动态重开','W':'按优势','R':'随机','W2':'按优势，复现','R2':'随机，复现'}


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def read(d,k,h=None):
    p=d/(k+'.json')
    if h:assert digest(p)==h
    return json.loads(p.read_bytes())


def release(d,code,n):
    if code in ('P','A'):
        name='clock' if n<=88 else 'seven'
    elif code.endswith('2'):
        name='pickRepeat'
    else:
        name='wpick' if n<=86 else 'pickLong' if n<=90 else 'pickEnd'
    f=name+'Point'+str(n)
    return read(d,f,PINS.get(f+'.json'))


def compare(d,code,train=True):
    old=read(d,'pickRate118',PINS['pickRate118.json'])
    assert digest(d/'motion_path.py')==SOURCE
    h=read(d,'motion118'+code)
    assert h['code']==code and h['actor']==START and h['source']==SOURCE and h['obs']==old['proof']['panel']
    assert h['start']==old['start'] and h['start']['model']==START
    age=84000
    prev=h['start']
    points=[]
    summary=[]
    for seg in h['segments']:
        name=seg['stem']
        receipt=read(d,name,seg['source'])
        assert receipt['parent']==seg['parent']==prev['model'] and receipt['initial_lr']==prev['lr']
        assert receipt['log']==seg['log'] and receipt['stem']==name and seg['base']==age
        assert seg['first']==(90 if code.endswith('2') else 80+2*h['segments'].index(seg))
        assert not receipt['solver_faults'] and not receipt['entropy_off']
        assert receipt['entropy_on']==receipt['updates']==len(seg['curve'])==len(seg['points'])*200
        for j,v in enumerate(seg['points']):
            age+=200
            assert age==v['age'] and v['steps']==20*(age+1)
            rates=np.asarray(seg['curve'][200*j:200*j+200])
            assert v['lr']==rates[-1] and v['rates']['count']==int((rates==CAP).sum())
            assert rates.min()>=CAP and rates.max()<=.01
            if code in ('W','R','P') and age<=86000:
                z=old['series'][code]['points'][(age-84200)//200]
                assert z['model']==v['model'] and z['rates']==v['rates'] and z['std']==v['std']
                for g in ('all','controls','other'):
                    np.testing.assert_allclose(z['move'][g]['rms_move'],v['move'][g]['policy'],atol=1e-12)
            for key,x in v['move']['all'].items():
                t=np.array(x)
                assert t.shape==(8,) and np.isfinite(t).all() and t.min()>=0
                a,b=[np.asarray(v['move'][g][key]) for g in ('controls','other')]
                np.testing.assert_allclose(t*t,(2414*a*a+3486*b*b)/5900,atol=1e-13)
            if age%1000==0 and train:
                doc=release(d,code,age//1000)
                sig=[z for z in doc['training'].values() if z['age']==age and z['sha']==v['model']]
                assert sig
                for item in sig:
                    assert item['log']==v['prefix'] and item['parent']==seg['parent']
                    assert item['entropy_on']==age-seg['base'] and not item['entropy_off']
                    pilot=read(d,name.rsplit('U',1)[0]+'U36',item['pilot'])
                    assert pilot['code']==receipt['code'] and pilot['parent']==seg['parent']
                    if 'code' in item:assert item['code']==receipt['code']
                    else:assert code=='P' and 89000<=age<=92000
            prev=v
            points.append(v)
        assert receipt['model']['sha']==prev['model']
    assert age==(86000 if code.endswith('2') else 92000)
    sigma=np.asarray(h['start']['std'])
    assert sigma.shape==(8,) and sigma.min()>0
    for i in range(0,len(points),10):
        part=points[i:i+10]
        assert len(part)==10
        def path(key,group='all',subset=slice(None)):
            a=np.array([x['move'][group][key] for x in part])/sigma
            return np.sqrt((a[:,subset]**2).mean(axis=1)).mean()
        summary.append(dict(end=part[-1]['age']//1000,sd=part[-1]['std'][3],floor=sum(v['rates']['count'] for v in part),
                        mean=np.mean([v['rates']['mean'] for v in part]),before=path('policy'),
                        network=path('network'),scale=path('scales'),total=path('total'),
                        arm4=path('network',subset=[3]),other=path('network',subset=[0,1,2,4,5,6,7]),
                        controls=path('network','controls'),noncontrols=path('network','other')))
    return summary


def table(head,rows):
    print('| '+' | '.join(head)+' |')
    print('|---'+'|---:'*(len(head)-1)+'|')
    for row in rows:
        assert len(row)==len(head)
        print('| '+' | '.join(map(str,row))+' |')
    print()


def report(d):
    data={c:compare(d,c) for c in GROUPS}
    w,r=data['W'],data['R']
    ratio=np.mean([t['network'] for t in w[1:]])/np.mean([t['network'] for t in r[1:]])
    print('# 选片方式改变后，动作噪声和网络输出分别怎样变化')
    print()
    print(f"从 86 到 92 千轮，按优势选片的 6,000 轮中有 {sum(x['floor'] for x in w[1:]):,} 轮结束时学习率处于下限，"
          f"随机选片有 {sum(x['floor'] for x in r[1:]):,} 轮。每隔 200 轮在同一批输入上看一次，"
          f"按优势组由网络和观测归一化带来的动作均值移动量是随机组的 {ratio:.1%}。"
          "这个数表示输出变化有多大，不能用来判断方向对不对。")
    print()
    print('## 每两千轮的学习率和第四关节噪声')
    print()
    print('每格分母 2,000 轮，记录轮末学习率等于 0.00001 的次数，以及该段结束时第四关节学到的标准差。'
          '轮末在下限不代表轮内二十次更新一直在下限。复现指训练种子由 80、81 换成 90、91，仍由同一 84 千轮模型出发。')
    print()
    allrows=[(c,x) for c in GROUPS for x in data[c]]
    table(['组','千轮','下限次数','平均轮末学习率','第四维标准差'],
          [[GROUPS[c],str(x['end']-2)+'–'+str(x['end']),x['floor'],f"{x['mean']:.8f}",f"{x['sd']:.5f}"] for c,x in allrows])
    print('## 相同输入的动作均值每两百轮移动多少')
    print()
    print('左侧先看限幅前均值。再看七关节按原界限截断、夹爪照旧后的期望动作。后者将网络与噪声分别替换，'
          '对两种替换次序取平均。先拆向量，再对每个部分单独算均方根，所以两列大小不能直接相加。')
    print()
    table(['组','终点千轮','限幅前','限幅后合计','其中网络','其中噪声','网络第 4 维','网络其余维'],
          [[GROUPS[c],x['end'],*(f'{x[v]:.5f}' for v in ('before','total','network','scale','arm4','other'))] for c,x in allrows])
    print('## 这个比较能说明什么')
    print()
    print('每项均以 84 千轮对应动作的原始标准差作单位。按 5,900 个固定训练侧输入和列出的动作维度取均方根，再对十个相邻的 200 轮区间等权平均。'
          '动作输入和环境状态都固定，保留策略自己的观测归一化。限幅后均值是对高斯噪声精确积分，并非把限幅前均值直接截断。这里也没有让仿真器再往前走。')
    print()
    print('轮末学习率、策略本身、抽中的训练数据会相互影响。移动较少既可能来自更新更稳定，也可能来自步幅变小。'
          '这项描述不分配因果贡献，不把一次轨迹的相邻检查点当成不同训练种子。实际成功率见五库配对结果。')
    print()
    print('共核对 180 个检查点、两卡每轮学习率和全部 36 个千轮点的模型与日志前缀。共同起点及常规、按优势、随机三组的最初十个检查点还与早期记录逐一核对。'
          '复算见 motion_path.py、test_motion_path.py、motion_path_note.py 和六组 motion118 汇总。')


if __name__=='__main__':
    report(Path(sys.argv[1]))
