"""Audit actual trajectory pairing without treating identical seeds as identical data."""
from pathlib import Path
from itertools import combinations
import json
from native_scale import ARMS, ORIGINAL

names={'bn':'常规单池','gsn':'梯度单池','gdna':'均分双池','gdpa':'梯度双池',
       'bx':'修正版常规','gsx':'修正版梯度'}
HERE=Path(__file__).resolve().parent
d=json.loads((HERE/'nativeStart140.json').read_bytes())
assert list(d['plan'])==list(names)
for v in names:
    host,name,n,code,parent=d['plan'][v]
    assert parent==ORIGINAL and host in ('H','J') and n in (2,4)
    if v in ARMS:
        assert [n,code]==[ARMS[v][i] for i in [0,2]]
        source=json.loads((HERE/('source140'+v+'114.json')).read_bytes())
        assert source['code']==code and source['parent']==parent and source['run']==name
        for seed,values in d['checked'][v]['run'].items():
            for f,z in values.items():
                assert source['streams'][seed][f]==z


def row(*args):
    print('| '+' | '.join(map(str,args))+' |')


def head(*args):
    row(*args)
    row(*['---']*len(args))


def counts(rows,f):
    return '、'.join(str(f(a)) for _,a in sorted(rows.items(),key=lambda x:int(x[0])))


def show(title,items):
    print('\n## '+title+'\n')
    head('比较','初态编号相同','同一步随机状态相同','允许错位后相同','同一步动作张量完全相同')
    for pair,records in items:
        w=counts(records,lambda a:'是' if a['first_ids'] else '否')
        row(pair,w,counts(records,lambda a:a['paired']),counts(records,lambda a:a['overlap']),
            counts(records,lambda a:a['agree'][2]))


print('# 相同种子下，原版四组训练究竟共享了哪些数据？\n')
print('四组原版训练在共同的卡上，首批初态编号、抽签值、权重和材料都相同。抽动作时的随机数流有些从第一步就不同。全组比较可以按评测试次配对，不能假设训练轨迹也逐条相同。\n')
print('下表按两组共有的种子从小到大列数。前两项对应 96 和 97，双池之间另列 98 和 99。每项最多 32，指第一次参数更新之前的 32 个动作。两次抽动作前后的 CUDA 随机状态摘要都相同，才记作随机状态相同。每条序列中的 32 个抽前状态都不重复。')
rows=[]
for a,b in combinations(ARMS,2):
    key=a+'-'+b
    if key not in d['pairs']:a,b=b,a
    w=d['pairs'][a+'-'+b]
    assert all(x['first_ids'] for x in w.values())
    rows.append((names[a]+'与'+names[b],w))
show('四组正式训练之间',rows)
assert all(x['paired']==32 and x['agree'][2]==1 for x in d['pairs']['gsn-gdna'].values())
assert d['pairs']['bn-gsn']['96']['offset']==[-9]
print('\n例如梯度单池与均分双池在 96、97 上的 32 次抽前、抽后状态都对齐，整张动作张量却只有第一步相同。常规单池与梯度单池在 96 上，同一步没有匹配，前者的第 10 至 32 步与后者的第 1 至 23 步对齐。只凭摘要不能判断动作差值大小，也不能确定随机流偏移的原因。')
show('各自的 8 轮短测与正式训练',[(names[v],d['pilots'][v]) for v in names if v in ARMS])
show('两版仿真器的正式训练',[(names[u]+'与'+names[v],d['pairs'][u+'-'+v]) for u,v in [('bn','bx'),('gsn','gsx')]])
print('\n修正版筛掉过部分训练初态，使用同一随机数也可能抽到不同编号。这里的“否”指某张卡至少一项不同，不代表整张卡的每个初态都换了。材料核对使用训练起步记录，动作一致指一整张卡的张量逐字节相同。没有据此挑选或重跑种子。')
