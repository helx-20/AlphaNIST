"""Same-cohort accounting for the extra classifier updates."""
import json
from pathlib import Path
import sys


def lines(doc,clock):
    assert doc['lock']==clock['source'] and doc['actor']==clock['actor']
    assert doc['tables']['shared64']==clock['table']
    assert doc['measures']==['births','failed','safety','timeout'] and doc['cuts']==[.01,.1]
    assert [e['age'] for e in doc['events']]==list(range(64000,69000,1000))
    named={'one':'千轮版','two':'两千轮版'}
    for name,run in doc['runs'].items():
        m=clock['order'].index(name)
        assert run['audit']==clock['results'][name]['audit']
        assert [r['record'] for r in run['records']]==[z['records'][m] for z in clock['ranks']]
    print('# 多更新一次风险模型，下一千轮能多识别多少失败？\n')
    print('每次取同一批后续开局，分别用不同时间保存的风险表排序。上榜条件按五任务等权的目标概率计算，保留全库风险最高的 1% 或 10%，边界同分按比例计入。覆盖率是这些开局包含的失败占全部失败的比例。\n')
    print('## 只看额外两次刷新\n')
    print('每 1,000 轮更新的路径在 65、67 千轮各多更新一次。下表比较这次更新与该路径自己的上一张表，两张表面对完全相同的后续开局。每组差值单位为百分点。\n')
    print('| 训练阶段（千轮） | 开局来源 | 旧表前 1% | 新表前 1% | 差 | 旧表前 10% | 新表前 10% | 差 |')
    print('|---|---|---:|---:|---:|---:|---:|---:|')
    for i in (1,3):
        e=doc['events'][i]
        new,prev=e['tables'][:2]
        for key,d in e['donors'].items():
            values=[]
            for j in (0,1):
                a,b=[d['scores'][n][j]['coverage'] for n in (prev,new)]
                assert abs(b-a-d['delta'][new+'-'+prev][j])<1.e-12
                values.extend([f'{a:.3%}',f'{b:.3%}',f'{100*(b-a):+.3f}'])
            print(f"| {64+i}→{65+i} | {named[key]} | "+' | '.join(values)+' |')
    print('\n## 安全失败和纯超时的覆盖率分别怎么变？\n')
    print('每行仍比较千轮版刚更新的风险表与它自己的上一张表。安全失败覆盖率以全部安全失败为分母，纯超时覆盖率以全部纯超时为分母。两类分母都按开局概率还原。表内差值为百分点。\n')
    print('| 阶段（千轮） | 开局来源 | 取最高风险 | 安全失败覆盖变化 | 纯超时覆盖变化 | 纯超时占失败 | 安全失败对总变化的贡献 | 纯超时对总变化的贡献 | 总覆盖变化 |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|')
    for i in (1,3):
        e=doc['events'][i]
        new,prev=e['tables'][:2]
        for name,d in e['donors'].items():
            _,n,s,t=d['total']
            assert min(s,t)>0 and abs(s+t-n)<1.e-7
            for j,cut in enumerate(doc['cuts']):
                before,after=[d['scores'][table][j] for table in (prev,new)]
                for r in before,after:
                    assert r['cut']==cut
                    assert abs(sum(r['kept'][2:])-r['kept'][1])<1.e-7
                    for k,den,num in zip(('coverage','safety','timeout'),(n,s,t),r['kept'][1:],strict=True):
                        assert abs(r[k]-num/den)<1.e-12
                a,b=[100*(after[k]-before[k]) for k in ('safety','timeout')]
                parts=[a*s/n,b*t/n]
                v=100*d['delta'][new+'-'+prev][j]
                assert abs(sum(parts)-v)<1.e-10
                print(f'| {64+i}→{65+i} | {named[name]} | {cut:.0%} | {a:+.3f} | {b:+.3f} | {t/n:.2%} | '
                      f'{parts[0]:+.3f} | {parts[1]:+.3f} | {v:+.3f} |')
    print('\n两类覆盖率变化分别乘以该类在失败中的占比，得到对总覆盖变化的贡献，按未舍入的数值相加。67→68 千轮的最高风险 1% 中，安全失败覆盖变化在两条轨迹上方向相反，纯超时覆盖率则都下降。')
    print('\n## 两条路径已经积累了多少差距？\n')
    print('67 千轮时，两张 66 千轮的风险表已经不同。先列它们在同一批后续开局上的差，再加上千轮版新一次更新的变化，得到两条在用风险表的总差。各列单位均为百分点。\n')
    print('| 开局来源 | 取最高风险 | 千轮版 66 − 两千轮版 66 | 千轮版 67 − 千轮版 66 | 千轮版 67 − 两千轮版 66 |')
    print('|---|---:|---:|---:|---:|')
    for key,d in doc['events'][3]['donors'].items():
        for j in (0,1):
            a,b,c=[d['delta'][k][j] for k in ('one66-two66','one67-one66','one67-two66')]
            assert abs(a+b-c)<1.e-12
            print(f"| {named[key]} | {doc['cuts'][j]:.0%} | {a*100:+.3f} | {b*100:+.3f} | {c*100:+.3f} |")
    print('\n## 所有后续开局\n')
    print('表内开局数和失败局数是实际观测数。覆盖率按开局时的目标概率与实际抽样概率之比还原。两条训练各自提供一批轨迹，只在同一行内换风险表。\n')
    print('| 千轮 | 来源 | 开局数 | 失败局数 | 千轮表前 1% | 两千轮表前 1% | 千轮表前 10% | 两千轮表前 10% |')
    print('|---|---|---:|---:|---:|---:|---:|---:|')
    for i,e in enumerate(doc['events']):
        assert e['first']==32000*i+int(i>0) and e['last']==32000*(i+1)-350
        for key,d in e['donors'].items():
            n=sum(r['starts'] for r in d['ranks'])
            failed=sum(r['failed'] for r in d['ranks'])
            values=[]
            for j in (0,1):
                for arm in ('one','two'):
                    law=e['donors'][arm]['active']
                    values.append(f"{d['scores'][law][j]['coverage']:.3%}")
            print(f"| {64+i}→{65+i} | {named[key]} | {n:,} | {failed:,} | "+' | '.join(values)+' |')
    print('\n每段只收本段开始后出生、且最晚终止仍在段内的开局。首段包含每卡初始的 4,096 道。换表当步的重置仍沿用旧表，从下一步开始统计，每段最后收录的出生步为段末减 350。68→69 千轮是单独的关熵阶段。\n')
    print('风险表在所用开局之前已冻结。风险排序与抽样概率排序相同，因为整库均匀底座对每个槽相同。按整局安全失败或超时统计，每次实际开局最多记一次，重访同一槽仍是新开局。两条训练没有中途分裂。\n')
    print('这项检查只回答排名覆盖，不能推出换表后策略会成功多少次。策略水平见[固定五库](FREQUENCY_EVAL_CN.md)。[复算数据](frequencyRisk68.json) · [复算程序](frequency_risk.py) · [耗时及随机序列](FREQUENCY_CLOCK_CN.md)')


if __name__=='__main__':
    root=Path(sys.argv[1])
    lines(*(json.loads((root/name).read_bytes()) for name in ['frequencyRisk68.json','frequencyClock68.json']))
