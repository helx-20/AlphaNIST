"""Production sampling audit from saved candidate summaries for four completed controls."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np

GROUPS=(('bendr','原机随机 R'),('bendw','原机优先 W'),
        ('midr','新机随机 R'),('midw','新机优先 W'))


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def read(path):
    source=sha(path/'segment_rates.py')
    start=set()
    all_data={}
    for tag,label in GROUPS:
        n=4000 if tag.startswith('bend') else 2000
        f=path/f'rates97{tag}{n}.json'
        d=json.loads(f.read_bytes())
        assert d['name']==tag.capitalize()+'GrowplainS94U'+str(n)
        p=path/(d['name']+'.json')
        r=json.loads(p.read_bytes())
        assert d['arm']==tag and d['receipt']==sha(p) and d['source']==source
        assert d['groups']==[v['hashes'][f'groups-{i}.pt'] for i,v in enumerate(r['ranks'])]
        assert d['keep']==2000 and d['updates']==n and r['updates']==n
        assert d['whole']['pools']==4000 and [k['pools'] for k in d['windows']]==[1000]*4
        assert d['start']==r['parent']
        start.add(d['start'])
        whole=d['whole']
        markers=np.array(whole['events'])
        assert markers.shape==(4,2) and markers.min()>=0 and (markers[0]>=markers[1]).all()
        assert np.allclose(markers,np.sum([b['events'] for b in d['windows']],axis=0))
        assert np.allclose(whole['columns'],np.mean([b['columns'] for b in d['windows']],axis=0))
        metrics=whole['metrics']
        assert markers[0].sum()==metrics['failure_all'] and markers[1].sum()==metrics['failure_used']
        if n==2000:
            assert markers[0].tolist()==[r['total']['timeout'],r['total']['safety']]
        else:
            # A 4,000-update receipt includes the later two thousand. Close the prefix to 114k only.
            last=json.loads((path/'bendPoint114.json').read_bytes())['training'][f'b116{tag}114']
            assert last['dataset']==tag and last['age']==114000 and last['entropy_on']==2000
            step,done,ok,bad,_=np.sum(last['training'],axis=0)
            assert step==2097152000 and markers[0].tolist()==[done-ok-bad,bad]
        all_data[tag]=d
    assert len(start)==1
    return all_data


def table(header,rows):
    print('| '+' | '.join(header)+' |')
    print('| '+' | '.join(['---']+['---:']*(len(header)-1))+' |')
    for r in rows:
        assert len(r)==len(header)
        print('| '+' | '.join(r)+' |')
    print()


def show(book):
    def hit(tag,i):
        e=book[tag]['whole']['events']
        return e[1][i]/e[0][i]
    def val(tag,key):
        return book[tag]['whole']['metrics'][key]['mean']
    print('# 从四份中选一份，哪些失败进入了训练\n')
    print(f"原机的优先选片组只选了四分之一的数据，却选中 {hit('bendw',1):.2%} 的安全失败、"
          f"{hit('bendw',0):.2%} 的纯超时。两类失败指终止动作所在的 32 步片段入选。"
          f"同机随机选片选中的比例分别为 {hit('bendr',1):.2%} 和 {hit('bendr',0):.2%}。\n")
    print(f"第二台机器也有相同方向。优先组选中 {hit('midw',1):.2%} 的安全失败和 {hit('midw',0):.2%} 的纯超时，"
          f"随机组分别为 {hit('midr',1):.2%} 和 {hit('midr',0):.2%}。"
          f"两台机器的优先组重算优势后，全池标准化优势前的倍率分别为 {val('bendw','slope'):.3f}、{val('midw','slope'):.3f}。"
          '优势偏离均值较远的片段更容易入选，也拉高了重算时用的标准差。只按入选概率补权，不能同时消掉倍率和平移。\n')
    print('这四组都是旧仿真器下已启动的对照，可能从失败前的状态重新开始。新一轮改用筛过的初态，先固定原池标准化结果，再选样和补权。'
          '原先计划的两组限额、两组约束均值没有启动，不能评价其效果。\n')
    print('从相同的 112,000 轮动态重开模型出发，各取前 2,000 轮。每组每轮两张卡，每卡一池，合计 16,000 个卡池。'
          '每池先采 16,384 段，按各组规则选 4,096 段。各组只在同一台训练机内作对照。'
          '即便起点相同，更新后各组实际遇到的轨迹也会变化。\n')
    print('## 每类失败被选中多少次\n')
    rows=[]
    for t,l in GROUPS:
        e=np.asarray(book[t]['whole']['events'])
        rows.append([l,*[f'{int(v):,}' for v in e[:2,1]],f'{hit(t,1):.2%}',
                     *[f'{int(v):,}' for v in e[:2,0]],f'{hit(t,0):.2%}'])
    table(['组别','安全失败','选中','选中比例','纯超时','选中','选中比例'],rows)
    print('同一片段内可以结束多局，按终止次数分别计入。超时同一步同时触发安全失败归入安全失败。'
          '安全失败涵盖超力和越界等原因。未选的轨迹仍参与更新重开历史和关键度模型。\n')
    print('## 选择了哪些片段\n')
    print('把每段的 32 个优势减去该卡全池均值，求平方和，记作离差平方。下表对各池份额等权平均。'
          '前两列的分母是全池所有片段数和全池离差平方总量。后两列仍以全池离差平方总量为分母。'
          '没有失败终止帧的片段可能来自最终失败的长轨迹。\n')
    rows=[]
    for t,l in GROUPS:
        cols=np.array(book[t]['whole']['columns'])
        assert cols.shape==(6,4)
        all_failed=cols[0,1:].sum()/cols[0].sum()
        rows.append([l,f'{all_failed:.2%}',f'{cols[2,1:].sum():.2%}',f'{cols[4,1:].sum():.2%}',
                     f'{cols[4,0]:.2%}',f"{val(t,'centered_share'):.2%}"])
    table(['组别','含失败段占比','含失败段的离差','入选且含失败','入选且不含失败','入选合计'],rows)
    print('## 重算优势后，原信号保留多少\n')
    print('设全池与入选的均值和标准差分别为 m、s 和 m′、s′，标准差均按样本口径再加 10⁻⁸。'
          'v 为全池原始逐行权重均值，v′ 为入选后用 1/(4π) 校正的逐行权重均值。对同一条入选记录，'
          '把权重固定为校正值除以 v，则更新前的标准化优势可写成 b × (A−m)/s + a，'
          '其中 b=(v/v′)(s/s′)，a=(v/v′)(m−m′)/s′。下表用双精度复算，忽略单精度舍入。'
          '最后两列分别是有符号平移的平均值和先取绝对值再平均的结果。\n')
    rows=[]
    for t,l in GROUPS:
        rows.append([l,f"{val(t,'expected_share'):.2%}",f"{1-val(t,'proxy'):.2%}",
                     f"{val(t,'selected_sd_ratio'):.3f}",f"{val(t,'slope'):.3f}",
                     f"{val(t,'shift'):+.5f}",f"{val(t,'shift_abs'):.5f}"])
    table(['组别','预计离差份额','代理代价降低','标准差比 s′/s','倍率 b','平移 a','绝对平移'],rows)
    print('代理代价把每段原权重均值的平方乘离差平方，再除以入选概率 π 后求和。'
          '相对同池等概率的降幅逐池算再平均。它没有包含梯度方向、不同记录的协方差、PPO 截断或后续优化器更新。'
          '因此，不能用这一列判断策略梯度方差或五库成功率的变化。\n')
    print('## 抽样校正与原始计数的区别\n')
    print('把每次选中的终止按 1/(4π) 计数，再乘 4，与全池相应终止数比较。在给定候选池时，这个比值的期望为 1。'
          '这里刻意只查抽签，不叠加训练原权重。它不能验证完整训练梯度的无偏性。\n')
    rows=[]
    for t,l in GROUPS:
        e=np.asarray(book[t]['whole']['events'])
        rows.append([l,*[f'{v:.3%}' for v in (e[2]/e[0])[::-1]],*[f'{v:.5f}' for v in (4*e[3]/e[0])[::-1]]])
    table(['组别','安全预计选中','超时预计选中','安全校正比','超时校正比'],rows)
    print('从每张卡保存的终止帧位置恢复片段编号，逐轮核回入选和未入选的失败数。'
          '全程安全失败另与训练回执按从头开局、读档重开的拆分交叉核对。两组较长试验只使用前半段，'
          '前半段的完整失败总数和安全失败数另与 114,000 轮时的逐任务记录对齐。\n')
    print('[原机选片设计](BEND_PLAN_CN.md) · [第二台机器的对照设计](MID_PLAN_CN.md) · [逐卡复算](segment_rates.py) · '
          '[直接枚举测试](test_segment_rates.py) · [汇总程序](segment_rates_note.py)\n')
    print('逐组汇总见'+'、'.join(f'[{l}](rates97{t}{4000 if t.startswith("bend") else 2000}.json)' for t,l in GROUPS)+'。')


if __name__=='__main__':
    show(read(Path(sys.argv[1])))
