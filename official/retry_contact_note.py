"""Explain net success changes, the two directions of recovery and the timing of force violations."""
import json,sys
from pathlib import Path
from hashlib import sha256
import numpy as np

NAMES={'force':'C 在分配额外份数时把超力计为三次，M 按全部失败等权。后缀 R 表示允许从安全失败前八步重开，P 用原库。',
       'seven':'D 按历史成败为原库另加七倍份数。DR 还允许从失败前八步重开，F 改为提前四步，A 分段调整。',
       'clock':'同一张加七倍的表上，DR 提前八步，F 提前四步，A 分段调整重开时点。',
       'wide':'M 按历史成败分配加份，V 重新分配同样数量的额外份数，R 表示允许从失败前八步重开。',
       'lead':'MR 沿用提前八步重开。对第 33 步及以后的安全失败，T8 提高读档概率，T24 还把存档提前到失败前 24 步。',
       'early':'P 用原库。MR 允许从失败前八步重开。E 对第 2–8 步安全失败还保存走到一半时的状态。',
       'both':'MR 允许从失败前八步重开。E 对第 2–8 步安全失败还保存走到一半时的状态。Z 在 E 的基础上也改变第 33 步及以后的存档时点和读档概率。'}
TITLES={'force':'超力加权','seven':'七倍加份后的长训','clock':'重开时点','wide':'分配额外份数','lead':'晚期失败的重开时点','early':'早期失败的重开','both':'早期和晚期失败的重开'}
TASKS=('大齿轮','16 毫米销','12 毫米销','8 毫米圆杆','RJ45')


def verify(root,kind):
    d=json.loads((root/('retryContact'+kind.capitalize()+'.json')).read_bytes())
    assert d['method']==kind
    assert d['labels']==['success','contact_1','contact_2_5','contact_6_8','contact_9_32','contact_33_plus','other_safety','timeout']
    assert d['tasks']==['gear_mesh_large','peg_insert_16mm','peg_insert_12mm','rod_insert_8mm','rj45']
    assert list(map(int,d['points']))==list(range(89,101) if kind=='seven' else range(85,93 if kind in ('wide','force') else 89))
    for t,p in d['points'].items():
        raw=(root/p['file']).read_bytes()
        assert sha256(raw).hexdigest()==p['sha']
        old=json.loads(raw)
        assert old['at']==int(t)*1000 and old['tasks']==d['tasks']
        for k,v in p['counts'].items():
            c=np.array(v)
            assert c.shape==(8,5) and c.min()>=0 and (c.sum(0)==20480).all()
            ref=old['totals'][p['names'][k]]
            assert c[0].tolist()==ref['by_task'] and c[1:7].sum(0).tolist()==ref['safety'] and c[-1].tolist()==ref['timeout']
        for name,b in p['changes'].items():
            dst,src=name.split('_')
            z=np.array(b['task_tables'])
            assert z.shape==(5,8,8) and z.min()>=0
            np.testing.assert_array_equal(z.sum(2).T,p['counts'][src])
            np.testing.assert_array_equal(z.sum(1).T,p['counts'][dst])
            assert z[:,1:,0].sum()==b['rescued'] and z[:,0,1:].sum()==b['lost']
            assert b['rescued']-b['lost']==b['net']
    return d


def row(matrix):
    assert matrix.shape==(8,8)
    delta=matrix.sum(0)-matrix.sum(1)
    won=matrix[1:,0].sum()
    lost=matrix[0,1:].sum()
    gain=matrix[1:6,0].sum()-matrix[0,1:6].sum()
    other=matrix[6:,0].sum()-matrix[0,6:].sum()
    swaps=matrix[1:6,6:].sum()-matrix[6:,1:6].sum()
    assert delta[0]==won-lost==gain+other and -delta[1:6].sum()==gain+swaps
    return int(won),int(lost),int(gain),int(other),int(swaps),delta


def render(kind,d):
    print('# '+TITLES[kind]+'与超力的关系\n')
    print(NAMES[kind]+' 只看原噪声，按同一库、初态、试次和轮次配对。每个模型每点 102,400 局。'
          '一次终止有多种标志时优先记超力。以下只拆解已有成绩，不能用来挑选训练样本。\n')
    series=d['points']
    for start in list(map(int,series))[::4]:
        end=start+3
        window=[series[str(k)]['changes'] for k in range(start,end+1)]
        print(f'## 第 {start}–{end} 千轮\n')
        print('挽回是对照失败、实验组成功，丢失则相反。超力净挽回只看超力和成功的双向转换。'
              '超力与其他失败互换时，超力总数会变，成功率不变。\n')
        print('| 实验组 − 对照 | 千轮 | 挽回 | 丢失 | 净增成功 | 超力净挽回 | 其他失败净挽回 | 超力净转其他失败 |')
        print('|---|---|---:|---:|---:|---:|---:|---:|')
        task_rows=[]
        direct=[]
        for pair in window[0]:
            name=pair.replace('_',' − ')
            tables=[np.array(item[pair]['task_tables']) for item in window]
            total=sum(tables)
            for label,matrix in zip([*range(start,end+1),'四点合计'],tables+[total],strict=True):
                win,loss,p,q,r,diff=row(matrix.sum(0))
                print(f'| {name} | {label} | {win:,} | {loss:,} | {diff[0]:+,} | {p:+,} | {q:+,} | {r:+,} |')
            for task,matrix in zip((*TASKS,'合计'),[*total,total.sum(0)],strict=True):
                diff=row(matrix)[-1]
                net=matrix[1:,0]-matrix[0,1:]
                assert net.sum()==diff[0]
                direct.append(f'| {name} | {task} | '+' | '.join(f'{x:+,}' for x in
                                (net[0],net[1],net[2]+net[3],net[4],net[5],net[6],diff[0]))+' |')
                task_rows.append(f'| {name} | {task} | '+' | '.join(f'{x:+,}' for x in diff)+' |')
        print('\n下表合计四个点，各列均为实验组减去对照组。失败列为负表示对应失败减少。\n')
        print('| 比较 | 任务 | 成功 | 首步超力 | 2–5 步 | 6–8 步 | 9–32 步 | 33 步起 | 其他安全失败 | 纯超时 |')
        print('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
        print(*task_rows,sep='\n')
        print('\n再只计各类失败与成功的直接互转。每一列均为挽回减丢失，六列之和等于净增成功。\n')
        print('| 比较 | 任务 | 首步超力 | 2–5 步 | 6–32 步 | 33 步起 | 其他安全失败 | 纯超时 | 净增成功 |')
        print('|---|---|---:|---:|---:|---:|---:|---:|---:|')
        print(*direct,sep='\n')
        print()
    print('四点复用了同一批初态。合计数描述结局转换，不代表四次独立训练。'
          f'详见[逐任务转移表](retryContact{kind.capitalize()}.json)。')


if __name__=='__main__':
    kind=sys.argv[2]
    render(kind,verify(Path(sys.argv[1]),kind))
