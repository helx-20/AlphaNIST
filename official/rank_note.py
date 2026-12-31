"""Summarize the fixed, two-batch contact-order diagnostic without re-scoring the policy."""
from pathlib import Path
import json,hashlib,sys
import numpy as np


def report(root):
    source=root/'solve120pilot.json'
    doc=json.loads((root/'rank120pilot.json').read_bytes())
    old=json.loads(source.read_bytes())
    assert doc['base']==hashlib.sha256(source.read_bytes()).hexdigest()
    assert doc['phase']==old['phase']=='pilot' and doc['gpu']==old['gpu']==1
    p=doc['panels']
    x,y=p['d'],p['r']
    for key,v in x.items():
        if key!='summary':
            assert v==old['panels']['d'][key]
    for row in (x,y):
        m=np.array(row['table'])
        assert m.sum()==row['n']==5120 and np.array_equal(m,row['summary']['table'])
        assert m[0,1:].sum()+m[1:,0].sum()==row['flip']==row['flips']['n']
        assert m[1:,1:].sum()==row['both']
        assert row['before']+row['action']+row['same']==5120
        assert sum(row['bins']['early'])==5120
    net=doc['net']
    effect=doc['effect']['flip']
    assert effect['old']==x['flip'] and effect['new']==y['flip']
    assert effect['fixed']+effect['both']==effect['old'] and effect['added']+effect['both']==effect['new']
    assert net['net'][0]==net['rescued']-net['lost'] and net['net'][3]==effect['delta']
    assert np.array_equal(net['net'],np.subtract(y['summary']['counts'],x['summary']['counts']))
    r=doc['records']
    assert len(set(t['log'] for t in r.values()))==4
    durations={k:sum(r[k+i]['seconds'] for i in '12') for k in 'dr'}
    print('# 给已选出的接触排序，能否让成败稳定下来')
    print()
    print(f"同样的 5,120 对试次，求解器已开重复选项，排序前有 **{x['flip']} 对**一成一败，排序后有 **{y['flip']} 对**。原先的分歧中有 {effect['fixed']} 对消失，又有 {effect['added']} 对新增。"
          +('这两遍仍有成败翻转。' if y['flip'] else '本次短测没有看到成败翻转，还需要独立试次复核。'))
    print()
    print('使用十万轮动态重开策略、六成推理噪声、同一张卡。每组两个独立进程，每遍两批，每批 2,560 道。两组的初态、仿真道和标准高斯噪声一致，策略按当前观测选择动作。只在接触筛选结束后给提交的接触行排序。两组均保留原筛选顺序与容量，均跳过 MuJoCo 内部传感，仍读取任务接触力。')
    print()
    print('|设置|第一遍成功|第二遍成功|两遍均败|一成一败|动作与读数一致|两次合计秒数|')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for k,name in [('d','仅求解器重复'),('r','另加排序')]:
        row=p[k]
        a,b=row['summary']['success']
        print(f"|{name}|{a:,}|{b:,}|{row['both']}|{row['flip']}|{row['same']:,}|{durations[k]:.1f}|")
    print()
    print(f"同一试次把两边各两遍交叉配对，平均挽回 {net['rescued']:.2f} 局，又丢失 {net['lost']:.2f} 局。排序后平均净增成功 {net['net'][0]:+.2f} 局，安全失败 {net['net'][1]:+.2f} 局，纯超时 {net['net'][2]:+.2f} 局。四种配对共用试次。耗时取各进程日志报告值之和，包含诊断，不能外推为训练开销。")
    print()
    print('## 首次出现可见差异的步数')
    print()
    print('|设置与范围|相同|第 1 步|第 2–8 步|第 9–32 步|第 33–128 步|第 129 步起|先见读数差|')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for k,name in [('d','排序前'),('r','排序后')]:
        for row,s in [(p[k],'全部'),(p[k]['flips'],'仅翻转')]:
            a=row['bins']['early']
            assert sum(a)==row['n'] and a[0]==row['same']
            print('|'+name+s+'|'+'|'.join(map(str,a+[row['before']]))+'|')
    print()
    print('上表逐步比执行动作、位姿、关节速度与接触力，截止双方中较早一次结束。最后一列为任一物理读数先于动作出现差异的试次数，与前六列有交叉。未比较的求解器内部状态仍可能不同。')
    print()
    print('## 末次接触行的核对')
    print()
    print('|遍次|批次|接触数|换位行数|相邻同键数|核对字段数|')
    print('|---|---|---:|---:|---:|---:|')
    for rep in '12':
        a=r['r'+rep]['audits']
        assert len(a)==2
        for i,u in enumerate(a):
            assert 0<=u['same_key']<u['n'] and 0<=u['moved']<=u['n']
            print(f"|{rep}|{i+1}|{u['n']:,}|{u['moved']:,}|{u['same_key']:,}|{len(u['columns'])}|")
    print()
    print('每批只在最后一次调用检查排序前后字段能否整行还原。相同排序键可能保持了不同的输入顺序。这里既不验证每个子步，也不保证不同进程在筛选前就有相同的接触。未改摩擦、原评测分数、策略或训练，仅作短测，不据此判断显著性或实物准确性。')
    print()
    print('复核见 rank120pilot.json、solve120pilot.json、sort_contacts.py、rank_probe.py、rank_review.py、rank_note.py。')


if __name__=='__main__':
    report(Path(sys.argv[1]))
