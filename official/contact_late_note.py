"""Reader for the sealed 30-comparison family. Never choose an arm using a single point."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np
from contact_late_stats import ARMS,AGES,SEED,PAIRS,effects
from reason_manifest import verify_reasons

N=102400
TIMES=(86,88,*AGES,'six')


def read(path,h=None):
    raw=path.read_bytes()
    if h is not None:
        assert sha256(raw).hexdigest()==h
    return json.loads(raw)


def inputs(folder):
    q=read(folder/'lateFull105.json')
    assert q['draws']==5000 and q['seed']==SEED and q['family']==len(q['items'])==30
    assert len(q['files'])==len(TIMES) and q['trials']==N
    rows=[]
    for a in TIMES:
        name=('flex' if a in (86,88) else 'late')+f'Point{a}.json'
        d=verify_reasons(read(folder/name,q['files'][name]))
        assert d['trials']==N and d['slots']==37530 and d['at']==(92000 if a=='six' else a*1000)
        assert d.get('scale',1)==(.6 if a=='six' else 1)
        x=np.asarray([d['counts'][k] for k in ARMS])
        assert x.shape==(4,6,5) and x.min()>=0
        np.testing.assert_array_equal(x.sum(1),np.full((4,5),N//5))
        rows.append(x)
    return q,np.stack(rows)


def value(item):
    a=item['joint']
    x=item['pp']
    if a is None:
        return f'{x:+.4f}（区间无法估计）'
    return f'{x:+.4f} [{a[0]:+.4f}, {a[1]:+.4f}]'


def report(q,rows):
    s=rows.sum(-1)
    signal=effects(np.stack([s[:,:,0],N-s[:,:,1:4].sum(2)],axis=-1)*100/N)
    assert signal.keys()==q['items'].keys()
    for k,x in signal.items():
        assert abs(x-q['items'][k]['pp'])<1e-9
    avg=s[2:6].mean(0)
    extra=avg[3]-avg[1]
    print('# 给容易超力的初态更多练习，续到 92 千轮有什么变化')
    print()
    print(f"在动态重开组里，提高超力记录的评分后，89–92 千轮平均每 102,400 次测试，成功次数变化 {extra[0]:+.2f} 次。"
          f"超力次数变化 {sum(extra[1:4]):+.2f}，其他安全失败 {extra[4]:+.2f}，纯超时 {extra[5]:+.2f}。")
    print()
    print('**'+('后四点支持加权提高成功率。' if q['sustained'] else '后四点未能确认加权提高成功率。')+
          ('同时支持超力和总失败都减少。' if q['both'] else '未确认超力和总失败同时减少。')+
          ('较早期的优势还在扩大。' if q['growing'] else '也没有证实成功率优势比早期扩大。')+'**')
    print()
    print('两张训练表都保留每个初态一份，另在每个任务内增配七倍份数。DR 和 A 按成败分歧打分，XR 和 XA 打分时把超力算三次。'
          'DR 和 XR 固定提前八步重开，A 和 XA 从四步开始，按上次重开结果在二、四、八步之间调整。'
          '四组各自继承 88 千轮模型和优化器，清空重开存档，再训练 4,000 轮。测试全部从头走。')
    print()
    print('## 五库成功率')
    print()
    print('|千轮及推理噪声|DR 固定|A 动态|XR 加权固定|XA 加权动态|动态加权成功数变化|')
    print('|---|---:|---:|---:|---:|---:|')
    for i,t in enumerate(TIMES):
        key='92 六成' if t=='six' else str(t)+' 原噪声'
        r=s[i,:,0]
        print('|'+key+'|'+''.join(f'{v*100/N:.4f}%|' for v in r)+f'{r[3]-r[1]:+d}|')
    print()
    print('## 后四点平均失败构成')
    print()
    print('|组别|超力|其他安全失败|纯超时|合计失败|成功率|')
    print('|---|---:|---:|---:|---:|---:|')
    for m,row in zip(ARMS,avg,strict=True):
        print(f'|{m}|{sum(row[1:4]):.2f}|{row[4]:.2f}|{row[5]:.2f}|{N-row[0]:.2f}|{row[0]*100/N:.4f}%|')
    print()
    print('下表只比较动态重开。每行均为加权组减未加权组，正数表示次数增加。')
    print()
    print('|任务|成功|超力|其他安全失败|纯超时|')
    print('|---|---:|---:|---:|---:|')
    for t,row in zip(('大齿轮','16 毫米销','12 毫米销','8 毫米圆杆','RJ45'),(rows[2:6,3]-rows[2:6,1]).mean(0).T,strict=True):
        assert sum(row)==0
        print(f'|{t}|{row[0]:+.2f}|{sum(row[1:4]):+.2f}|{row[4]:+.2f}|{row[5]:+.2f}|')
    print()
    print('## 同一初态配对后的差值')
    print()
    print('单位均为百分点，方括号内是 30 项同时 95% 区间。第二列比较 89–92 千轮四点均值，第三列减去 86 和 88 千轮的两点均值。最后一列单独比较 92 千轮六成噪声。交互是动态加权差减固定加权差。')
    for j,name in [('success','成功率提高'),('fewer_force','超力率下降')]:
        print()
        print('### '+name)
        print()
        print('|比较|后四点|与早期差值相比|92 千轮六成|')
        print('|---|---:|---:|---:|')
        for key in [m+'_'+n for m,n in PAIRS]+['interaction']:
            label=key.replace('_',' 减 ') if key!='interaction' else '交互'
            print('|'+label+'|'+''.join(value(q['items'][t+'_'+j+'_'+key])+'|' for t in ('late','change','six')))
    print()
    print('按库和任务分层，每层用抽中的试次作分母，层间等权。共 37,530 个初态槽，同槽所有试次、组和轮次共用重抽次数。'
          f"重抽 5,000 次，种子 {SEED}，临界倍数 {q['critical']:.5f}。仅反映测试初态抽样变化，不涵盖重新训练的波动。"
          '设计时已见过未加权组和加权组的早期结果。')
    print()
    print('有单点达到 99.9%，需另取独立初态确认。' if np.min(N-s[:,:,0])<=102 else '所有测试点均未达到 99.9%。')
    print()
    print('[事前方案](CONTACT_LATE_CN.md) · [早期两点](CONTACT_ADAPT_RESULT_CN.md) · [统计明细](lateFull105.json)')


if __name__=='__main__':
    report(*inputs(Path(sys.argv[1])))
