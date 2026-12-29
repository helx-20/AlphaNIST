"""Observed terminations and pre-action pose, not a causal classification."""
from pathlib import Path
import sys,json
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle
import numpy as np

COLOR='#152f41'
SOFT='#456276'
RULE='#d7e4e8'
REG='/usr/share/fonts/opentype/noto/NotoSansCJK-'
BOLD=fm.FontProperties(fname=REG+'Bold.ttc')
PLAIN=fm.FontProperties(fname=REG+'Regular.ttc')
NAMES=('大齿轮','16 毫米销','12 毫米销','8 毫米圆杆','RJ45','合计')
TONES=('#155575','#d5773a','#6f669b')
ALIGN=('#10766a','#c7880a','#a24157','#704785')


def chart(d,output):
    f=plt.figure(figsize=(13,7.35))
    def text(x,y,s,n=11,color=COLOR,bold=False,ha='left'):
        f.text(x,y,str(s),fontproperties=BOLD if bold else PLAIN,fontsize=n,va='center',ha=ha,color=color)
    def box(x,y,w,h,c):
        f.add_artist(Rectangle((x,y),w,h,linewidth=0,facecolor=c,transform=f.transFigure))
    def rule(y):
        box(.04,y,.92,.00165,RULE)
    counts=np.array([d[k]['total']['tasks']+[d[k]['total']['n']] for k in ('force','outside','timeout')]).T
    pre=np.array([v['pre'] for v in [*d['force']['by_task'],d['force']['total']]])
    assert np.array_equal(counts[:,0],pre.sum(1)) and counts[-1].sum()==d['total']['n']
    text(.04,.932,f'补录的 {counts[-1].sum()} 次失败中，有 {counts[-1,0]} 次是工件间接触力超限',21,bold=True)
    text(.04,.868,'第 92,000 轮  ·  后段启用重开  ·  六成推理噪声  ·  五个任务各 20,480 次试验',11,SOFT)
    rule(.822)
    text(.04,.771,'失败的终止条件',14,bold=True)
    text(.526,.771,'超力前一帧，工件对准了吗？',14,bold=True)
    text(.04,.707,'任务',10,SOFT)
    for x,lab,c in zip((.218,.288,.358,.442),('超力','越界','超时','合计'),(*TONES,COLOR)):
        text(x,.707,lab,10.5,c,True,'right')
    for x,lab,c in zip((.602,.704,.814,.937),('两项达标','仅横向偏','仅倾角偏','两项都偏'),ALIGN):
        text(x,.707,lab,10.4,c,True,'center')
    rule(.675)
    for i,lab in enumerate(NAMES):
        y=.629-i*.070-(.022 if i==5 else 0)
        if i==5:
            rule(y+.048)
            box(.04,y-.032,.92,.065,'#f2f7f8')
        text(.045,y,lab,11,COLOR,i==5)
        for x,v,c in zip((.218,.288,.358,.442),[*counts[i],counts[i].sum()],(*TONES,COLOR)):
            text(x,y,v,12,c,True,'right')
        for x,v,c in zip((.602,.704,.814,.937),pre[i],ALIGN):
            w=.076
            box(x-w/2,y-.023,w,.008,'#e3eaed')
            box(x-w/2,y-.023,w*v/max(1,counts[i,0]),.008,c)
            text(x,y+.006,v,11.7,c,True,'center')
    rule(.209)
    m=np.array(d['force']['total']['pre_end'])
    text(.04,.16,f'超力前两项达标 {m[0].sum()} 次，其中 {m[0,0]} 次超力时仍达标，{m[0,1:].sum()} 次到超力这一步才偏离。单步内先后顺序未知。',11.5,bold=True)
    text(.04,.102,'对准要求横向距离 < 2.5 毫米、两轴倾角绝对值之和 < 1.43°。右表短线按该行超力次数归一，第一步以前取起始姿态。',10.2,SOFT)
    text(.04,.054,'接触力超过 50 牛即判安全失败。越界和超时不计入右表。以上是仿真中的状态记录，不能单凭姿态推断超力原因。',10.2,SOFT)
    f.savefig(output,dpi=130,facecolor='white',metadata={'Software':'AlphaNIST'})
    plt.close(f)


if __name__=='__main__':
    chart(json.loads(Path('poseFeatures104.json').read_bytes()),Path(sys.argv[1]))
