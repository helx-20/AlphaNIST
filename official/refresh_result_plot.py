"""Policy endpoint comparison on the five fixed evaluation banks."""
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter,MaxNLocator

from fixed_five import TASKS,SEEDS,STAMP,verify
from state_risk import digest


INK='#162E40'
MUTED='#465F72'
RULE='#D4DFE6'
BLUE='#006975'
ORANGE='#AC512E'
NAMES=('大齿轮','16 毫米销','12 毫米销','8 毫米圆销','RJ45')


def check(data,report):
    verify(report)
    assert data['manifest']==STAMP and tuple(data['tasks'])==TASKS and tuple(data['banks'])==SEEDS
    assert data['trials']==102400 and report['order']==['plain59','fixed59','fresh59']
    assert report['wave']==59000 and report['machine']=='original'
    key=data['primary']
    assert key=='fresh59_minus_fixed59'
    pair=data['pairs'][key]
    assert pair['reference']=='fixed59' and pair['candidate']=='fresh59'
    stats=pair['outcomes']
    for m,v in data['totals'].items():
        assert v['clean']==report['totals'][m]['success']
        assert v['clean']+v['safety']+v['timeout']==102400
    rows=[]
    for j,(k,label) in enumerate(zip(('macro',*TASKS),('五任务平均',*NAMES),strict=True)):
        c=stats['clean'][k]
        assert c==report['vs_fixed']['fresh59'][k]
        def count(v):
            return v['by_task'][j-1] if j else v['net']
        def total(m):
            r=report['totals'][m]
            return r['by_task'][j-1] if j else r['success']
        n=20480 if j else 102400
        clean,unsafe,late=[count(stats[m]) for m in ('clean','safety','timeout')]
        left,right=total('fixed59'),total('fresh59')
        assert right-left==clean and clean+unsafe+late==0
        assert abs(c['pp']-100*clean/n)<1.e-10
        rows.append(dict(label=label,left=100*left/n,right=100*right/n,net=clean,
                         safety=unsafe,timeout=late,pp=c['pp'],bounds=c['interval']))
    for k in ('net','safety','timeout'):
        assert sum(a[k] for a in rows[1:])==rows[0][k]
    return rows


def sign(x):
    return f'{x:+,d}' if x else '0'


def plot(d,report,dest):
    rows=check(d,report)
    mpl.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,'font.size':11,
                         'text.color':INK,'xtick.color':MUTED})
    fig=plt.figure(figsize=(14,6.4),facecolor='white')
    put=fig.text
    def rule(y):
        fig.add_artist(Line2D([.043,.956],[y,y],color=RULE,linewidth=1,transform=fig.transFigure))
    put(.043,.903,'更新风险分类器后，策略成功率有何变化？',size=20,weight='bold')
    ts=d['totals']
    bars='      '.join(f"{s} {ts[m]['clean']/1024:.3f}%" for s,m in
                      [('普通 PPO','plain59'),('冻结分类器','fixed59'),('更新分类器','fresh59')])
    put(.044,.831,'59,000 次更新后     '+bars,size=12,color=MUTED)
    xs=[.044,.202,.298,.480,.743,.850,.950]
    for j,label in enumerate(('任务','冻结版','更新版','成功率差和配对 95% 区间（百分点）','成功差','安全失败差','纯超时差')):
        put(xs[j],.729,label,ha='left' if not j else 'center' if j==3 else 'right',
            size=11,color=MUTED,weight='bold')
    rule(.696)
    rule(.616)
    ax=fig.add_axes([.343,.212,.274,.48])
    edge=max(max(abs(z) for z in row['bounds']) for row in rows)
    edge=max(edge,.005)*1.10
    ax.set(xlim=(-edge,edge),ylim=(-.5,5.5),yticks=[])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(6,steps=[1,2,2.5,5,10],symmetric=True))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p:'0' if abs(x)<1.e-9 else f'{x:+.2f}'))
    ax.grid(axis='x',color=RULE,linewidth=.7)
    ax.axvline(0,color='#8194A4',linewidth=1.25)
    ax.tick_params(axis='x',length=0,pad=6,labelsize=10)
    for j,r in enumerate(rows):
        y=5-j
        yy=.652-.08*j
        w='bold' if j==0 else 'normal'
        c=BLUE if r['pp']>=0 else ORANGE
        for col,text in enumerate((r['label'],f"{r['left']:.3f}%",f"{r['right']:.3f}%",None,
                                   sign(r['net']),sign(r['safety']),sign(r['timeout']))):
            if text is not None:
                put(xs[col],yy,text,size=12,weight=w,ha='right' if col else 'left',
                    va='center',color=c if col==4 else INK)
        lo,hi=r['bounds']
        ax.plot([lo,hi],[y,y],color=c,lw=2.8 if j==0 else 1.7,solid_capstyle='round')
        ax.plot(r['pp'],y,'D' if j==0 else 'o',color=c,markersize=8 if j==0 else 6)
    put(.044,.103,'所有差值均为更新版减冻结版。右侧三列单位为局。每项任务 20,480 局，首行列出五任务等权成功率和总局数差。',size=10.7,color=MUTED)
    put(.044,.049,'每种配置各训练一次，沿用相同五库。按初态槽配对重抽 5,000 次得到区间，区间没有计入训练波动。',size=10.7,color=MUTED)
    fig.savefig(dest,dpi=145)
    plt.close(fig)


if __name__=='__main__':
    assert len(sys.argv)==2
    p=Path('refreshFive59000.json')
    data=json.loads(Path('refreshEndpoint54.json').read_bytes())
    assert data['evaluation']==digest(p)
    plot(data,json.loads(p.read_bytes()),Path(sys.argv[1]))
