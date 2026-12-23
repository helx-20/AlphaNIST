"""Plot measured checkpoints only. The 54k reference in the rolling run stays at 54k."""
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter,MaxNLocator
from matplotlib.lines import Line2D

from fixed_five import SEEDS,STAMP,TASKS


FILES={'panel':'startSeries56.json','entropy':'entropyPaired60.json','rolling':'rollingPaired61.json'}
INK='#102F42'
SLATE='#446071'
TEAL='#007272'
GOLD='#B45512'
PURPLE='#814A90'
FIELDS=('clean','by100','safety','timeout')
NAMES={'clean':'干净成功率（%）','by100':'100 步内干净成功（局）',
       'safety':'安全失败（局）','timeout':'纯超时（局）'}
STYLE={'plain':(SLATE,'o','-'),'fixed':(PURPLE,'s','--'),'fresh':(TEAL,'D','-'),'adaptive':(GOLD,'^','-'),
       'bonus':(TEAL,'D','-'),'rolling':(TEAL,'o','-'),'weaklong':(GOLD,'D','none')}


def read(study,d):
    assert d['manifest']==STAMP and tuple(d['tasks'])==TASKS and tuple(d['banks'])==SEEDS
    assert d['trials']==102400
    points={}
    for key,item in d['counts'].items():
        row={}
        for f in FIELDS:
            if study=='panel':
                assert len(item[f])==5 and all(type(i) is int and i>=0 for i in item[f])
                row[f]=sum(item[f])
            else:
                assert type(item[f]) is int and item[f]>=0
                row[f]=item[f]
        assert row['clean']+row['timeout']+row['safety']==102400
        assert row['by100']<=row['clean']
        points[key]=row
    if study=='panel':
        ages=[53,54,55,57,59]
        labels={'plain':'普通 PPO','fixed':'冻结分类器分裂','fresh':'更新分类器分裂','adaptive':'官方自适应 PPO'}
        parent=dict(plain='plain54',fixed='split54',fresh='split54',adaptive='adaptive54')
        layout={k:['base53',parent[k],*[k+str(j) for j in ages[2:]]] for k in labels}
        assert layout==d['order']
        for seq in layout.values():
            for a,b in zip(seq,seq[1:]):
                z=d['clean_changes'][b+'_minus_'+a]
                assert z['net']==points[b]['clean']-points[a]['clean']
        heading='四条训练路径的成功率、完成速度和失败原因'
        note='普通组与两种分裂组关熵，官方组开熵。两种分裂组共用 54,000 轮起点，55,000 轮后才使用不同的分类器。'
        foot='图中只连接实测点。56,000 轮和 58,000 轮缺少四组完整的五库结果。每条曲线仅来自一次训练。'
    else:
        ages=list(range(54,60))
        assert d['experiment']==study
        for p in d['pairs'].values():
            for f in FIELDS:
                assert points[p['candidate']][f]-points[p['reference']][f]==p['outcomes'][f]['net']
        if study=='entropy':
            labels={'plain':'关熵','bonus':'开熵，系数 0.006'}
            layout={k:['ordinary',*[k+str(i) for i in ages[1:]]] for k in labels}
            heading='从相同的普通 PPO 起点恢复熵奖励'
            note='同一份 54,000 轮策略和优化器，使用相同的起始槽与训练种子。两条训练只改变熵系数。'
            foot='两组使用各自学到的动作标准差。共同起点只测一次，关熵对照复用已有训练。每条曲线仅来自一次训练。'
        else:
            assert study=='rolling'
            labels={'rolling':'开熵并更新风险分档','weaklong':'短训参照，仅 54,000 轮'}
            layout={'rolling':['rolling'+str(i) for i in ages],'weaklong':['weaklong']}
            heading='开熵并更新开局风险后的五库表现'
            note='55,000、57,000 轮结束后更新分类器，用新分档调整之后的开局。两次更新前后策略训练连续。'
            foot='短训参照是登记时同机第一名。两种方法的熵系数与先验来源均不同，无法单独归因。每条曲线仅来自一次训练。'
    assert set(points)=={v for names in layout.values() for v in names}|({'ordinary'} if study=='rolling' else set())
    return ages,[(k,labels[k],[(i,points[v]) for i,v in zip(ages[:len(q)],q,strict=True)])
                 for k,q in layout.items()],heading,note,foot


def plot(study,data,dest):
    ages,lines,heading,note,foot=read(study,data)
    mpl.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False})
    fig,axs=plt.subplots(2,2,figsize=(12.6,8))
    fig.subplots_adjust(left=.088,right=.950,bottom=.149,top=.735,wspace=.27,hspace=.51)
    def text(x,y,label,size,color=INK,weight='normal'):
        fig.text(x,y,label,ha='left',va='center',color=color,fontsize=size,weight=weight)
    text(.045,.942,heading,20,weight='bold')
    text(.046,.887,note,11,SLATE)
    keys=[]
    for key,label,_ in lines:
        color,mark,dash=STYLE[key]
        keys.append(Line2D([],[],label=label,color=color,marker=mark,lw=2,ms=6,ls=dash))
    fig.legend(handles=keys,ncol=len(keys),loc='center left',bbox_to_anchor=(.037,.826),frameon=False,
               fontsize=11,labelcolor=INK,columnspacing=2.6)
    for ax,field in zip(axs.flat,FIELDS,strict=True):
        ax.set_title(NAMES[field],loc='left',fontsize=12.6,pad=11,color=INK,weight='bold')
        ax.spines[:].set_visible(False)
        ax.grid(axis='y',color='#DBE3E8',linewidth=.8)
        ax.tick_params(axis='both',length=0,pad=6,colors=SLATE,labelsize=10)
        ax.set_xlim(ages[0]-.25,ages[-1]+.27)
        ax.set_xticks(ages,[f'{x},000' for x in ages])
        values=[]
        for key,_,pts in lines:
            x=[j for j,v in pts]
            y=[v[field]/1024 if field=='clean' else v[field] for j,v in pts]
            values.extend(y)
            color,marker,dash=STYLE[key]
            ax.plot(x,y,color=color,marker=marker,linestyle=dash,lw=2.15,
                    ms=6.3 if key=='weaklong' else 5.45,mec='white',mew=.7,zorder=3)
        gap=max(max(values)-min(values),.12 if field=='clean' else 40)
        top=min(100 if field=='clean' else 102400,max(values)+gap*.13)
        low=max(0,min(values)-gap*.13)
        ax.set_ylim(low,top)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5,integer=field!='clean',min_n_ticks=3))
        ax.yaxis.set_major_formatter(FuncFormatter(
            (lambda y,i:f'{y:.2f}') if field=='clean' else (lambda y,i:f'{y:,.0f}')))
    text(.046,.072,'横轴为训练轮次。每个模型在固定五库评测 102,400 局，五任务等权。三类结局互斥，百步内成功计入干净成功。',10,SLATE)
    text(.046,.035,foot,10,SLATE)
    fig.savefig(dest,dpi=140,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    study=sys.argv[1]
    data=json.loads(Path(__file__).with_name(FILES[study]).read_bytes())
    plot(study,data,Path(sys.argv[2]))
