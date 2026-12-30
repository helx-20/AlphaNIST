"""Open-loop replay. Show censored records and final verdicts separately."""
import json,sys
from pathlib import Path
import numpy as np
from case_cut_plot import plt,font,INK,SLATE,GEAR,HAND,BASE,BAD,SOFT
from tape_note import observed


def plot(dest):
    z=json.loads(Path(__file__).with_name('tape120formal.json').read_bytes())['panels']
    name=['原道第一次','任务内换道','原道第二次']
    labels=['第 1 步','第 2–8 步','第 9–32 步','第 33–375 步']
    fig=plt.figure(figsize=(12.9,6.68),facecolor='white')
    def note(x,y,txt,sz=11,c=INK,w=False,ha='left'):
        fig.text(x,y,txt,va='center',fontproperties=font(sz,w),color=c,ha=ha)
    note(.04,.932,'补录中失败的 410 次，按记录原样执行，会得到同一结果吗？',19,INK,True)
    note(.04,.853,'用当时的动作重新执行，不随新状态纠正。记录用完尚未结束的试次单列。',11.9,SLATE)
    note(.04,.747,'补录失败的 410 次分别重放三次',12.6,INK,True)
    ax=fig.add_axes([.13,.283,.329,.385])
    rec=[]
    for i in range(1,4):
        a,b,c,d=observed(z['source'],i)
        rec.append([a,b-a,c,d])
    left=np.zeros(3)
    for j,(col,txt) in enumerate([(INK,'步号标志相同'),(BAD,'仍败但有变化'),(GEAR,'转成功'),('#D8DFE7','未结束')]):
        y=np.array(rec)[:,j]
        ax.barh(range(3),y,left=left,height=.57,color=col)
        for k,x in enumerate(y):
            if x>=27:
                ax.text(left[k]+x/2,k,str(x),color='white' if j<3 else INK,fontproperties=font(11.1,True),ha='center',va='center')
        left+=y
        note(.04+(j%2)*.204,.205-(j//2)*.059,'■ '+txt,10.8,col if j<3 else SLATE,True)
    for i,txt in enumerate(name):
        ax.text(-10,i,txt,va='center',ha='right',color=SLATE,fontproperties=font(10.5))
    ax.set(ylim=(2.52,-.52),xlim=(0,410))
    ax.axis('off')
    note(.535,.747,'按补录失败时点，原道第一次完全复现的比例',12.5,INK,True)
    ax=fig.add_axes([.641,.238,.224,.438])
    for i,(s,tag) in enumerate(zip(labels,['age1','age8','age32','age375'])):
        hits=z[tag]['01']['eq']
        n=z[tag]['n']
        assert n>0 and 0<=hits<=n
        ax.barh(i,1,height=.36,color='#E8EDF2')
        ax.barh(i,hits/n,height=.36,color=HAND)
        ax.text(-.04,i,s,va='center',ha='right',color=SLATE,fontproperties=font(10.7))
        ax.text(1.04,i,f'{hits}/{n}',va='center',ha='left',color=INK,fontproperties=font(11.5,True))
    ax.set(ylim=(3.51,-.51),xlim=(0,1))
    ax.axis('off')
    note(.535,.164,'完全复现要求第一次终止的步号和所有安全、成功、超时标志都相同。',10.4,SLATE)
    note(.04,.048,'补录保存了动作，原评测未保存动作。两批失败有 177 次重合。不能把开环重放的结果当作模型的新成绩。',10.4,SLATE)
    fig.savefig(dest,dpi=123,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot(sys.argv[1])
