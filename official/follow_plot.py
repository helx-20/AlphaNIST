"""Paired, complete-episode results, separated from the first-action search."""
import json,sys
from pathlib import Path
import numpy as np
from case_cut_plot import plt,font,INK,SLATE,GEAR,HAND,BASE,BAD,SOFT


def plot(dest):
    d=json.loads(Path(__file__).with_name('follow120formal.json').read_bytes())
    v=d['groups']['varied']
    count=np.array([v[str(i)]['counts'] for i in range(5)])
    assert np.all(count.sum(1)==1728)
    x=count[:,0]
    fig=plt.figure(figsize=(12.7,6.16),facecolor='white')
    def note(x,y,txt,sz=11,c=INK,w=False,ha='left'):
        fig.text(x,y,txt,va='center',fontproperties=font(sz,w),color=c,ha=ha)
    note(.038,.927,'只改第一步，最后能装好吗？',20,INK,True)
    note(.038,.843,'选自首步曾超力、同一起点也有过成功的 18 个初态。每个初态 96 次，第二步起都由原策略接手。',12,SLATE)
    note(.038,.737,'每种试法的 1,728 次结局',12,INK,True)
    ax=fig.add_axes([.123,.225,.395,.467])
    left=np.zeros(5)
    for col,c in [(x,GEAR),(count[:,1],BAD),(1728-x-count[:,1],HAND)]:
        ax.barh(np.arange(5),col,left=left,height=.62,color=c)
        for i,(a,b) in enumerate(zip(left,col)):
            if b>150:
                ax.text(a+b/2,i,str(b),color='white',va='center',ha='center',fontproperties=font(11.6,True))
        left+=col
    for i,txt in enumerate(['原样','九成','减半','零臂指令','原样重试']):
        ax.text(-35,i,txt,va='center',ha='right',color=INK,fontproperties=font(11))
        ax.text(1760,i,f'{x[i]/17.28:.1f}%',va='center',ha='left',color=GEAR,fontproperties=font(11,True))
    ax.set(ylim=(4.55,-.55),xlim=(0,1728))
    ax.axis('off')
    note(.123,.165,'■ 装好',11.1,GEAR,True)
    note(.219,.165,'■ 首步超力',11.1,BAD,True)
    note(.333,.165,'■ 其他失败',11.1,HAND,True)
    note(.607,.737,'同一次尝试，原样失败后有多少能装好？',12,INK,True)
    note(.607,.657,f'原样有 {1728-x[0]:,} 次失败。逐一配对，另计原先成功、',11,SLATE)
    note(.607,.603,'改变后反而失败的次数。',11,SLATE)
    for j,t in enumerate(['九成','减半','零臂指令','原样重试']):
        p=v[str(j+1)]
        y=.488-j*.092
        note(.607,y,t,11.1,INK)
        note(.747,y,f"挽回 {p['gained']}",11,GEAR,True,'center')
        note(.84,y,f"丢失 {p['lost']}",11,BAD,True,'center')
        note(.96,y,f"净 {p['gained']-p['lost']:+d}",11.2,INK,True,'right')
    note(.038,.055,'零臂指令仅把首步七个臂关节的指令置零，夹爪照旧。这些初态因失败入选，结果不能直接外推全库。',10.7,SLATE)
    fig.savefig(dest,dpi=123,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot(sys.argv[1])
