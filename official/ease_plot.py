"""Paired recovery versus new loss for a first-command diagnostic."""
from pathlib import Path
import sys,json
from matplotlib.patches import Rectangle
from case_cut_plot import plt,font,INK,SLATE
from ease_note import number,TASKS


def plot(dest):
    p=json.loads(Path(__file__).with_name('ease120formal.json').read_bytes())['panels']
    fig=plt.figure(figsize=(12.8,6.7),facecolor='white')
    col=('#b44137','#107565')
    def text(x,y,t,size=11,c=INK,b=False,ha='left'):
        fig.text(x,y,t,ha=ha,va='center',color=c,fontproperties=font(size,b))
    def rect(x,y,w,h,c):
        fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,ec='none',fc=c))
    text(.038,.932,'只把首步臂关节指令减半，哪些任务多装好了',18.8,INK,True)
    text(.038,.855,'每个起点用相同噪声配对。红色表示原来能装好、改变后失败，绿色表示原来失败、改变后装好。',11.7,SLATE)
    entries=[('all','五库合计'),('seen','先前挑出的 20 个初态'),('unseen','其余初态'),*((f't{i}',n) for i,n in enumerate(TASKS))]
    top=max(p['all']['gained'],p['all']['lost'],1)
    text(.038,.758,'分组',11.3,INK,True)
    text(.286,.758,'丢失',11.3,col[0],True,'right')
    text(.533,.758,'0',11.3,SLATE,True,'center')
    text(.783,.758,'挽回',11.3,col[1],True)
    text(.949,.758,'净成功',11.3,INK,True,'right')
    for j,(k,t) in enumerate(entries):
        y=.685-.062*j-(.019 if j>=3 else 0)
        v=p[k]
        x,z=v['lost'],v['gained']
        assert z-x==v['delta']
        if j==0:
            rect(.024,y-.028,.946,.056,'#f1f5f8')
        text(.038,y,t,11.6,INK,j==0)
        text(.286,y,number(x),11.7,col[0],j==0,'right')
        text(.783,y,number(z),11.7,col[1],j==0)
        text(.949,y,f'{z-x:+g}',11.7,INK,True,'right')
        rect(.5323,y-.031,.0014,.062,'#b3bcc2')
        rect(.5323-.214*x/top,y-.013,.214*x/top,.026,col[0])
        rect(.5337,y-.013,.214*z/top,.026,col[1])
    rect(.038,.520,.91,.0016,'#e3eaed')
    text(.038,.133,'五库合计 102,400 次。中间两行按旧记录分组，下方按任务分组，分别都能加回合计。',11,SLATE)
    text(.038,.067,'数量取两次原样对照的均值，允许半次。第二步起都由原模型操作，统计最终成败。',11,SLATE)
    fig.savefig(dest,dpi=123,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot(sys.argv[1])
