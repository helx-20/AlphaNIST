"""Original positions and force ranges for the two repeated gear failures."""
from pathlib import Path
import json,sys
import numpy as np
from case_cut_plot import plt,font,INK,SLATE,HAND,GEAR,BASE,BAD,SOFT
from matplotlib.patches import Rectangle


def draw(out):
    src=Path(__file__).resolve().parent
    q=json.loads((src/'nudgeEffect120.json').read_bytes())
    order=[j for j,(a,h) in enumerate(q['shifts']) if a in ['z','save','again']]
    assert order==[0,1,6,11,16,21,26,31]
    heads=['原位','+0.25','+0.5','+1','+2','+3','+4','放回']
    fig=plt.figure(figsize=(11.7,6.35),facecolor='white')
    def note(x,y,t,k=11,c=INK,heavy=False,ha='left'):
        fig.text(x,y,t,va='center',ha=ha,fontproperties=font(k,heavy),color=c)
    note(.04,.937,'手腕上移 4 毫米后，两处齿轮都能在零臂指令下完成装配',19,INK,True)
    note(.04,.864,'每个位置分别开爪、合爪各 8 次。竖线为首步接触力范围，圆点为中位数，下方标出 24 步内成功次数。',11,SLATE)
    for j,(key,label) in enumerate([('R02','齿轮 R02'),('R06','齿轮 R06')]):
        x0=.080+.474*j
        row=[q['cases'][key]['data'][k] for k in order]
        ax=fig.add_axes([x0,.30,.41,.42])
        note(x0,.778,label,14,INK,True)
        note(x0+.405,.778,'首步接触力（牛）',10,SLATE,False,'right')
        ax.set(xlim=(-.5,7.5),ylim=(-10,353),yticks=[0,50,100,150,200,250,300,350],xticks=np.arange(8))
        ax.spines[:].set_visible(False)
        ax.set_xticklabels(heads,fontproperties=font(10))
        ax.tick_params(axis='both',length=0,pad=4,labelcolor=SLATE)
        ax.grid(axis='y',lw=.72,color=SOFT,zorder=0)
        ax.axvspan(5.52,6.48,color='#e6f6f0',lw=0,zorder=-1)
        ax.axhline(50,color=BAD,lw=1.3,ls='--')
        for i,t in enumerate(row):
            u=np.array(t['newtons'])
            assert len(u)==3 and u[0]<=u[1]<=u[2]
            col=(GEAR if u.max()<=50 else BAD if u.min()>50 else BASE)
            ax.plot([i,i],[u.min(),u.max()],lw=4,c=col,solid_capstyle='round',zorder=4)
            ax.scatter([i],[np.median(u)],s=53,c=col,edgecolor='white',linewidth=.83,zorder=5)
            left=x0+.41*i/8
            back=('#d9eee7' if t['won']==16 else '#fae8e5' if t['won']==0 else '#fff1d9')
            fig.patches.append(Rectangle((left+.001,.152),.41/8-.002,.054,transform=fig.transFigure,facecolor=back,lw=0))
            note(left+.41/16,.18,str(t['won'])+'/16',10,col,True,'center')
        note(x0+.205,.110,'起点上移量（毫米）',10,SLATE,False,'center')
    note(.04,.046,'虚线表示 50 牛超力线。固定工件和底座，只改手腕起点。每列均从存档重置，重复试次不能当作独立初态。',10.1,SLATE)
    fig.savefig(out,dpi=132,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    draw(sys.argv[1])
