"""Forest plot for two pre-registered comparisons. Distinct cohorts keep their own intervals."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from variance_note import read,verify as check_base,ci
from hermite_note import verify as check_head

NAVY='#122B40'
MUTED='#496577'
TEAL='#006E63'
BLUE='#3E5296'
ZERO='#899EA9'
HAIR='#D7E1E6'
DATA=(('动作敏感度','action_minus_none'),('失败风险','risk_minus_none'),('预计净收益','net_minus_none'))
JOINT=(('逐步校正','control'),('校正 + 动作敏感度','combined_action'),
       ('校正 + 失败风险','combined_risk'),('校正 + 预计净收益','combined_net'))


def scope(series):
    x=np.array([[100*r[k] for k in ('lower','value','upper')] for r in series])
    assert np.isfinite(x).all() and (np.diff(x,axis=1)>=0).all()
    a,b=min(0.,x.min()),max(0.,x.max())
    pad=max(.04,.14*(b-a))
    left,right=a-pad,b+pad
    loc=MaxNLocator(nbins=4,steps=[1.,2.,2.5,4.,5.,10.])
    ticks=loc.tick_values(left,right)
    ticks=ticks[(ticks>=left)&(ticks<=right)]
    assert (ticks==0.).any()
    return left,right,ticks


def label(x):
    return ('0' if abs(x)<1.e-7 else f'{x:+g}'.replace('-','−'))+'%'


def render(dst,base,head):
    fig=plt.figure(figsize=(14.2,8.55),facecolor='white')
    path='/usr/share/fonts/opentype/noto/NotoSansCJK-'
    def put(x,y,t,size=10,color=MUTED,b=False,align='left'):
        font=FontProperties(fname=path+('Bold' if b else 'Regular')+'.ttc',size=size)
        return fig.text(x,y,t,fontproperties=font,ha=align,va='center',color=color)
    def band(x,y,w,h,c):
        fig.add_artist(Rectangle((x,y),w,h,facecolor=c,lw=0,transform=fig.transFigure,zorder=-3))
    band(.034,.886,.005,.081,TEAL)
    put(.052,.945,'等仿真步数下，策略梯度方差变了多少？',20,NAVY,True)
    put(.053,.895,'冻结 72,000 轮策略    /    每组均与同一批未校正、不分裂的参照比较    /    负值表示方差降低',11)
    put(.038,.825,'分裂依据与校正方式',11,NAVY,True)
    put(.381,.825,'原始策略梯度',12,TEAL,True,'center')
    put(.783,.825,'固定 Adam 分母缩放后',12,BLUE,True,'center')
    for name,y in [('仅分裂     ·     288 个双卡批，12 项同时 95% 区间',.765),
                   ('逐步校正及组合     ·     192 个留出双卡批，22 项同时 95% 区间',.460)]:
        band(.032,y-.024,.942,.048,'#ECF2F5')
        put(.043,y,name,10,NAVY,True)
    # Shared x scale for both metrics and cohorts. Every number is shown to the right.
    ys=[.693,.626,.559,.388,.321,.254,.187]
    rows=[(t,z,k) for z,items in [(base,DATA),(head,JOINT)] for t,k in items]
    a,b,ticks=scope([z['scales'][m][k] for _,z,k in rows for m in ('raw','adam')])
    boxes=[]
    for y,(t,_,_) in zip(ys,rows,strict=True):
        put(.043,y,t,10.4,NAVY,True)
        band(.032,y-.034,.942,.001,HAIR)
    for left,m,hue,mark in [(.193,'raw',TEAL,'o'),(.594,'adam',BLUE,'D')]:
        width=.177
        def xpos(x):
            return left+width*((x-a)/(b-a))
        for col,y0,y1 in [(slice(0,3),.531,.727),(slice(3,None),.156,.423)]:
            ax=fig.add_axes([left,y0,width,y1-y0],facecolor='none')
            ax.set_xlim(a,b)
            ax.set_ylim(y0,y1)
            ax.set_axis_off()
            for x in ticks:
                ax.axvline(x,c=ZERO if x==0 else HAIR,lw=1.25 if x==0 else .8,zorder=-1)
            for y,(_,z,k) in zip(ys[col],rows[col],strict=True):
                r=z['scales'][m][k]
                v,lo,hi=(r[x]*100 for x in ('value','lower','upper'))
                ax.plot([lo,hi],[y,y],lw=2.3,c=hue,solid_capstyle='round')
                ax.plot([lo,hi],[y,y],marker='|',ls='',ms=7,mew=1.4,c=hue)
                ax.plot(v,y,marker=mark,c=hue,mec='white',mew=1.05,ms=7.5)
                boxes.append((put(left+width+.016,y,ci(r,100.,2),9.4,NAVY),left+.378))
        for x in ticks:
            put(xpos(x),.125,label(x),8.7,MUTED,False,'center')
    put(.038,.073,'每格显示方差变化百分比及区间。两部分的参照批次不同，组合效果直接测量，不能把两部分的降幅相加。',10)
    put(.038,.037,'检验降幅过半要看原始梯度区间上端是否低于 −50%。分裂已计副本步数。冻结估计不能直接换算为续训成功率。',10)
    fig.canvas.draw()
    for item,edge in boxes:
        end=item.get_window_extent().transformed(fig.transFigure.inverted()).x1
        assert end<=edge,(item.get_text(),end,edge)
    fig.savefig(dst,dpi=144,metadata={'Software':'AlphaNIST'})
    plt.close(fig)


def run(root,dst):
    sig,base=read(root/'fv94formal.json')
    _,head=read(root/'hermite95formal.json')
    check_base(base)
    check_head(head,base,sig)
    render(dst,base['stats'],head['stats'])


if __name__=='__main__':
    run(Path(__file__).resolve().parent,Path(sys.argv[1]))
