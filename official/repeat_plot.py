"""Plot counts against the same 396 old failures; no pooling with the fresh trials."""
from pathlib import Path
import sys,json
from matplotlib.patches import Rectangle
from case_cut_plot import plt,font,INK,SLATE,GEAR,BAD
from ease_note import NAMES


def plot(dest):
    d=json.loads(Path(__file__).with_name('repeat120formal.json').read_bytes())
    p=d['rows']
    total=p['fail']['n']
    assert total==396
    col=('#147c70','#cc8b21','#b94841')
    fig=plt.figure(figsize=(12.6,6.25),facecolor='white')
    def text(x,y,t,size=11,c=INK,b=False,ha='left'):
        fig.text(x,y,t,ha=ha,va='center',color=c,fontproperties=font(size,b))
    def rect(x,y,w,h,c):
        fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,ec='none',fc=c))
    text(.037,.924,'原来失败的 396 次，换一份噪声各跑两遍',19,INK,True)
    text(.037,.84,'同一起点、同一仿真道、同一个十万轮模型。两遍共用同一份新噪声。每段长度表示原来失败的试次数。',11.8,SLATE)
    countx=[.721,.831,.943]
    text(.037,.729,'旧结局',11.2,INK,True)
    text(.207,.729,'次数',11.2,INK,True,'right')
    for i,k in enumerate(['两次都成','一成一败','两次都败']):
        text(countx[i],.729,k,11.2,col[i],True,'right')
    keys=[('fail','合计'),*((f'f{i}',NAMES[i]) for i in [5,1,2,3,4])]
    for j,(k,s) in enumerate(keys):
        v=p[k]
        assert sum(v['out'])==v['n']
        y=.642-.082*j
        if not j:
            rect(.023,y-.035,.948,.071,'#f2f5f7')
        text(.037,y,s,12.5 if not j else 11.8,INK,j==0)
        text(.207,y,str(v['n']),12.2,INK,j==0,'right')
        x=.238
        for i,n in enumerate(v['out']):
            w=.381*n/total
            rect(x,y-.014,w,.028,col[i])
            x+=w
            text(countx[i],y,str(n),12.3,col[i] if n else SLATE,j==0,'right')
    text(.037,.136,'两次都失败的试次，失败原因可能变化。不同原因按原评测终止时的第一优先级归类，分组之间没有重复计算。',10.9,SLATE)
    text(.037,.068,'重试成功说明这个起点有解。是否存在不合理的初始接触或仿真问题，仍要逐例检查。',10.9,SLATE)
    fig.savefig(dest,dpi=124,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot(sys.argv[1])
