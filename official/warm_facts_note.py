"""Report measured standard deviation trajectories independently of success statistics."""
from pathlib import Path
import sys,json,hashlib

def row(*args):
    print('| '+' | '.join(map(str,args))+' |')
def head(*args):
    print()
    row(*args)
    row('---',*(['---:']*(len(args)-1)))

root=Path(sys.argv[1])
def read(f):
    return json.loads((root/(f+'.json')).read_bytes())
meta=read('policyMeta1000135')
current=read('policyWarm1000135')
track=read('policyTrace135')
legacy=read('policyOld135')['series']
assert hashlib.sha256((root/'policyMeta1000135.json').read_bytes()).hexdigest()==current['receipt']
assert legacy[0]['sha']==track['gsx']['parent']==track['bx']['parent']
assert legacy[0]['sd']==track['gsx']['start']==track['bx']['start']
names={'by':'常规','gsy':'梯度分配','bx':'常规','gsx':'梯度分配'}
mapping=[('q92stepwise92','by','gsy'),('b116bendw113','bx','gsx')]
for label,b,r in mapping:
    page=current['panels'][label]
    for k in (b,r):
        s=track[k]
        assert s['parent']==page['sha']==meta[k]['parent']
        assert len(s['series'])==5 and s['start']==page['source_std']
        assert s['series'][-1]['sha']==page['arms'][k]['sha']==meta[k]['checkpoint']['sha']
        assert s['sha_launch']==meta[k]['sha_launch'] and s['version']==meta[k]['code']
        assert all(z['iteration']==s['age']+200*(i+1) for i,z in enumerate(s['series']))
        assert all(abs(y/x-ratio)<1.e-7 for x,y,ratio in zip(s['start'],s['series'][-1]['sd'],page['arms'][k]['ratio']))

print('# 同一份 11.3 万轮模型续训后，第四关节的动作噪声走向相反')
print()
print(f"同一份训练模型的第四关节标准差从 {legacy[0]['sd'][3]:.5f} 出发。按原先的优势选片方法继续 1,000 轮后降到 {legacy[5]['sd'][3]:.5f}。在修正版仿真器从头采集完整开局，常规组升到 {track['bx']['series'][-1]['sd'][3]:.5f}，按梯度分配组升到 {track['gsx']['series'][-1]['sd'][3]:.5f}。这里读的是训练参数，尚未乘测试噪声系数。")
print()
print('## 每 200 轮读回第四关节标准差')
print()
print('前两列来自 92,000 轮起点，后三列来自 113,000 轮起点。旧选片列沿用原版仿真器上原有的训练轨迹，保留中途重开和选片后重新标准化。新两组用修正版、从真实初态开局。')
head('续训轮数','9.2 万常规','9.2 万梯度分配','11.3 万旧选片','11.3 万常规','11.3 万梯度分配')
def series(k,n):
    if k=='legacy': return legacy[n]['sd'][3]
    return (track[k]['start'] if n==0 else track[k]['series'][n-1]['sd'])[3]
for i in range(6):
    row(f'{i*200:,}',*[f'{series(k,i):.5f}' for k in ['by','gsy','legacy','bx','gsx']])
print()
print('## 测试噪声相同，动作分布仍会变')
print()
print('把 9,600 个固定训练侧输入分别交给起点和续训后模型，比较前七个关节的动作均值。先逐维除以起点动作标准差，再对样本和关节取均方根。最后一列将续训模型的观测归一化统计临时换回起点值，衡量这一替换本身带来的动作均值变化。只在 CPU 副本上读数。')
head('起点','续训方式','均值变化','只换归一化统计的变化')
for label,b,r in mapping:
    for k in (b,r):
        x=current['panels'][label]['arms'][k]['changes']['uniform']
        assert x['n']==9600
        row(f"{track[k]['age']:,}",names[k],f"{x['mean_rms']:.4f}",f"{x['swap_rms']:.4f}")
print()
print('常规组也出现了第四关节标准差回升。旧轨迹和新轨迹同时改变了环境、初态来源、训练数据处理以及接续随机流。仅凭这张表无法确定回升由哪一项造成，也无法据此推算成功率。原版完整初态的续训另行记录。')
print()
print('原训练存档用 warm_legacy.py 和 warm_trace.py 读取。旧轨迹的日志分别核对了最后一个模型放行时的前缀和收尾完整记录。固定输入测量用 warm_motion.py。表中没有保存训练或测试样本。')
