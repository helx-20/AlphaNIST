"""Link historical verdicts to repeated time-outs, without borrowing motion from other runs."""
from pathlib import Path
from collections import Counter
import hashlib,json,sys

PINS={'caseCount119.json':'fe5153ee76abb24d9102a4d85d96bc18a26aac6f9d26b86f34ee5f03fc090f4f',
      'releasePath120.json':'27fe5444be787a818f1847d1252972080f5b19b59442bd25893ad68bc4594962',
      'persistent120x104.json':'2e10d8b4cc0527476f8793b9e1e7326c66d7ce6a8852db28d76c7dce0bad5a79',
      'timeout120.json':'af748a738a93adeec1f6c34bfa780daf7d9890b6cb71b62b32753f8ed2bad75b'}
TASKS=('大齿轮','16 毫米销','12 毫米销','圆杆','接头')
NAMES=('原噪声序列补录','换一份噪声','重复这份新噪声')


def main(root):
    def read(name):
        b=(root/name).read_bytes()
        assert hashlib.sha256(b).hexdigest()==PINS[name]
        return json.loads(b)
    y=read('timeout120.json')
    assert hashlib.sha256((root/'timeout_audit.py').read_bytes()).hexdigest()==y['source']['pipeline']
    t=[v for v in y['rows'] if v['old']==4]
    orig={v['number']:v for v in read('caseCount119.json')['detail'] if v['code']==4}
    assert len(orig)==len(t)==47 and set(orig)=={v['number'] for v in t}
    assert {v['initial']for v in t}=={v['anon']for v in orig.values()}
    for v in t:
        u=orig[v['number']]
        a=v['runs'][0]
        assert (v['initial'],v['task'],v['tag'],a['code'],a['step'])==(u['anon'],u['task'],u['tag'],u['replay'],u['step'])
    assert len(set(v['initial']for v in t))==35
    assert Counter(v['witness']for v in orig.values())=={0:29,1:13,2:4,3:1}
    states=Counter(tuple(a['code'] for a in v['runs'])for v in t)
    fixed=[v for v in t if all(a['code']==4 for a in v['runs'])]
    ids=sorted(set(v['initial']for v in fixed))
    assert ids==[66,123,200,263,301,310]
    assert states[0,0,0]==18 and states[4,4,4]==len(fixed)==14
    prev={v['id']:v for v in read('persistent120x104.json')['rows']}
    rel={v['case']:v for v in read('releasePath120.json')['records'] if v['old']==4}
    assert set(rel)=={v['number']for v in fixed if v['initial'] in (123,301)}
    assert all(prev[v['number']]['code']==[4]*3 and prev[v['number']]['initial']==v['initial'] for v in fixed)
    mask=lambda a,n=100,r=1,d=10:a[str(n)]['motion']<=r and a[str(n)]['min']>d
    print('# 47 次超时里，多少是还差一点就能装好')
    print()
    print('十万轮动态重开组用六成推理噪声测了 102,400 局。396 次失败中有 **47 次纯超时，涉及 35 个初态**。按原试次补录，24 次仍超时，22 次成功，1 次越界。仍超时的 24 条轨迹里，没有一条曾经同时接近全部三项装配要求。最接近的一条也至少有一项达到门槛的 8.38 倍。')
    print()
    print('其中 10 条在最后 4 秒里，工件根坐标始终离最终位置不超过 1 毫米，手与抓取点的距离始终大于 10 毫米。这些轨迹值得先看是否能抓到或重新抓回工件。单纯多给时间能否改善，需要另行验证。')
    print()
    print('## 同一试次再跑，超时名单会变')
    print()
    print('|补录方式|原 47 次转成功|仍超时|其他失败|原成功转超时|全库超时|')
    print('|---|---:|---:|---:|---:|---:|')
    for label,c in zip(NAMES,y['counts'],strict=True):
        assert len(c)==5 and sum(sum(row)for row in c)==102400 and sum(c[4])==47
        print(f'|{label}|{c[4][0]}|{c[4][4]}|{sum(c[4][1:4])}|{c[0][4]}|{sum(row[4]for row in c)}|')
    print()
    print('三次补录都成功的有 18 次，都超时的有 14 次。两遍新噪声用的是同一份随机数，不能视作两次独立抽样。原件只给出初态、终止步和结局。以下位姿来自补录，即使步号和标志都对上，也不能证明原件里走过同一条路径。')
    print()
    print('## 工件动了多少，离目标还有多远')
    print()
    print('每步看横向距离除以 2.5 毫米、相对高度除以 1 毫米、横滚与俯仰绝对值之和除以 0.025 弧度，取三者最大值，再从 375 步中取最小值。相对高度保留正负。三项需在同一步都小于 1。倍数用于对照容差，不能直接解释为还需走多少步。')
    print()
    print('|只取原超时又超时|条数|最接近时的最小倍数|全程至少一项达 50 倍|末 1 秒小位移且手远|末 4 秒|末 8 秒|')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for j,label in enumerate(NAMES):
        a=[x['runs'][j]['motion']for x in t if x['runs'][j]['code']==4]
        bins=[sum(mask(x,n)for x in a)for n in (25,100,200)]
        assert bins[0]>=bins[1]>=bins[2]
        if j==0:assert len(a)==24 and bins[1]==10 and round(min(x['min_goal']for x in a),2)==8.38
        print(f'|{label}|{len(a)}|{min(x["min_goal"]for x in a):.2f}|{sum(x["min_goal"]>=50 for x in a)}|'+ '|'.join(map(str,bins))+'|')
    print()
    print('每个动作 0.04 秒。位移按窗口中各帧相对末帧的最大三维距离算，可排除先离开再回来的情况，不能排除转动。手远按每一帧抓取参考点到末端参考点都超过 10 毫米算，无法仅靠参考点间距判断夹指是否接触。')
    print()
    print('原序列补录里，固定 4 秒和 10 毫米，把位移上限改为 1、2、5 毫米，对应 '+ '、'.join(str(sum(mask(v['runs'][0]['motion'],100,k)for v in t if v['runs'][0]['code']==4))for k in (1,2,5))+' 条。固定 1 毫米，把手远条件改成超过 25 毫米，剩 '+str(sum(mask(v['runs'][0]['motion'],100,1,25) for v in t if v['runs'][0]['code']==4))+' 条。这些界限只供筛查。')
    print()
    print('## 三次补录都超时的六个起点')
    print()
    print('每行只含三次都超时的原试次。距离栏汇总这些试次的全部三次轨迹，单位为毫米。续训成功数用 104,000 轮同组同噪声档的原试次逐条匹配。')
    print()
    print('|起点|零件|原试次编号|首步后手距|末 4 秒手距的最小值|末 4 秒工件最大位移|末 4 秒手的最大位移|续训成功|')
    print('|---|---|---|---:|---:|---:|---:|---:|')
    def span(z):
        return f'{min(z):.1f}–{max(z):.1f}'
    for k in ids:
        rows=[v for v in fixed if v['initial']==k]
        a=[r['motion']for v in rows for r in v['runs']]
        index='、'.join(f'F{x["number"]:03d}' for x in rows)
        q=sum(prev[v['number']]['next'][2]==0 for v in rows)
        print(f'|{k}|{TASKS[rows[0]["task"]]}|{index}|{span([x["first_gap"]for x in a])}|'+
              '|'.join(span([x['100'][j]for x in a])for j in ('min','motion','arm'))+f'|{q}/{len(rows)}|')
    print()
    assert sum(prev[v['number']]['next'][2]==0 for v in fixed)==5
    print('两类表现不同。66、200、263 号首步后手还很远，需要接近工件。123、301 号的 5 次圆杆超时，首步后手距都不到 11 毫米，最后 4 秒始终超过 34 毫米。对照前面的下落记录，这两个起点要检查起初是否夹稳。310 号接头末段工件位移不到 1 毫米，续训后同次成功。')
    print()
    print('47 次里有 29 次在同一模型同档五库中就有同初态成功，另 18 次在其他模型、噪声档或既往评测中有成功。三次都超时的 14 次里，续训后 5 次成功。没有据此判定某个初态必败，也没有从评测或训练里删掉任何一例。')
    print()
    print('复算使用 timeout_audit.py 和 timeout_note.py。轨迹汇总为 timeout120.json，摘要前八位 af748a73。原件对应表为 caseCount119.json，圆杆记录为 releasePath120.json，续训对应表为 persistent120x104.json。')


if __name__=='__main__':
    main(Path(sys.argv[1]))
