"""Exercise the group 8–17 report path with earlier, already public fixtures."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from trials_index import read,ROOT,family_replication
from trials_plot import checked


def save(root,key,data):
    (root/(key+'.json')).write_text(json.dumps(data))
    return read(root,key)[1]


def test(root):
    assert family_replication(root,set())==([], '')
    a,_=read(ROOT,'confirmMemory53')
    b,_=read(ROOT,'confirmRepeat53')
    p=b['plan']
    dev=save(root,'priorStudy',dict(nomination=None))
    src=save(root,'bandStudy',dict(nomination='long'))
    a['plan'].update(wave=9,screen=src)
    h=save(root,'confirmBand53',a)
    prior=[dict(wave=w,lock=str(w)) for w in (3,4,2,5,6,30,7)]
    prior.append(dict(wave=9,lock=a['lock']))
    completed=[dict(wave=8,development=dev,development_file='priorStudy.json',
                    passed=False,method=None),
               dict(wave=9,development=src,development_file='bandStudy.json',
                    passed=True,method='long',file='confirmBand53.json',sha=h,
                    net=a['result']['net_success'],lock=a['lock'],
                    interval=a['result']['contrasts']['pooled']['macro']['interval'])]
    p.update(wave=31,first_seeds=[190,192],evaluation_seeds=[2481000+100*i for i in range(4)],
             repeat_of=9,prior=prior,screen=h,primary_lock=a['lock'],completed=completed,
             counts=dict(screened=2,tested=1,passed=1,among_possible=10))
    for k,v in b['training'].items():
        for j,r in enumerate(v['ranks']):
            r['seed']=p['first_seeds'][int(k[1])-1]+j
    for r,x in zip(b['evaluations'],p['evaluation_seeds'],strict=True):
        r['seed']=x
    b['lock']=save(root,'choiceWave31',p)
    rows,remark=family_replication(root,set())
    assert '等待新种子' in rows[-2] and not remark
    save(root,'confirmSecond53',b)
    rows,remark=family_replication(root,set())
    assert '追加复现未通过' in remark and '已完成 2 组筛选，1 次独立复核' in rows[2]
    assert checked(b).label=='第 9 组原样复现'
    for f in ['priorStudy','confirmBand53','bandStudy','confirmSecond53','choiceWave31']:
        path=root/(f+'.json')
        raw=path.read_bytes()
        x=json.loads(raw)
        if f=='choiceWave31':
            x['counts']['tested']+=1
        elif f=='confirmSecond53':
            x['host']['training']['c1']['code']='f'*40
        else:
            x['extra']=1
        save(root,f,x)
        try:
            family_replication(root,set())
        except AssertionError:
            pass
        else:
            raise AssertionError('accepted mismatch in '+f)
        path.write_bytes(raw)


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        test(Path(tmp))
    print('FAMILY_INDEX_OK')
