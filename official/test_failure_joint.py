"""Full-schema artificial receipts. Reject reordered, unpaired or corrupted observations."""
from tempfile import TemporaryDirectory
from failure_joint import *
from failure_stats import FIELDS,CLASSES,BINARY
from test_failure_stats import fixture


def inputs(j,mode):
    law=LAWS[j]
    first=FIRST[j+1]+(810 if mode=='pilot' else 0)
    n=4 if mode=='pilot' else 288
    x=fixture(n,634+j)
    a,p,g,u,m,h=split(x)
    m[:,[5,8]]=g[:,[0,2]]
    mass=a[:,:,0].sum(1)
    z=np.zeros((2,2,3,3)).tolist()
    cr=dict(blocks=n,roots=int(mass.sum()),denominator=int(mass.sum()**2-mass@mass),
            weighted_steps=a[:,:,3].sum(0).tolist(),full=z,diagonal=z,mean=z)
    rows,records=[],[]
    for i,k in enumerate(range(first,first+n)):
        rows.append(dict(index=k,counts=a[i].tolist(),pool=p[i].tolist(),binary=g[i].tolist(),
                         uniform=u[i].tolist(),overlap=0))
        for rank in (0,1):
            tag=f'{k}-{rank}'
            records.append(dict(index=k,rank=rank,initial='i'+tag,file='s'+tag,rng='r'+tag,sha='h'+tag,
                                reference=int((mass[i]+rank)//2),new=int(m[i,4]/2),union=20))
    mirror=dict(decision=TRIAL,policy='policy',actual=ACTIVE[j+1],identifier='fz'+str(j+41),proposal_name=law,
                version=CODE[j+1],mode=mode,center={'sha':'centers'},count=n,records=records,uniform=h.tolist(),
                measure=m.tolist(),detail={'union':40*n})
    obs=dict(mode=mode,table=law,version=CODE[j+1],center='centers',policy='policy',labels=CLASSES,fields=FIELDS,
             pool_fields=['n','steps','w','w2'],uniform_fields=['step','mass','fails','squared'],columns=BINARY,
             rows=rows,cross=cr)
    return mirror,obs


def check():
    with TemporaryDirectory() as td:
        root=Path(td)
        for mode in ('pilot','formal'):
            pins=[]
            for j,law in enumerate(LAWS):
                m,f=inputs(j,mode)
                for prefix,r in [('mirror'+law+'76',m),('failure'+law+'81',f)]:
                    buf=json.dumps(r).encode()
                    (root/(prefix+mode+'.json')).write_bytes(buf)
                    pins.append(sha256(buf).hexdigest())
                    f['mirror']=pins[-1]
            d=read(root,mode,pins)
            assert (mode=='pilot')==(d['estimates'] is None)
            if mode=='formal':
                assert d['mean_square_ratio']>0.
                for k,r in d['tables'].items():
                    for j,a in enumerate(ENERGIES):
                        expected=r['moments']['classes']['success']['part'][j]
                        np.testing.assert_allclose(expected,d['estimates']['success']['rows'][k+':'+a]['value'])
            path=root/('failureslot81'+mode+'.json')
            original=path.read_bytes()
            for key in ('order','step','binary','mass','cross','version','duplicate','pair','field'):
                r=json.loads(original)
                if key=='order':r['rows'].reverse()
                if key=='step':r['rows'][0]['counts'][0][1]+=1
                if key=='binary':r['rows'][0]['binary'][1]+=.5
                if key=='mass':r['rows'][0]['uniform'][1]+=.5
                if key=='cross':r['cross']['denominator']+=1
                if key=='version':r['version']='bad'
                if key=='duplicate':r['rows'][1]=r['rows'][0]
                if key=='pair':r['mirror']=pins[0]
                if key=='field':r['fields'].reverse()
                body=json.dumps(r).encode()
                path.write_bytes(body)
                try:read(root,mode,[*pins[:3],sha256(body).hexdigest()])
                except AssertionError:continue
                raise AssertionError(key)
    print('Both stages, two laws, all 60 intervals and 18 receipt corruptions checked')


if __name__=='__main__':
    check()
