"""Generate a verified post-68k audit from the prior working release, in its own directory."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from reach_parent import validate,EVEN_CODE,RISK_CODE,duration,preceding

TRAIN='d441cd8fc5fcfb61c705fb12057867c59b65354e'
OPEN_TRAIN='ca85061c5b88f49a4369e77dfc3857e8aa1e7bdf'
SOURCES={
    'more_state.py':'e7998580fc158ad140f2d62efd83b125e95b4e79241033b5c2851eb476294786',
    'more_transfer.py':'d1dce3d98d1a4b299d1e59580308aaaf0f09be613792c1f6ce97a09fa1d0bc47',
    'more_audit.py':'dd569f462e61a20aa7e231e0b0932d9d6109113053e0c4f98d15cc94216d8145',
    'test_more_state.py':'479be859eeb61280404f52b3a4214bdb48148ed937d52b5aba2d2cc616df5571',
    'wider_state.py':'b6704cc2830db5f5e682277487b258126a1bd8b53af53a2a6efc24cd03be36bc',
    'wider_transfer.py':'9e5067fe80a9681d064b3a52db1e29b335bda37058c7affdb9f3afcbca789f8b',
    'wider_audit.py':'48d5fc57f1e23c0da0f228d7022982087105bf8874dfb7e7869567a99e70fbf5',
    'test_wider_state.py':'2c1dc5d5eacd3213dc2e0461b124d515642620a0c64f43dafc4f26ca47252495',
    'flow_proof.py':'dacae7be2de4d833e5cae332ba15425fcfff18991b52fa45118ebcbfe1fcfa83',
    'global_audit.py':'beaec42693ad5a6c165cff781e8a874a0df7e52004e1c10ca114e18df22d91c8',
    'global_replay.py':'1be6c96b8456a9b129b48a82d7ebcdf3ea04a3331286c377d6fdcfad24d2c189',
    'pool_publish.py':'b98a0c84c2dcb703ee4e158e35da28bb5a9e38dda56187132bedd9c237b6f661',
    'grow_state.py':'e2aac595c9bd784413ed9988ec36406bcbf44d92877aa8cc516674ba9adb8648',
    'catalog_proof.py':'f68ee8af1c3e3fd560d4aca37a969a07ebf184d4db0e9f6c3d7fe33e8daaf009'}


def files(pin):
    raw=(pin/'reach.json').read_bytes()
    parent=json.loads(raw)
    cfg=validate(parent)
    m=parent['source']
    k=parent['age']//1000
    if k>68:
        assert parent['code']==(TRAIN if preceding(m,k)==5000 else OPEN_TRAIN)
    continuous=duration(m,k)==4000
    flat=m=='flatplain'
    name='wider' if flat else 'more'
    age=cfg['age']
    first=cfg['first']
    prefix=Path(__file__).resolve().parent
    result={}
    for filename,expected in SOURCES.items():
        if ('more_' in filename and flat) or ('wider_' in filename and not flat):
            continue
        if filename in ('grow_state.py','catalog_proof.py') and not flat:
            continue
        data=(prefix/filename).read_bytes()
        assert sha256(data).hexdigest()==expected,filename
        result[filename]=data.decode()

    def change(file,a,b,count=1):
        assert result[file].count(a)==count,(file,a,result[file].count(a))
        result[file]=result[file].replace(a,str(b))

    state=name+'_state.py'
    audit=name+'_audit.py'
    export=name+'_transfer.py'
    test='test_'+state
    change(state,EVEN_CODE if flat else RISK_CODE,OPEN_TRAIN if continuous else TRAIN)
    change(state,'S70U',f'S{first}U')
    change(export,"'"+name+"69'",f"'reach{k+duration(m,k)//1000}'")
    if not flat:
        change(state,'SEEDS=(70,71)',f'SEEDS=({first},{first+1})')
        change(audit,"'finishParents65.json'","'reach.json'")
        change(audit,'142f514cdca01d3271ee1d67a32085c57eccc8f361c3a692895a54365c076654',sha256(raw).hexdigest())
        change(audit,'0b3b37b37f449ea14951a8e471b75354e9b48e64e343524e4088ee60da358513',
               sha256((pin/'flow_fit.py').read_bytes()).hexdigest())
        change(audit,"Trial('growplain',70,UPDATES)",f"Trial('{m}',{first},UPDATES)")
        change(audit,'Trial(name,70,',f'Trial(name,{first},',2)
        change(audit,'454731+320000+',f"454731+{cfg['offset']}+")
        change(audit,'Rebuild the 64k snapshot and use the separate audit directory described in MORE_CN.md',
               'Use the isolated verifier and the correct training snapshot')
        change(test,"other=PARENTS['growtree' if k=='growplain' else 'growplain']",
               "other={x:'X'*len(v) for x,v in entry.items() if isinstance(v,str)}")
    else:
        change(audit,'Trial(NAME,70,',f'Trial(NAME,{first},')
    if continuous:
        # The second fit is at the very end. Only the next leg draws from this table.
        change(state,'times=[512,1024]','times=[512,1152]')
        change(state,'cutover=24 if n==PILOT else 4000','cutover=PILOT if n==PILOT else 4000')
        change('flow_proof.py','assert (p/r).max()*4/3<2.8 and right>left',
               'assert (p/r).max()*4/3<2.8\n'
               '        if j==len(edges):\n'
               '            assert summary["tick"]==edges[-1] and right==left==len(at)\n'
               '        else:\n'
               '            assert right>left')
        change(test,'512 1024','512 1152')
        change(test,'i<=24','i<=36')
        change(test,'if i in (16,32):','if i in (16,36):')
        change(test,"                if arm=='tree':","                if arm=='tree' and i<n:")
        change(test,'16000 32000','16000 36000')
        change(test,"r['entropy_on']==24 and r['entropy_off']==12","r['entropy_on']==36 and r['entropy_off']==0")
        change(test,"'POOL_UPDATE 70 25 0.0','POOL_UPDATE 70 25 0.006'","'POOL_UPDATE 70 25 0.006','POOL_UPDATE 70 25 0.0'")
        change(test,'FLOW_READY 0 1024','FLOW_READY 0 1152')
        change(test,'GROW_SCORE 1 1024','GROW_SCORE 1 512')
        change(test,'entry,5000,t//32','entry,4000,t//32',3)
        change(test,'            assert len(refits(temp,entry,4000,t//32,False))==i',
               """            if t==128000:
                require_failure(lambda:refits(temp,entry,4000,t//32,False))
                temp.extend([f"FLOW_END {j} {str(i)*64} 64000 128000" for j in range(2)])
            assert len(refits(temp,entry,4000,t//32,False))==i""")
    # Distinguish elapsed simulator ticks (still 64000 and 128000) from absolute training ages.
    ages={'64000':age,'64001':age+1,'64036':age+36,'65000':age+1000,'65001':age+1001,
          '11000':age-53000,'11036':age-53000+36,'1280020':cfg['steps'],'11272323072':cfg['count']}
    pattern=r'(?<![0-9a-f])('+'|'.join(ages)+r')(?![0-9a-f])'
    for key in (state,audit,export,test):
        def adapt(line):
            if '[64000,128000]' in line or '64000 128000' in line:
                return line
            return re.sub(pattern,lambda x:str(ages[x[0]]),line)
        result[key]=''.join(adapt(line) for line in result[key].splitlines(True))
    result[test]=re.sub(r'\b(70|71)\b',lambda x:str(first+int(x[0])-70),result[test])
    for k,s in result.items():
        ast.parse(s,filename=k)
    return {k:s.encode() for k,s in result.items()}


def build(dest,pin,create):
    data=files(pin)
    if create:
        dest.mkdir(exist_ok=False)
        for k,b in data.items():
            with (dest/k).open('xb') as f:
                f.write(b)
    assert {p.name:p.read_bytes() for p in dest.iterdir() if p.is_file()}==data
    assert not any(p.is_dir() and p.name!='__pycache__' for p in dest.iterdir())
    return {k:sha256(b).hexdigest() for k,b in data.items()}


if __name__=='__main__':
    assert len(sys.argv)==4 and sys.argv[3] in ('create','check')
    print(json.dumps(build(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]=='create'),indent=2))
