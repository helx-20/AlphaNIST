"""Use opened validation slots for development. New trials can reuse prior evaluations."""
from pathlib import Path
import json
import re
import sys

from joint_compare import verified
from state_risk import digest

BANKS={
    8741:'3dab54f39b8247f86ef75a69f02b16b72c0799987c1f479ed7df41c41ce88f69',
    2454000:'cc148ee4533470a6114c46e09040e29b968a7300d2f22dfd765f7ae2b0c5ee5f',
    2454100:'1727fade06416cbb068da51629c87abd0cedefb3c05275aa7e72841d76b825b9',
    2454200:'6d6d4082dda5962d7cf180b815f92cca9cf32956276da1fad909e5c819ab61cb',
    2454300:'8159e9c56b21436577b0b80b2002eb571915ad2270216055837cf26a30f6762d',
}
OLD='89e70245a565f148c071c4b3b1be220e5016657e2b49be0f3704335e48fe84e1'
EIGHT='2695df909066eaa6bfb70f432696e16c3e544c77d1d8897debabe62e65b7695b'
OFFICIAL='fb34561c5fd136cfea94c099ce41580b67157316d94f562fd9d3fbcdd55984cc'
REFERENCE={'original':(OLD,'da02a326fbf5791bcfa16e4509cc6d792af645338cf8d99c9015ba411a6b954b'),
           'eight':(EIGHT,'3898ceadff2e55ba7d32b44d90c32febad250ebd69f18f3412e0c146afb41c04')}
BASE='95cc37b7206a80ddf1cd6890c95b71652fabf048fad1bb41a540fafec4fad0fd'
EVAL='310fa6c92500076645eccd835138dd66ad4358b98ee0e55330ac05e3bc0e3502'
REPORT='686fe7f77be108cdb08e3ce8a4644059958decd887fc26dc411012dd7c991311'


def install(root):
    for seed,sha in BANKS.items():
        source=(root/'revisit53' if seed==8741 else root/'search45'/'wave4'/str(seed))/'bank.pt'
        assert digest(source)==sha
        out=root/'fiveBanks'/str(seed)
        out.mkdir(parents=True,exist_ok=True)
        if not (out/'bank.pt').exists():
            with (out/'bank.pt').open('xb') as target:
                target.write(source.read_bytes())
        assert digest(out/'bank.pt')==sha


def source(name):
    if name=='official':
        return 'balancedStableA',54000
    if m:=re.fullmatch('(fixed|plain|fresh)(55|57|59)',name):
        t={'fixed':'ExtendMean','plain':'ExtendOrdinary','fresh':'RefreshMean'}[m[1]]
        return t+'S68U5000',int(m[2])*1000
    assert re.fullmatch('[a-z][a-z0-9]{1,31}',name)
    return 'Search'+name.capitalize()+'S66U1000',54000


def locate(machine,name):
    stem,it=source(name)
    assert machine in REFERENCE
    log=Path(stem+'.log')
    path=verified(log,it,offset=1000 if it>54000 else 0)
    sign=digest(path)
    if name=='official':
        assert machine=='original' and sign==OFFICIAL
        assert digest(log)=='34e6e805a45041662bec0a00a4fdbca82fcbd1321b8fd6e7a41e7bf5cd3a5cec'
    elif it>54000:
        assert machine=='original'
        if name.startswith('fresh'):
            assert log.read_text().count('REFRESH_READY ')>=2
        else:
            r=json.loads(Path(stem+'.json').read_text())
            assert r['log']==digest(log) and r['stem']==stem and r['solver_faults']==0
            rec,=[v for v in r['trace'] if v['updates']==it-53000]
            assert sign==rec['sha']
    else:
        f=Path(stem+'.json')
        if name=='ordinary':
            assert (sign,digest(f))==REFERENCE[machine]
        r=json.loads(f.read_bytes())
        assert r['log']==digest(log) and r['model']['sha']==sign and r['start']==BASE
        assert r['total']['steps']==262144000 and r['entropy']==0 and r['solver_faults']==0
        assert [a['seed'] for a in r['ranks']]==[66,67]
        assert r['stem']==stem and r['name']==name
    return path,sign,digest(log)


def destination(root,seed,name):
    source(name)
    folder=root/'fiveBanks'/str(seed)
    assert digest(folder/'bank.pt')==BANKS[seed]
    return folder,folder/(name+'.json'),folder/(name+'-summary.json')


def job(root,machine,name,seed):
    folder,raw,report=destination(root,seed,name)
    assert not raw.exists() and not report.exists()
    p,sha,log=locate(machine,name)
    return folder,p,sha,log,BANKS[seed]


if __name__=='__main__':
    if len(sys.argv)==2:
        install(Path(sys.argv[1]))
    else:
        _,root,machine,name,seed=sys.argv
        print(*job(Path(root),machine,name,int(seed)))
