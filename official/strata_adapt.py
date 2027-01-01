"""Build the 20-row Gram replay and broaden the CPU quota calculator to one sixteenth."""
from pathlib import Path
from hashlib import sha256
import sys
def fresh(path,text):
    compile(text,path.name,'exec')
    with path.open('x') as f:f.write(text)
def load(path,h):
    a=path.read_bytes()
    assert sha256(a).hexdigest()==h
    return a.decode()
def adapt(src,out):
    t=load(src/'global_quota.py','102e826a5f2d2acd9f809756d45c2dba36aabdfd68dcbd141636ab625d82f859')
    assert t.count('d in (4,8)')==2
    fresh(out/'global_quota.py',t.replace('d in (4,8)','d in (4,8,16)'))
    t=load(src/'clean_four.py','ffa58539bef21bff4e4cd001ef90f9cd483f1d0c18e507ba45a88daa836217cf')
    a=t[:t.index('def probabilities')]+t[t.index('def gram('):t.index('def accounting')]
    assert a.count('-1,4,')==a.count('.split(1024)')==1
    fresh(out/'strata_twenty.py',a.replace('-1,4,','-1,20,').replace('.split(1024)','.split(256)'))
if __name__=='__main__':adapt(Path(sys.argv[1]),Path(sys.argv[2]))
