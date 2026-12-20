"""Synthetic replay fixture derived from the local frozen evaluation."""
import copy,json,sys,tempfile
from pathlib import Path
from repeat_report import analyze,panel

def test(source,model,bank):
    data=json.loads(source.read_text())
    sample=panel(source,data['bank'],data['trials'][0]['sha'])
    r=copy.deepcopy(data['trials'][0])
    fields=['task','tag','slots','start_xy_z_tilt','outcome','length']
    for field in fields:
        r[field]=[data['trials'][j][field][i] for t,j,i,slot,tag,g in sample]
    r['lane']=list(range(1280))
    data.update(panel=sample,trials=[dict(r,seed=352000+j) for j in range(30)])
    with tempfile.TemporaryDirectory() as folder:
        q=Path(folder)/'fixture.json'
        def run():
            q.write_text(json.dumps(data))
            return analyze(source,q,model,bank)
        stats=run()
        assert stats['shared_slots']==14 and stats['pooled']['difference_pp']==100
        assert stats['pooled']['failure']['equal_slot_rate']==1
        assert stats['pooled']['success']['equal_slot_rate']==0
        first=data['trials'][0]
        i=next(i for i,v in enumerate(sample) if v[-1]==1)
        first['excluded']=1
        for key in fields+['lane']:
            first[key]=first[key][:i]+first[key][i+1:]
        stats=run()
        assert stats['all_excluded']==1 and stats['pooled']['failure']['valid']==8279
        assert stats['pooled']['interval_pp']==[100,100]

if __name__=='__main__':
    test(*map(Path,sys.argv[1:]))
