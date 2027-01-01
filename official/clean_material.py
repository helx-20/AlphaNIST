"""Last step for already pinned global readers. Never edit the training package.

global_check_build produces the legacy intermediate required by the
sealed capacity / warm-start builders. Apply this conversion to the finished
preflight155* reader, both the full reader and the snapshot version.
"""
from pathlib import Path
import hashlib
import argparse
import torch

BANK='7b956cb0825e03b34334a2fb22e755da6a4b03bc908b2db01a630fb32d00f1b4'
MATERIAL='aa8548a75551c1f07271e92321e2cb23d7df32fbbff0955ee920ea97cc5ef679'
PAIRS={
    "br2": [
        "43f46b2bce3b0075ef1264fad758776f8fe28cbe2340b9f368f4ee24b1f1cff3",
        "77313b5c388287bfa2559239ad27b928e4c93e988f06fcdd82087ce88313e039"
    ],
    "br4": [
        "9ea059ec7e76074dcc10d74fb13e9824f87c5646c17e5e55b72e2c0f4ff6d7b9",
        "d13f0e7bc4bb8d0a828ce669969ea5199a50617d67aedc92ae8f5c6f72573e90"
    ],
    "gsx": [
        "28ab077a3ccb99a8f63b64c78c2e922dc6f5003e4c8e2565fbf0564d4b7449f9",
        "30fa83077ccd73f0820f01394fb12e3c40a998072d201a0f80dffa616630d8be"
    ],
    "gsy": [
        "7be610f8b24dfe4f4521c514cfc91d2c723b527f815f66c997b9e3c6be67721e",
        "719db7242da117eaa0a2c08525343229c4e5144547f3144abc1e8242556f42b9"
    ],
    "gsxr": [
        "ab22698a743bfbdce240cb1a60704c92cb3d14808a35c9c2322093da000eb47c",
        "e595900eda425b8498102d59025c7f09065a7ed2f2e5072666275a2679da4251"
    ],
    "gsyr": [
        "24ce3852cf29602dbfd0c66d16c11fe82d343f91fc6f387ed47d7df4c2404aa9",
        "3f3462c10d1a1c7b9c11bbba8921f813fad2ac0ea1025196e383a0d51d59bc58"
    ],
    "br2r": [
        "95cea182dc72f669e26ff23fbcfb1b4398c6d105cabe593488b0548630877e5f",
        "0d516d8c790b7ba5be30d9804240fbce053d3abb65904742849594e7c6dc7d2f"
    ],
    "br4r": [
        "42ad6fff503ce1566395734be356e7907fc6ec05912c5ef44131493a4517f88c",
        "28df91b5a0c505a2733e46cbd510ff3b03b5dff7d3b300bd52d4bb84ff06f97f"
    ]
}
OLD='assert len({x[-1] for x in mats})==2'
NEW="assert {x[-1] for x in mats}=={'"+MATERIAL+"'}"


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def materials(path):
    assert sha(path)==BANK
    a,b=torch.load(path,map_location='cpu',weights_only=True)['materials']
    assert [a['seed'],b['seed']]==[66,67] and a['material']==b['material']==MATERIAL
    for key,shape in [('mu',(4096,13)),('friction',(4096,14,3))]:
        assert a[key].shape==shape and a[key].dtype==b[key].dtype
        assert torch.equal(a[key],b[key])


def conversion(src,name):
    h,z=PAIRS[name]
    assert sha(src/'files.sha')==h
    files={}
    lines=[]
    for line in (src/'files.sha').read_text().splitlines():
        sig,key=line.split()
        assert Path(key).name==key and key.endswith('.py') and key not in files
        assert sha(src/key)==sig
        s=(src/key).read_text()
        if key=='clean_review.py':
            assert s.count(OLD)==1
            s=s.replace(OLD,NEW)
        compile(s,key,'exec')
        files[key]=s.encode()
        lines.append(hashlib.sha256(files[key]).hexdigest()+'  '+key)
    files['files.sha']=('\n'.join(lines)+'\n').encode()
    assert hashlib.sha256(files['files.sha']).hexdigest()==z
    return files


def main(root,bank,verify=False):
    materials(bank)
    for name in PAIRS:
        a=root/('preflight155'+name)
        b=root/('preflight155'+name+'k')
        files=conversion(a,name)
        if not verify:
            b.mkdir()
            for k,v in files.items():
                with (b/k).open('xb') as f:f.write(v)
        for k,v in files.items():assert (b/k).read_bytes()==v
        print(name,'verified')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('bank',type=Path)
    p.add_argument('--verify',action='store_true')
    main(**vars(p.parse_args()))
