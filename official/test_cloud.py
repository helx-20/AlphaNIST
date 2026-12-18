"""CPU comparison with the installed NIST kernel; pass local observations.py."""
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import importlib.util
import torch
import warp as wp
from cloud_codec import snapshot, restore, _raw_cloud


def main(path):
    wp.init()
    src = Path(path).read_text()
    start = src.index('@wp.kernel\ndef _scene_point_cloud_in_root_frame(')
    end = src.index('@wp.kernel', start+1)
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp)/'cloud_reference.py'
        file.write_text('import warp as wp\n' + src[start:end])
        spec = importlib.util.spec_from_file_location('cloud_reference', file)
        ref = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = ref
        spec.loader.exec_module(ref)
        torch.manual_seed(71)
        n = 64
        def pose(*dims):
            p = torch.randn(*dims,7)
            p[...,3:] = torch.nn.functional.normalize(p[...,3:],dim=-1)
            return wp.from_torch(p,dtype=wp.transformf)
        def points(*dims):
            return wp.from_torch(torch.randn(*dims,3),dtype=wp.vec3f)
        inputs = (points(20,256), points(20,256), points(256),
                  wp.from_torch(torch.randint(12,(256,),dtype=torch.int32)),
                  wp.from_torch(torch.arange(n,dtype=torch.int32)%20),
                  pose(n,1),pose(n,1),pose(n,12),pose(n),wp.vec3i(256,256,256))
        out = wp.empty((n,768),dtype=wp.vec3f,device='cpu')
        wp.launch(ref._scene_point_cloud_in_root_frame,dim=(n,768),inputs=inputs,outputs=[out],device='cpu')
        term = SimpleNamespace(_kernel_inputs=inputs)
        frame,tables = snapshot(term,True)
        expected = wp.to_torch(out).flatten(1)
        wp.to_torch(inputs[4]).zero_()
        wp.to_torch(inputs[7]).zero_()
        got = _raw_cloud(tables,frame)
        print('max absolute error', (got-expected).abs().max().item())
        torch.testing.assert_close(got,expected,rtol=0,atol=5e-6)
        assert (expected < -2).any() and (expected > 2).any() and (expected.abs() < 2).any()
        try:
            restore(tables, (frame[0], frame[1].half()))
        except ValueError as exc:
            assert "float32" in str(exc)
        else:
            raise AssertionError("Accepted half-precision poses")
        observed = restore(tables,frame)
        assert observed.min() == -2 and observed.max() == 2
        torch.testing.assert_close(observed,expected.clip(-2,2),rtol=0,atol=5e-6)


if __name__ == '__main__':
    main(sys.argv[1])
