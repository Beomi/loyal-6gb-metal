"""Verify all vocabulary outputs for four inputs at each width, against the previous build."""
import hashlib, os, shlex, subprocess, sys, tempfile
from pathlib import Path

if not __debug__:
    raise SystemExit('Run without -O')
source = Path(__file__).resolve().parent
model = source.parent/'model/loyal-6gb.gguf'
if len(sys.argv) != 3:
    raise SystemExit('Usage: python3 validation/check-head.py V21_TREE NEW_TREE')

def digest(stream):
    count = 0
    h = hashlib.sha256()
    for buf in iter(lambda: stream.read(4194304), b''):
        h.update(buf)
        count += len(buf)
    return count, h.hexdigest()

with model.open('rb') as f:
    assert digest(f) == (6163839520, 'fd6c4ab8bad7bd626b70c14fe139818b2501c54ced96130672afc01aed8ec079')
env = dict(os.environ, GGML_METAL_TQ1_POPCOUNT='1', GGML_METAL_TQ1_VERIFY='1')
with tempfile.TemporaryDirectory() as temp:
    for i, name in enumerate(sys.argv[1:]):
        tree = Path(name).resolve()
        base = tree/'build/tools/llama-bench'
        args = shlex.split((base/'CMakeFiles/llama-bench.dir/link.txt').read_text())
        pos = args.index('CMakeFiles/llama-bench.dir/main.cpp.o')
        args[pos:pos+1] = ['-std=c++17', '-UNDEBUG', '-I'+str(tree/'ggml/include'), str(source/'check-head.cpp')]
        exe = Path(temp)/f'test{i}'
        args[args.index('-o')+1] = str(exe)
        subprocess.run(args, cwd=base, check=True)
        log = Path(temp)/f'run{i}.log'
        with log.open('wb') as out, subprocess.Popen([str(exe), str(model)], env=env, stdout=subprocess.PIPE, stderr=out) as trial:
            count, sha = digest(trial.stdout)
            rc = trial.wait()
        lines = log.read_text()
        if rc:
            raise RuntimeError(lines[-1500:])
        assert count == 4*248320*36*4
        assert 'loaded kernel_mul_mv_packed_q3_K ' in lines
        assert ('loaded kernel_tq1_head_q3_K ' in lines) == bool(i)
        assert 'failed to compile' not in lines and 'kernel not found' not in lines
        print(('reference', 'candidate')[i], count//4, 'outputs across 32 trials', sha, flush=True)
        if i == 0:
            expected = sha
        else:
            assert sha == expected
print('PASS: all FP32 bit patterns for the full output projection matched')
