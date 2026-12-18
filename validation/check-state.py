"""Compare raw model outputs of two builds under identical token streams."""
import argparse, os, pathlib, re, sys, shlex, subprocess, hashlib, tempfile
D=pathlib.Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('reference',type=pathlib.Path)
p.add_argument('new',type=pathlib.Path)
p.add_argument('--both-fused',action='store_true',help='Expect the fused recurrent kernel on both sides')
p.add_argument('--model',type=pathlib.Path,default=D.parent/'model/loyal-6gb.gguf')
a=p.parse_args()
env=dict(os.environ,GGML_METAL_TQ1_POPCOUNT='1',GGML_METAL_TQ1_VERIFY='1')
def compile_for(tree,out):
    wd=tree/'build/tools/llama-bench'
    link=shlex.split((wd/'CMakeFiles/llama-bench.dir/link.txt').read_text())
    i=link.index('CMakeFiles/llama-bench.dir/main.cpp.o')
    link[i:i+1]=['-std=c++17','-UNDEBUG','-I'+str(tree/'ggml/include'),'-I'+str(tree/'include'),str(D/'check-state.cpp')]
    link[link.index('-o')+1]=str(out)
    subprocess.run(link,cwd=wd,check=True)
with tempfile.TemporaryDirectory() as dest:
    dest=pathlib.Path(dest)
    expected={}
    for tag,tree in [('reference',a.reference),('candidate',a.new)]:
        exe=dest/tag
        compile_for(tree.resolve(),exe)
        for replay in (0,31):
            log=dest/'trace.log'
            with log.open('wb') as f,subprocess.Popen([str(exe),str(a.model.resolve()),str(replay)],stdout=subprocess.PIPE,stderr=f,env=env) as proc:
                n=0; digest=hashlib.sha256()
                for chunk in iter(lambda:proc.stdout.read(1024*1024),b''):
                    n+=len(chunk);digest.update(chunk)
                code=proc.wait()
            txt=log.read_text(errors='replace')
            if code:raise RuntimeError(txt[-1200:])
            assert not re.search(r'kernel not found|failed to (build|compile)', txt, re.IGNORECASE)
            assert f'PASS: {n//4} finite logits' in txt
            active='loaded kernel_tq1_rec_front' in txt
            assert active==(tag=='candidate' or a.both_fused), (tag,active)
            if tag=='candidate' and 'kernel void kernel_tq1_transform(' in (tree/'ggml/src/ggml-metal/kernels/mul_mv.metal').read_text():
                for name in ('kernel_tq1_gdn_fwht', 'kernel_tq1_swiglu_fwht'):
                    assert 'loaded '+name in txt, (replay,name)
                print('Verified GDN and SwiGLU transforms on the model',flush=True)
            if tag == 'candidate' and 'kernel void kernel_tq1_head_q3_K(' in (tree/'ggml/src/ggml-metal/kernels/mul_mv.metal').read_text():
                extra=['head_q3_K', 'attn_fwht', 'attn_fwht_mma', 'swiglu_fwht_mma', 'rms_fwht_q8_mma']
                if replay:
                    extra+=['window_eval','save_fwht','save_fwht_mma']
                for name in extra:
                    assert 'loaded kernel_tq1_'+name+' ' in txt, (replay,name)
                print('Verified kernels', ', '.join(extra), flush=True)
            h=digest.hexdigest()
            print(tag,'nrs',replay,'outputs',n//4,'accelerated',active,'sha256',h,flush=True)
            if tag=='reference':expected[replay]=(n,h)
            else:assert (n,h)==expected[replay], 'Output mismatch'
print('PASS: all logits matched across two slots, mixed batches and rollbacks')
