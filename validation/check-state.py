"""Compare raw logits across builds, or compare separate and mixed requests in one build."""
import argparse, os, pathlib, re, sys, shlex, subprocess, hashlib, tempfile
D=pathlib.Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('reference',type=pathlib.Path)
p.add_argument('new',type=pathlib.Path,nargs='?')
p.add_argument('--ordered', action='store_true', help='with --bit-slots, use ordered lookups')
p.add_argument('--recycle', action='store_true',
               help='with --bit-slots, compare four reused slots against independent requests')
p.add_argument('--bit-slots', action='store_true',
               help='Pass one tree to compare separate and concurrent streams with bitwise prefill')
p.add_argument('--both-fused',action='store_true',help='Expect the fused recurrent kernel on both sides')
p.add_argument('--prefill', action='store_true', help='Check fresh prefill, slot interleaving and subsequent replay')
p.add_argument('--model',type=pathlib.Path,default=D.parent/'model/loyal-6gb.gguf')
a=p.parse_args()
if a.recycle and not a.bit_slots:
    p.error('--recycle requires --bit-slots')
if a.ordered and not a.bit_slots:
    p.error('--ordered requires --bit-slots')
if a.bit_slots and (a.new or a.both_fused or a.prefill):
    p.error('--bit-slots takes one tree and no other comparison modes')
if not a.bit_slots and not a.new:
    p.error('pass two trees for a build comparison')
env=dict(os.environ,GGML_METAL_TQ1_POPCOUNT='1',GGML_METAL_TQ1_VERIFY='1')
if a.bit_slots:
    env["GGML_METAL_TQ1_BIT_ORDERED"] = "1" if a.ordered else "0"
    env.update(GGML_METAL_TQ1_PREFILL='1', GGML_METAL_TQ1_BIT_PREFILL='1',
               GGML_METAL_TQ1_BIT_LUT='1', GGML_METAL_TRACE_DISPATCH='1')
if a.prefill:
    env.update(CHECK_PREFILL_STATE='1', GGML_METAL_TQ1_PREFILL='1')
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
    cases = [('reference', a.reference), ('candidate', a.new)]
    if a.bit_slots:
        cases = [('recycle', a.reference)] if a.recycle else [('separate', a.reference), ('mixed', a.reference)]
    for tag,tree in cases:
        exe=dest/tag
        compile_for(tree.resolve(),exe)
        for replay in (0,31):
            log=dest/'trace.log'
            cmd = [str(exe), str(a.model.resolve()), str(replay)]
            if a.bit_slots:
                cmd.append(tag)
            with log.open('wb') as f,subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=f,env=env) as proc:
                n=0; digest=hashlib.sha256()
                for chunk in iter(lambda:proc.stdout.read(1024*1024),b''):
                    n+=len(chunk);digest.update(chunk)
                code=proc.wait()
            txt=log.read_text(errors='replace')
            if code:raise RuntimeError(txt[-1200:])
            assert not re.search(r'kernel not found|failed to (build|compile)', txt, re.IGNORECASE)
            assert f'PASS: {n//4} finite logits' in txt
            if a.bit_slots:
                names = {line.split()[1] for line in txt.splitlines() if line.startswith('METAL_DISPATCH ')}
                if any('_mm' in k or k.startswith(('kernel_tq1_head_', 'kernel_tq1_batch_', 'kernel_mul_mat')) or
                       ('flash_attn' in k and not k.startswith('kernel_flash_attn_ext_vec_')) for k in names):
                    raise ValueError('Unexpected matrix operation in the mixed-slot check')
                kernel = 'kernel_tq1_lut4_ordered' if a.ordered else 'kernel_tq1_lut4_8'
                if (not a.ordered and env.get("GGML_METAL_TQ1_LUT_BALANCE", "1") == "1"
                        and env.get("GGML_METAL_TQ1_LUT_CACHE", "1") == "1"):
                    kernel += "_balanced"
                assert kernel in names and 'kernel_tq1_stream_rows_6' in names
                assert n == (8 if a.recycle else 20)*248320*4
                if a.recycle:
                    assert 'kernel_tq1_stream_rows_short' in names and 'kernel_mul_mv_packed_q3_K_2' in names
                    assert 'METAL_DISPATCH kernel_tq1_prefill_gdn 16 48 3' in txt
                elif tag == 'mixed':
                    assert 'METAL_DISPATCH kernel_mul_mv_f16_f32_4 24 2 1' in txt
                    assert 'kernel_mul_mv_packed_q3_K_2' in names
                    assert expected[replay] == digest.hexdigest(), 'Slot output mismatch'
                else:
                    expected[replay] = digest.hexdigest()
                print(tag, 'nrs', replay, 'outputs', n//4, 'sha256', digest.hexdigest(), flush=True)
                continue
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
            if a.prefill and tag == 'candidate':
                required = ['pack32', 'heads', 'gdn']
                if replay:
                    required.append('transpose')
                if 'loaded kernel_flash_attn_ext_tensor' not in txt:
                    required.append('f16')
                for name in required:
                    assert 'loaded kernel_tq1_prefill_' + name + ' ' in txt, (replay, name)
            h=digest.hexdigest()
            print(tag,'nrs',replay,'outputs',n//4,'accelerated',active,'sha256',h,flush=True)
            if tag=='reference':expected[replay]=(n,h)
            else:assert (n,h)==expected[replay], 'Output mismatch'
if a.recycle:
    print('PASS: all logits matched across four recycled slots and staggered arrivals')
else:
    print('PASS: all logits matched across two slots, mixed batches and rollbacks')
