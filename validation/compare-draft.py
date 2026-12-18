#!/usr/bin/env python3
"""Measure one streaming request at a time with no source material or prompt cache."""
import argparse, contextlib, datetime, hashlib, json, os, re, subprocess, sys, time, urllib.request
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parent
tasks={
    'kr':'초등학생이 이해할 수 있는 쉬운 한국어로 지구의 자전과 공전이 우리 일상에 미치는 영향을 네 문단으로 설명해 주세요. 각 문단에 관찰할 수 있는 구체적인 예를 들어 주세요.',
    'code':'Write an iterative Python function for the nth Fibonacci number. Include input validation, a docstring, and three unit tests. Explain its time and space complexity.',
    'en':'Explain in four paragraphs how a database uses a B-tree index during a read and during an insert operation. Include a concrete example.',
    'math':'How many positive divisors does 196 have? Solve this by prime factorization, then list them explicitly and explain why none are missing.',
    'kr_math':'가로가 세로의 3배이고 둘레가 104cm인 직사각형의 넓이를 구해 주세요. 초등학생이 중간 계산을 따라갈 수 있게 한국어로 자세히 설명하세요.',
    'cache':'Implement an LRU cache using a hash table and a doubly linked list. Write the complete class in Python, give usage examples, and discuss time complexity.',
    'sky':'Explain why the sky is blue and sunsets look orange to a twelve-year-old. Use a clear analogy, then point out one limit of the analogy.',
    'garden':'Find the perimeter of a rectangular yard whose length exceeds its width by 28 meters and whose area is 3,840 square meters. Show and check every step.',
    'list':'Write a Python function that merges two sorted lists in ascending order without using sort or heapq. Explain the loop invariant and include edge cases and tests.',
    'kr_tech':'서울에서 지하철이 붐빌 때 스마트폰 데이터가 느려지는 원인을 설명해 주세요. 주파수 대역, 기지국의 용량과 연결해 일상적인 한국어로 풀어 주세요.',
    'story':'Write the opening paragraphs of an original short story set on a small island just before the last ferry leaves. Use a first-person narrator who has lost a key.',
    'algebra':'Solve the system of equations 3x + 2y = 23 and 2x - y = 6 by substitution and by elimination. Show how to verify your solution.'}
primary_tasks=list(tasks)
tasks.update({
    'short_code':'Write a Python function fibonacci(n: int) -> int that uses iteration. F(0) is zero. Reject negative input with ValueError. Return only one fenced Python code block containing the function.',
    'short_math':'Solve x squared minus 5x plus 6 equals 0 by factoring. Show the factorization and both roots. Keep your answer under eight lines.',
    'short_kr':'초등학생에게 무지개가 생기는 원리를 자연스러운 한국어로 세 문장 안에 설명해 주세요.',
    'short_en':'In three clear sentences, explain the difference between concurrency and parallelism to a new programmer.',
    'short_merge':'Write one Python function merge_sorted(left, right) that merges two sorted lists into a new sorted list using two indices. No imports or calls to sorted. Return only the function in one fenced Python code block.',
    'short_search':'Write an iterative Python binary search function that returns the index of the target, or -1 if absent. Write only the complete function in a Python code block.'})
tasks.update({
    'kr_unique':'문자열 리스트를 받아 중복된 항목을 처음 나온 순서대로 한 번씩만 남긴 새 리스트를 반환하는 Python 함수 unique_in_order(items)를 작성해 주세요. 외부 라이브러리 없이 함수 하나만 코드 블록으로 답하세요.',
    'kr_clock':'0 이상의 정수인 초를 받아 HH:MM:SS 형식의 문자열로 반환하는 Python 함수 format_duration(seconds)를 작성하세요. 시간이 24 이상이어도 그대로 표시하고, 각 자리는 최소 두 자리로 출력해야 합니다. 설명 없이 코드 블록 하나만 주세요.',
    'kr_max':'(이름, 점수) 튜플로 구성된 리스트를 받아 이름별 최고 점수를 딕셔너리로 반환하는 Python 함수 best_scores(rows)를 작성해 주세요. 점수는 음수일 수도 있습니다. 설명 없이 함수 하나만 코드 블록으로 답해 주세요.'})
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def args_parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary',type=Path,default=root/'llama.cpp/build/bin/llama-server')
    p.add_argument('--draft',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--tasks',nargs='+',default=primary_tasks,choices=list(tasks))
    p.add_argument('--tokens',type=int,default=256)
    p.add_argument('--temperature',type=float)
    p.add_argument('--penalty',type=float)
    p.add_argument('--thinking',action='store_true')
    p.add_argument('--p-min',type=float,default=0.)
    p.add_argument('--width',type=int,default=7)
    p.add_argument('--context',type=int,default=4096)
    p.add_argument('--seed',type=int,default=1234)
    p.add_argument('--adaptive',action='store_true',help='Reduce DFlash2 use after repeated misses. Requires the optional seven-token build.')
    p.add_argument('--probabilistic',action='store_true')
    p.add_argument('--reverse',action='store_true')
    p.add_argument('--repeat',type=int,default=1)
    return p.parse_args()
def memory_check():
    free=int(re.search(r'(\d+)%',subprocess.check_output(['/usr/bin/memory_pressure','-Q'],text=True))[1])
    if free<42: raise SystemExit('Less than 42% available. Let Metal release idle memory before starting a second model.')
def command(args):
    cmd=[str(args.binary.resolve()),'--model',str(root/'model/loyal-6gb.gguf'),'--alias','loyal',
          '--gpu-layers','99','--flash-attn','on','--jinja','--reasoning-format','deepseek',
          '--temp','1.0','--top-p','0.95','--top-k','20','--min-p','0','--presence-penalty','1.5',
          '--host','127.0.0.1','--port','0','--ctx-size',str(args.context),'--parallel','1',
          '--ctx-checkpoints','1','--cache-ram','0','--batch-size','256','--ubatch-size','256',
          '--verbosity','4','--cors-origins','localhost']
    modes=[]
    if args.draft:
        modes+=['draft-dflash2']
        cmd+=['--spec-draft-model',str(args.draft.resolve()),'--spec-draft-n-max',str(args.width),'--spec-draft-p-min',str(args.p_min)]
        if args.probabilistic:cmd+=['--spec-draft-sampling','probabilistic']
    if modes:cmd+=['--spec-type',','.join(modes)]
    return cmd
@contextlib.contextmanager
def start_server(cmd,log,adaptive):
    env=dict(os.environ,GGML_METAL_TQ1_POPCOUNT='1',LLAMA_NGRAM_SOURCE_ONLY='1',LLAMA_NGRAM_REPLAY='1')
    env["LLAMA_DFLASH_ADAPTIVE"] = "1" if adaptive else "0"
    with log.open('wb') as dest:
        process=subprocess.Popen(cmd,stdout=dest,stderr=dest,env=env)
        try:
            start=time.monotonic()
            while time.monotonic()-start<170:
                if process.poll() is not None:raise RuntimeError('server exited, see '+str(log))
                m=re.search(r'listening on (http://127\.0\.0\.1:\d+)',log.read_text(errors='replace'))
                if m:
                    assert json.load(opener.open(m[1]+'/health',timeout=10))['status']=='ok'
                    yield m[1];return
                time.sleep(.25)
            raise TimeoutError('startup')
        finally:
            if process.poll() is None:process.terminate()
            try:process.wait(timeout=20)
            except subprocess.TimeoutExpired:process.kill();process.wait()
def one(base,args,name):
    body={'model':'loyal','messages':[{'role':'user','content':tasks[name]}],'max_tokens':args.tokens,
          'cache_prompt':False,'seed':args.seed,'stream':True}
    if getattr(args,"request_draft",None) is not None:body["loyal_draft"]=args.request_draft
    if not args.thinking:body['chat_template_kwargs']={'enable_thinking':False}
    if args.temperature is not None:body['temperature']=args.temperature
    if args.penalty is not None:body['presence_penalty']=args.penalty
    req=urllib.request.Request(base+'/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    start=time.monotonic();first=None;last=None;answer_start=None;text='';done=False;reason=0;times=None;finish=None;events=0
    with opener.open(req,timeout=300) as response:
        for line in response:
            if line.startswith(b'data: [DONE]'):done=True;break
            if not line.startswith(b'data: {'):continue
            event=json.loads(line[6:]);times=event.get('timings',times)
            for ch in event.get('choices',[]):
                delta=ch.get('delta') or {};a=delta.get('content') or '';r=delta.get('reasoning_content') or ''
                if a or r:
                    now=time.monotonic()-start
                    if first is None:first=now
                    if a and answer_start is None:answer_start=now
                    last=now;events+=1
                text+=a;reason+=len(r)
                if ch.get('finish_reason'):finish=ch['finish_reason']
    elapsed=time.monotonic()-start
    assert done and times and times['cache_n']==0 and events>1 and last>first and (text or reason)
    return dict(name=name,prompt=tasks[name],tokens=times['predicted_n'],prompt_tokens=times['prompt_n'],cached=times['cache_n'],
          decode_tps=times['predicted_per_second'],stream_tps=(times['predicted_n']-1)/(last-first),
          accepted=times.get('draft_n_accepted',0),proposed=times.get('draft_n',0),seconds=elapsed,first=first,answer_start=answer_start,
          last=last,finish=finish,visible=text,reasoning_characters=reason,metadata=times)
def main():
    os.umask(0o077)
    args=args_parse()
    if args.tokens < 2 or args.repeat < 1: raise ValueError('Provide at least two output tokens and a positive repetition count.')
    if not args.binary.is_file():raise FileNotFoundError(args.binary)
    if args.draft and not args.draft.is_file():raise FileNotFoundError(args.draft)
    if args.adaptive and (not args.draft or args.width!=7):raise ValueError('The adaptive path needs a seven-token draft.')
    memory_check()
    args.output.mkdir(parents=True,exist_ok=False)
    cmd=command(args)
    run=dict(started=datetime.datetime.now().astimezone().isoformat(),command=cmd,binary_sha256=hashlib.sha256(args.binary.read_bytes()).hexdigest(),options={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()})
    (args.output/'run.json').write_text(json.dumps(run,indent=2)+'\n')
    with start_server(cmd,args.output/'server.log',args.adaptive) as base:
        for i in range(args.repeat):
            cases=args.tasks[::-1] if (args.reverse ^ bool(i%2)) else args.tasks
            for key in cases:
                x=one(base,args,key)
                (args.output/f'{i:02d}-{key}.json').write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
                print(key,x['tokens'],round(x['decode_tps'],2),round(x['stream_tps'],2),f"{x['accepted']}/{x['proposed']}",x['finish'],flush=True)
if __name__=='__main__':main()
