#!/usr/bin/python3
"""Reproduce short streaming requests using the installed LaunchAgent."""
import argparse,importlib.util,json,os,plistlib,statistics,sys,time
from pathlib import Path
V=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('bench',V/'compare-draft.py')
bench=importlib.util.module_from_spec(s)
s.loader.exec_module(bench)
def main():
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument('label')
    p.add_argument('--mode',choices=['guide','greedy','greedy-penalty'],default='guide')
    p.add_argument('--draft',action='store_true')
    p.add_argument('--thinking',action='store_true')
    p.add_argument('--tasks',nargs='+',choices=list(bench.tasks),default=['short_code','short_merge','short_search'])
    p.add_argument('--tokens',type=int,default=512)
    p.add_argument('--reverse',action='store_true')
    p.add_argument('--seed',type=int,default=1234)
    a=p.parse_args()
    if not a.label.replace('-','').replace('_','').isalnum():raise ValueError('Use a simple local run name')
    a.request_draft=True if a.draft else None
    a.temperature=None if a.mode=='guide' else 0.
    a.penalty=0. if a.mode=='greedy' else None
    cfg=plistlib.loads((Path.home()/'Library/LaunchAgents/com.local.loyal-6gb.plist').read_bytes())
    args=cfg['ProgramArguments']; ip=args[args.index('--host')+1].split(',')[-1]
    port=args[args.index('--port')+1]
    bases=[f'http://localhost:{port}',f'http://{ip}:{port}']
    out=V/a.label;out.mkdir(mode=0o700,exist_ok=False)
    results=[]
    for i,key in enumerate(a.tasks[::-1] if a.reverse else a.tasks):
        base=bases[(i+int(a.reverse))%2]
        x=bench.one(base,a,key);x.update(host=base,mode=a.mode,loyal_draft=a.draft,thinking=a.thinking,seed=a.seed)
        (out/(key+'.json')).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
        print(key,base,x['tokens'],round(x['decode_tps'],3),round(x['stream_tps'],3),x['accepted'],x['proposed'],x['finish'],flush=True)
        results.append(x)
    timed=sum(r['tokens']-1 for r in results)
    rate=1000*timed/sum(r['metadata']['predicted_ms']for r in results)
    client=timed/sum(r['last']-r['first']for r in results)
    print('Total',timed,round(rate,3),round(client,3),flush=True)
if __name__=='__main__':main()
