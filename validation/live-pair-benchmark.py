"""Alternate which mode is measured first, saving both complete response streams as data."""
import argparse
import importlib.util
import json
import os
import plistlib
import re
from pathlib import Path

here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('measure', here/'compare-draft.py')
measure = importlib.util.module_from_spec(spec)
spec.loader.exec_module(measure)

def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix')
    parser.add_argument('--tokens', type=int, default=128)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--tasks', nargs='+', choices=list(measure.tasks), default=measure.primary_tasks)
    parser.add_argument('--thinking', action='store_true')
    parser.add_argument('--draft-first', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', args.prefix) or args.tokens < 2 or len(set(args.tasks)) != len(args.tasks):
        parser.error('Provide a simple prefix, at least two tokens, and distinct task names')
    cfg = plistlib.loads((Path.home()/'Library/LaunchAgents/com.local.loyal-6gb.plist').read_bytes())['ProgramArguments']
    hosts = ('localhost', cfg[cfg.index('--host')+1].split(',')[-1])
    bases = ['http://'+host+':'+cfg[cfg.index('--port')+1] for host in hosts]
    paths = [here/(args.prefix+'-'+v) for v in ('base', 'draft')]
    if any(p.exists() for p in paths):
        parser.error('Choose an unused prefix')
    for p in paths:
        p.mkdir(mode=0o700)
    args.temperature = None
    args.penalty = None
    readings = [[], []]
    for i, key in enumerate(args.tasks):
        first = int(args.draft_first) ^ (i%2)
        for flag in (first, 1-first):
            args.request_draft = True if flag else None
            base = bases[(i+flag)%2]
            r = measure.one(base, args, key)
            r.update(host=base, mode='guide', loyal_draft=bool(flag), thinking=args.thinking, seed=args.seed)
            (paths[flag]/(key+'.json')).write_text(json.dumps(r, ensure_ascii=False, indent=2)+'\n')
            readings[flag].append(r)
            print(key, paths[flag].name, r['tokens'], round(r['decode_tps'], 3), r['finish'], flush=True)
    for path, rows in zip(paths, readings):
        count = sum(r['tokens']-1 for r in rows)
        rate = 1000*count/sum(r['metadata']['predicted_ms'] for r in rows)
        print('Total', path.name, count, round(rate,3), flush=True)
if __name__=='__main__':
    main()
