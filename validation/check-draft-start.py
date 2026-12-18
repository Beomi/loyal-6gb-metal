from pathlib import Path
import plistlib,tempfile,subprocess,os,json
D=Path(__file__).resolve().parent
root=D.parent
template=(root/'deployment/com.local.loyal-6gb.plist.in').read_text()
env=plistlib.loads(template.replace('@ROOT@','/tmp/loyal-draft-test').replace('@PORT@','18080').replace('@TAIL_IP@','100.64.0.1').encode())
# Simulate network state without starting any model or binding any ports.
with tempfile.TemporaryDirectory(dir=D)as tmp:
 p=Path(tmp)
 wrapper=p/'start'
 wrapper.write_text((root/'bin/start-loyal').read_text().replace('/sbin/ifconfig',str(p/'fake_net')))
 wrapper.chmod(0o700)
 (p/'fake_net').write_text('#!/bin/sh\necho "utun3: flags=8051<UP,POINTOPOINT,RUNNING,MULTICAST> mtu 1280"\necho "  inet 100.64.0.1 --> 100.64.0.1 netmask 0xffffffff"\n')
 (p/'fake_net').chmod(0o700)
 stub=p/'stub'
 stub.write_text('#!/usr/bin/python3\nimport json,sys,os\nprint(json.dumps([sys.argv[1:],os.getenv("LLAMA_DFLASH_ON_REQUEST")]))')
 stub.chmod(0o700)
 for case in ('normal','missing','partial'):
    e={**os.environ,**env['EnvironmentVariables']}
    if case=='normal' and not Path(e['LOYAL_DRAFT_MODEL']).exists():
        # Only the stub sees the placeholder. No model is loaded by this test.
        dummy=p/'draft-stub'
        with dummy.open('wb')as h:h.truncate(1143006816)
        e['LOYAL_DRAFT_MODEL']=str(dummy)
    if case!='normal':
        e['LOYAL_DRAFT_MODEL']=str(p/'incomplete')
        if case=='partial':(p/'incomplete').write_text('test')
    cmd=[str(wrapper),str(stub),*env['ProgramArguments'][2:]]
    raw=subprocess.check_output(cmd,env=e,cwd=tmp)
    a,k=json.loads(raw)
    assert a[:2]==['--host','127.0.0.1,::1,100.64.0.1']
    assert a[a.index('--ctx-size')+1]=='262144' and a[a.index('--port')+1]=='18080'
    assert a[a.index('--gpu-layers')+1]=='99' and a[a.index('--ubatch-size')+1]=='256'
    assert 'ngram-simple' in a
    assert bool(k)==(case=='normal') and ('draft-dflash2'in a)==(case=='normal')
    if case=='normal':assert a[a.index('--spec-draft-model')+1]==e['LOYAL_DRAFT_MODEL']
    print(case,'ok',flush=True)
