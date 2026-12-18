import json, os, subprocess, sys, tempfile, time, pathlib, signal
home=pathlib.Path(__file__).resolve().parents[1]
source=home/'bin/start-loyal'
os.environ.pop('LLAMA_DFLASH_ON_REQUEST',None)
def script(path, content):
    path.write_text(content)
    path.chmod(0o700)
def wait_for_file(path):
    deadline=time.monotonic()+5
    while not path.exists() and time.monotonic()<deadline: time.sleep(.03)
    assert path.exists(),path
with tempfile.TemporaryDirectory() as file:
    tmp=pathlib.Path(file)
    stub=tmp/'stub'
    script(stub,'''#!/usr/bin/python3
import json,os,pathlib,sys,signal
signal.signal(signal.SIGTERM,lambda *a: sys.exit(0))
pathlib.Path('capture').write_text(json.dumps([os.getpid(),sys.argv[1:]]))
signal.pause()
''')
    script(tmp/'interface', '''#!/bin/sh
[ ! -f active ] || cat active
''')
    script(tmp/'launcher',source.read_text().replace('/sbin/ifconfig',str(tmp/'interface')).replace('/bin/sleep 10','/bin/sleep 0.1'))
    args=[str(tmp/'launcher'),str(stub),'--host','127.0.0.1,::1,100.64.0.1','--port','18080']
    capture=tmp/'capture'
    for initial in ['none','non-tunnel','tunnel']:
        if initial=='non-tunnel': (tmp/'active').write_text('en0: flags=abcd<UP,MULTICAST>\n    inet 100.64.0.1 netmask 0xffffffff\n')
        proc=subprocess.Popen(args,cwd=tmp,start_new_session=True)
        try:
            wait_for_file(capture)
            pid,arguments=json.loads(capture.read_text())
            assert arguments[0]=='--host' and arguments[-2:]==['--port','18080']
            if initial=='tunnel':
                assert arguments[1]==args[3] and pid==proc.pid
                proc.terminate(); assert proc.wait(timeout=3)==0
            else:
                assert arguments[1]=='127.0.0.1,::1'
                (tmp/'active').write_text('utun4: flags=8051<UP,POINTOPOINT,RUNNING,MULTICAST> mtu 1280\n    inet 100.64.0.1 --> 100.64.0.1 netmask 0xffffffff\n')
                assert proc.wait(timeout=3)==0
            print(initial, arguments, 'PASS')
        finally:
            if proc.poll() is None: os.killpg(proc.pid,signal.SIGTERM); proc.wait(timeout=3)
            capture.unlink(missing_ok=True)
