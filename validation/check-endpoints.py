import concurrent.futures, json, os, pathlib, plistlib, math, subprocess, urllib.request as u, urllib.error as ue
home = pathlib.Path(__file__).resolve().parents[1]
plist = pathlib.Path.home() / "Library/LaunchAgents/com.local.loyal-6gb.plist"
settings = plistlib.loads(plist.read_bytes())
args = settings["ProgramArguments"]
hosts = args[args.index("--host") + 1].split(",")
port = args[args.index("--port") + 1]
api = u.build_opener(u.ProxyHandler({}))
local = 'http://localhost:' + port
tail = 'http://' + hosts[-1] + ':' + port
def read(base, path, payload=None, headers=None):
    req = u.Request(base + path, data=json.dumps(payload).encode() if payload else None,
                    headers=headers or ({"Content-Type":"application/json"} if payload else {}))
    with api.open(req,timeout=100) as r:
        assert r.status == 200
        return r.read()
def data(*a, **kw):
    return json.loads(read(*a, **kw))
for base in [local,"http://127.0.0.1:"+port,"http://[::1]:"+port,tail]:
    assert data(base, '/health')["status"] == "ok"
    assert '<!doctype html>' in read(base, '/').decode().lower()
    model=data(base, '/v1/models')["data"][0]
    assert model["id"]=="loyal" and model['meta']['n_ctx']==262144
    assert 'TQ1_0' in model['meta']['ftype']
    prop=data(base,'/props')
    assert prop['model_alias']=='loyal' and prop['build_info'].startswith("b12886-")
    assert prop['default_generation_settings']['n_ctx']==262144
    params=prop['default_generation_settings']['params']
    for k,v in {'temperature':1.,'top_p':.95,'top_k':20,'min_p':0.,'presence_penalty':1.5}.items():
        assert math.isclose(params[k],v,abs_tol=1e-6), (k,v,params[k])
    print(base,"OK",model["id"],model['meta']['ftype'],prop["total_slots"],"slots",prop['build_info'],flush=True)
for base,expected,prompt in [(local,'서울','대한민국의 수도는 어디야? 도시 이름만 한글로 답해.'),(tail,'one, two, three, four, five, six, seven, eight, nine, ten, eleven, twelve','Write the numbers 1 to 12 in English words, separated by commas. No other text.')]:
    payload = {"model":"loyal","messages":[{"role":"user","content":prompt}],"temperature":0,"max_tokens":32,"chat_template_kwargs":{"enable_thinking":False}}
    d=data(base,"/v1/chat/completions",payload,{"Content-Type":"application/json","Origin":base})
    msg=d['choices'][0]['message']['content'].strip()
    print(base,repr(msg),d['usage']['completion_tokens'],round(d['timings']['predicted_per_second'],2),"tok/s",flush=True)
    assert msg.strip('.').casefold()==expected.casefold()
if settings.get('EnvironmentVariables',{}).get('LLAMA_ARG_CORS_ORIGINS')=='localhost':
    try:
        read(tail,'/v1/models',headers={'Origin':'https://example.invalid'})
        raise AssertionError("Unrelated browser origin accepted")
    except ue.HTTPError as e:
        assert e.code==403, e.code
        print("Unrelated browser origin rejected",e.code)
def stream(p):
    base, expected = p
    payload={"model":"loyal","messages":[{"role":"user","content":"Reply with the single word "+expected+" and no other text."}],"temperature":0,"max_tokens":16,"stream":True,"chat_template_kwargs":{"enable_thinking":False}}
    raw=read(base,"/v1/chat/completions",payload).decode()
    assert 'data: [DONE]' in raw
    events=[json.loads(t[6:]) for t in raw.splitlines() if t.startswith('data: {')]
    result=''.join((x['delta'].get('content') or '') for ev in events for x in ev['choices'])
    print('Stream',base,repr(result),flush=True)
    assert result.strip().strip('.').lower()==expected.lower()
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(stream,[(local,"blue"),(tail,"green")]))
print("All endpoint checks passed.")
