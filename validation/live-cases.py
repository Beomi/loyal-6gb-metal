from pathlib import Path
import json,sys,concurrent.futures,urllib.request as u,time,statistics
port=sys.argv[1]
base='http://127.0.0.1:'+port
client=u.build_opener(u.ProxyHandler({}))
def chat(body):
    payload={'model':'loyal','seed':521,'temperature':0,'stream':False,'max_tokens':128,'cache_prompt':False,'chat_template_kwargs':{'enable_thinking':False}}
    payload.update(body)
    if payload['chat_template_kwargs'] is None: del payload['chat_template_kwargs']
    req=u.Request(base+'/v1/chat/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    return json.load(client.open(req,timeout=160))
for name,body in [
    ('thinking',{'messages':[{'role':'user','content':'What is 8 multiplied by 7? Return only the two-digit number.'}],'chat_template_kwargs':None,'max_tokens':160}),
    ('tools',{'messages':[{'role':'user','content':'Use get_weather to check weather in Lisbon. Do not answer from memory.'}],'tools':[{'type':'function','function':{'name':'get_weather','description':'Return actual current weather in a specified city','parameters':{'type':'object','properties':{'city':{'type':'string'}},'required':['city']}}}],'max_tokens':80})
]:
    r=chat(body)
    msg=r['choices'][0]['message']
    print(name,'finish:',r['choices'][0]['finish_reason'],'tokens:',r['timings']['predicted_n'],'t/s:',round(r['timings']['predicted_per_second'],2),'content:',repr((msg.get('content') or '')[:40]),'reasoning:',len(msg.get('reasoning_content') or ''),'tools:',[c['function']['name'] for c in msg.get('tool_calls',[])],flush=True)
    assert '56' in msg['content'] if name=='thinking' else len(msg.get('tool_calls',[]))==1 and msg['tool_calls'][0]['function']['name']=='get_weather'
def ask(topic):
    p={'messages':[{'role':'user','content':'Write a precise self-contained technical explanation in English, at least four detailed paragraphs, about '+topic+'. Include a practical example.'}],'max_tokens':128}
    answer=chat(p)
    txt=answer['choices'][0]['message']['content']
    assert len(txt)>20
    return answer['timings']['predicted_n'],answer['timings']['predicted_per_second'],txt[:28]
start=time.monotonic()
with concurrent.futures.ThreadPoolExecutor(4) as pool:
    replies=list(pool.map(ask,['tidal streams','database transactions','solar panels','how snow crystals form']))
elapsed=time.monotonic()-start
assert len(set(x[2] for x in replies))==4
print('four concurrent independent replies', [(x[0],round(x[1],2)) for x in replies], 'aggregate incl prefill', round(sum(x[0] for x in replies)/elapsed,2),'tokens/s',flush=True)
