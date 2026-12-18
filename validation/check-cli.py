"""Check CLI message routing offline, without access to a login or running model."""
import json
import runpy
from pathlib import Path

root = Path(__file__).resolve().parents[1]
bridge = runpy.run_path(str(root/'cli/loyal-cli.py'))
assert bridge['UPSTREAM'] == ('127.0.0.1', 18080)
normalize = bridge['normalize']
user = {'role': 'user', 'content': 'question'}
system = {'role': 'system', 'content': [{'type': 'text', 'text': 'guidance'}]}
dev = {'role': 'developer', 'content': [{'type': 'input_text', 'text': 'instructions'}]}
tool = {'type': 'function_call_output', 'call_id': 'test', 'output': 'result'}
args = {'instructions': 'base', 'input': [dev, user, system, tool], 'stream': True}
out = normalize('/v1/responses', args)
assert out['instructions'] == 'base\n\ninstructions\n\nguidance'
assert out['input'] == [user, tool] and out['stream']
args = {'system': [{'type': 'text', 'text': 'base'}], 'messages': [user, system]}
out = normalize('/v1/messages', args)
assert out['system'] == 'base\n\nguidance' and out['messages'] == [user]
model = json.loads((root/'cli/loyal-model.json').read_text())['models'][0]
assert model['slug'] == 'loyal' and model['context_window'] == 262144
print('CLI role normalization and model catalog passed')
