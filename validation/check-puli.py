"""Check the GGUF against all Puli v2 source shards without importing model-supplied code."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from safetensors import safe_open

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "llama.cpp/gguf-py"))
import gguf

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("model", type=Path)
args = parser.parse_args()
src = args.source
print("Based on Loyal Puli 30B by Loyal (https://loyal.ai) - checking GGUF bit-mask conversion")
m = gguf.GGUFReader(args.model)
tensors = {t.name: t for t in m.tensors}
assert m.get_field("general.file_type").contents() == gguf.LlamaFileType.MOSTLY_PULI
assert m.get_field("general.architecture").contents() == "muse-glimmer"
assert m.get_field("tokenizer.ggml.eot_token_id").contents() == 200008
assert len([t for t in m.tensors if t.tensor_type == gguf.GGMLQuantizationType.PULI]) == 312
assert sum(t.name.endswith(".puli_d") for t in m.tensors) == 418
assert len(tensors) == 1149
meta = json.loads((src / "pack.json").read_text())
scales = safe_open(src / "scales.st", framework="pt")
gains = np.array([.62, .86, 1.12, 1.48])
mapping = gguf.get_tensor_name_map(gguf.MODEL_ARCH.MUSE_GLIMMER, 52)


def check(file, key, skey, name, channels, heads=0):
    t = tensors[name]
    width, rows = map(int, t.shape)
    d = channels.get_tensor(skey + ".d").float().numpy()
    np.testing.assert_array_equal(tensors[name.removesuffix(".weight") + ".puli_d"].data, d)
    raw = file.get_tensor(key + ".q").numpy()
    s = channels.get_tensor(skey + ".s").numpy()
    for r in (0, 1, 64, rows//2+3, rows-1):
        # Inverse of the Q/K conversion, including the last attention head.
        j = (r//128)*128 + (r%2)*64 + (r%128)//2 if heads else r
        if heads:
            assert rows == heads*128
        if t.tensor_type == gguf.GGMLQuantizationType.PULI:
            idx = j*width + np.arange(width)
            trits = raw[idx//5] // (3 ** (idx%5)) % 3 - 1
            g = file.get_tensor(key + ".g").numpy()[j]
            gi = ((g[:, None] >> np.arange(0, 8, 2)) & 3).flatten()
            scale = np.exp2((s[j].astype(float)-128)/24)*file.get_tensor(key + ".r")[j].item()
            expected = trits * np.repeat(gains[gi], 16) * np.repeat(scale, 128)
            b = t.data[r].reshape(-1, 72)
            mask = b[:, :64].copy().view("<u4").reshape(-1)
            bit = np.arange(16)
            nz = (mask[:, None] >> bit) & 1
            neg = (mask[:, None] >> (bit+16)) & 1
            np.testing.assert_array_equal((nz * (1-2*neg)).flatten(), trits)
            actual_gi = ((b[:, 64:68].flatten()[:, None] >> np.arange(0, 8, 2)) & 3).flatten()
            actual_scale = np.exp2((b[:, 68:70].astype(float)-128)/24)*b[:, 70:].view("<f2")
            actual = (nz * (1-2*neg)).flatten() * np.repeat(gains[actual_gi], 16) * np.repeat(actual_scale, 128)
            np.testing.assert_array_equal(actual_gi, gi)
            np.testing.assert_array_equal(actual_scale.flatten(), scale)
        else:
            if raw.dtype == np.int8:
                values = raw[j].astype(float)
            else:
                bits = 3 if name == "token_embd.weight" else 4
                stream = np.unpackbits(raw[j], bitorder="little").reshape(-1, bits)
                values = (stream * (1 << np.arange(bits))).sum(1) - (2**bits-1)/2
            expected = values * np.repeat(s[j], 64)
            actual = gguf.dequantize(t.data[r:r+1], t.tensor_type).flatten()
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-6)


for i in range(meta["layers"]):
    file = safe_open(src / f"layer-{i:02d}.st", framework="pt")
    for k in file.keys():
        if not k.endswith(".q"):
            continue
        key = k[:-2]
        name = mapping.get_name(f"model.layers.{i}." + key, try_suffixes=(".weight",))
        heads = {"self_attn.k_proj.weight": 2, "self_attn.q_proj.weight": 32}.get(key, 0)
        check(file, key, f"{i}.{key}", name, scales, heads)
    for n in ("input_layernorm", "post_attention_layernorm", "post_feedforward_layernorm", "pre_feedforward_layernorm"):
        name = mapping.get_name(f"model.layers.{i}.{n}.weight", try_suffixes=(".weight",))
        np.testing.assert_array_equal(tensors[name].data, scales.get_tensor(f"{i}.{n}.weight").float().numpy()+1)
for file, key, name in (("embedding", "model.language_model.embed_tokens.weight", "token_embd.weight"),
                        ("head", "lm_head.weight", "output.weight")):
    shard = safe_open(src / (file + ".st"), framework="pt")
    check(shard, key, key, name, shard)
print("Puli GGUF passed: 52 layers, all channel multipliers, sampled rows from 418 matrices")
