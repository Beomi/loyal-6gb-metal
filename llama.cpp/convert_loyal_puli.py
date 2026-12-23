#!/usr/bin/env python3
"""Convert Loyal Puli glimmer-ternary-v2 without a 56 GB intermediate checkpoint."""
from __future__ import annotations

import argparse
import json
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).parent / "gguf-py"))
import gguf
from conversion.muse_glimmer import MuseGlimmerModel

CREDIT = "Based on Loyal Puli 30B by Loyal (https://loyal.ai)"
DIGITS = ((np.arange(243)[:, None] // (3 ** np.arange(5))) % 3).astype(np.uint8)
QT = gguf.GGMLQuantizationType


def pack_puli(codes, scales, gains, row_scale):
    rows, groups = scales.shape
    count = rows * groups * 128
    if (groups % 2 or codes.size != (count + 4)//5 or gains.shape != (rows, groups*2)
            or row_scale.shape != (rows, 1) or codes.max() >= 243):
        raise ValueError("invalid Puli ternary block layout")
    trits = DIGITS[codes].reshape(-1)[:count].reshape(rows, -1, 256)
    out = np.empty((rows, groups//2, 72), dtype=np.uint8)
    # Each word contains a nonzero mask and a negative mask for 16 inputs.
    masks = out[:, :, :64].reshape(rows, groups//2, 16, 4)
    for col, bits in ((0, trits != 1), (2, trits == 0)):
        masks[:, :, :, col:col+2] = np.packbits(bits, axis=2, bitorder="little").reshape(rows, -1, 16, 2)
    out[:, :, 64:68] = gains.reshape(rows, -1, 4)
    out[:, :, 68:70] = scales.reshape(rows, -1, 2)
    out[:, :, 70:].view("<f2")[:] = row_scale[:, :, None]
    return out.reshape(rows, -1)


def pack_table(q, scales, kind):
    """Recode groups of 64 to two GGML groups of 32, retaining the original zero point."""
    rows = q.shape[0]
    d = np.repeat(scales.reshape(-1), 2)
    out = np.empty((d.size, gguf.GGML_QUANT_SIZES[kind][1]), np.uint8)
    if kind == QT.Q8_0:
        out[:, :2].view("<f2")[:, 0] = d
        out[:, 2:] = q.view(np.uint8).reshape(-1, 32)
    else:
        # 3-bit codes minus 3.5 and 4-bit codes minus 7.5 become odd signed integers.
        out[:, :2].view("<f2")[:, 0] = d * 0.5
        if kind == QT.Q4_0:
            z = q.reshape(-1, 3).astype(np.uint32)
            word = z[:, 0] | (z[:, 1] << 8) | (z[:, 2] << 16)
            codes = ((word[:, None] >> np.arange(0, 24, 3, dtype=np.uint32)) & 7).astype(np.uint8)
        elif kind == QT.Q5_0:
            codes = np.stack((q & 15, q >> 4), axis=-1)
        else:
            raise ValueError(kind)
        codes = codes.reshape(-1, 32)*2 + 1
        if kind == QT.Q5_0:
            out[:, 2:6] = np.packbits(codes >> 4, axis=1, bitorder="little")
        out[:, -16:] = (codes[:, :16] & 15) | (codes[:, 16:] << 4)
    return out.reshape(rows, -1)


def unpermute(a, heads):
    return a.reshape(heads, 2, -1, a.shape[1]).transpose(0, 2, 1, 3).reshape(a.shape)


class Puli(MuseGlimmerModel):
    model_arch = gguf.MODEL_ARCH.MUSE_GLIMMER

    def index_tensors(self, remote_hf_model_id=None):
        # These .st shards split each matrix across several arrays and files.
        return {}

    def prepare_tensors(self):
        meta = json.loads((self.dir_model / "pack.json").read_text())
        if (meta["format"], meta["layers"], self.block_count) != ("glimmer-ternary-v2", 52, 52):
            raise ValueError("expected the 52-layer Loyal Puli glimmer-ternary-v2 pack")
        self.scales = safe_open(self.dir_model / "scales.st", framework="pt")
        self.ternary_count = 0
        self.matrix_count = 0
        for name, key in [("embedding", "model.language_model.embed_tokens.weight"), ("head", "lm_head.weight")]:
            file = safe_open(self.dir_model / (name + ".st"), framework="pt")
            self.add_projection(file, file, key, key, "token_embd.weight" if name == "embedding" else "output.weight")
            if name == "head":
                self.gguf_writer.add_tensor("output_norm.weight",
                                            file.get_tensor("model.language_model.norm.weight").float().numpy())
        for i in range(self.block_count):
            file = safe_open(self.dir_model / f"layer-{i:02}.st", framework="pt")
            for name in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                         "post_feedforward_layernorm"):
                key = name + ".weight"
                data = self.scales.get_tensor(f"{i}.{key}").float().numpy()
                self.gguf_writer.add_tensor(self.map_tensor_name(f"model.layers.{i}.{key}"), data + 1)
            for name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj",
                         "self_attn.o_proj", "mlp.up_proj", "mlp.gate_proj", "mlp.down_proj"):
                key = name + ".weight"
                target = self.map_tensor_name(f"model.layers.{i}.{key}")
                self.add_projection(file, self.scales, key, f"{i}.{key}", target)
            for letter, factor in (("q", self.hparams["qk_scale_factor"]), ("k", 1.0)):
                self.gguf_writer.add_tensor(f"blk.{i}.attn_{letter}_norm.weight",
                                            np.full(self.hparams["head_dim"], factor, np.float32))
        if self.ternary_count != 312 or self.matrix_count != 418:
            raise ValueError("incomplete Puli checkpoint")
        self.gguf_writer.add_description(CREDIT + ". Repacked ternary masks and GGML lookup/output blocks.")
        if not (self.dir_model / "README.md").exists():
            self.gguf_writer.add_license_link("https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/main/LICENSE-NAL.txt")

    def add_projection(self, file, scales, key, skey, target):
        if any(key + suffix in file.keys() for suffix in (".A", ".B")):
            raise ValueError(f"unsupported low-rank correction: {key}")
        d = scales.get_tensor(skey + ".d").float().numpy()
        if d.ndim != 1 or d.size % 512 or not np.isfinite(d).all():
            raise ValueError(f"invalid input multiplier for {key}")
        self.gguf_writer.add_tensor(target.removesuffix(".weight") + ".puli_d", d)
        rows, groups = scales.get_slice(skey + ".s").get_shape()
        is_ternary = key + ".g" in file.keys()
        if is_ternary:
            kind = QT.PULI
            self.ternary_count += 1
        elif key.endswith("embed_tokens.weight"):
            kind = QT.Q4_0
        elif file.get_slice(key + ".q").get_dtype() == "I8":
            kind = QT.Q8_0
        else:
            kind = QT.Q5_0
        self.matrix_count += 1
        if groups * (128 if is_ternary else 64) != d.size:
            raise ValueError(f"unexpected group size for {key}")

        def load(start, end):
            s = scales.get_slice(skey + ".s")[start:end].numpy()
            if is_ternary:
                data = pack_puli(file.get_tensor(key + ".q").numpy(), s, file.get_tensor(key + ".g").numpy(),
                                 file.get_tensor(key + ".r").numpy())
            else:
                data = pack_table(file.get_slice(key + ".q")[start:end].numpy(), s, kind)
            if key == "self_attn.q_proj.weight":
                data = unpermute(data, self.hparams["num_attention_heads"])
            if key == "self_attn.k_proj.weight":
                data = unpermute(data, self.hparams["num_key_value_heads"])
            return data

        chunk = rows if is_ternary else 1024
        chunks = [partial(load, start, min(start + chunk, rows)) for start in range(0, rows, chunk)]
        shape = gguf.quant_shape_to_byte_shape((rows, d.size), kind)
        self.gguf_writer.add_tensor(target, gguf.LazyChunkedTensor(chunks, shape, np.uint8), raw_dtype=kind)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--outfile", type=Path, required=True)
    args = parser.parse_args()
    tmp = args.outfile.with_name(args.outfile.name + ".part")
    if args.outfile.exists() or tmp.exists():
        parser.error("output or partial file already exists")
    config = json.loads((args.source / "config.json").read_text())
    print(CREDIT + " - GGUF bit-mask conversion", flush=True)
    with torch.inference_mode():
        Puli(args.source, gguf.LlamaFileType.MOSTLY_PULI, tmp, hparams=config, model_name="Loyal Puli 30B").write()
    tmp.replace(args.outfile)
