#!/usr/bin/env python3
"""Stream LoyalAI/Pack-of-Pups v2 into a text-only Qwen4Exp GGUF."""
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
from conversion.base import LazyTorchTensor
from conversion.qwen4exp import Qwen4ExpTextModel

# Part of the GGML_TYPE_PUPS wire format. Reject other codebooks.
LEVELS = [-0.478715181350708, -0.10835796594619751, 0.3102559745311737, 0.83894282579422]
DIGITS = ((np.arange(243)[:, None] // (3 ** np.arange(5))) % 3).astype(np.uint8)


def pack_expert(codes, scales, ratios, signs):
    """Fold the post-Hadamard signs into the negative bits, without expanding the rotation."""
    width = len(signs)
    count = scales.size * 256
    if not width or width % 512 or count % width or codes.size != (count + 4)//5 or ratios.size * 16 != count:
        raise ValueError("inconsistent expert block sizes")
    if codes.max() >= len(DIGITS):
        raise ValueError("invalid base-3 expert byte")
    digits = DIGITS[codes].reshape(-1)[:count].reshape(-1, width)
    packed = np.empty((scales.size, 84), dtype=np.uint8)
    packed[:, :32] = np.packbits(digits != 1, axis=1, bitorder="little").reshape(-1, 32)
    negative = (digits == 0) ^ (signs < 0)
    packed[:, 32:64] = np.packbits(negative, axis=1, bitorder="little").reshape(-1, 32)
    packed[:, 64:80] = ratios.reshape(-1, 16)
    packed[:, 80:].view("<f4")[:] = scales.reshape(-1, 1)
    return packed


def pack_lookup(path, rows):
    # Source rows cross byte boundaries. Rows 5 apart have the same trit offset.
    size = (rows * 128 + 4)//5
    if rows <= 0 or path.stat().st_size != size + rows * 2:
        raise ValueError(f"bad lookup size: {path}")
    raw = np.memmap(path, mode="r", dtype=np.uint8)
    if raw[:size].max() >= len(DIGITS):
        raise ValueError(f"invalid base-3 lookup byte: {path}")
    out = np.empty((rows, 28), dtype=np.uint8)
    out[:, 26:] = raw[size:].reshape(rows, 2)
    for i in range(min(rows, 5)):
        start, offset = divmod(i * 128, 5)
        dst = out[i::5, :26]
        # Read 27 bytes including at most two bytes of the scale area. The
        # last output byte retains only its first three digits.
        src = np.lib.stride_tricks.sliding_window_view(raw[start:], 27)[::128][:len(dst)]
        shift = 3**offset
        dst[:] = src[:, :-1] // shift + (src[:, 1:] % shift) * (243 // shift)
        dst[:, -1] %= 27
    return out


class PackOfPups(Qwen4ExpTextModel):
    model_arch = gguf.MODEL_ARCH.QWEN4EXP
    no_mtp = True

    def index_tensors(self, remote_hf_model_id=None):
        meta = self.pack = json.loads((self.dir_model / "pack.json").read_text())
        if (meta["format"], meta["version"], meta["levels"]) != ("pack-of-pups", 2, LEVELS):
            raise ValueError("expected Pack-of-Pups v2 with the original step codebook")
        spec = meta["experts"]
        if (spec["scale_group"], spec["step_group"], spec["rotation_block"]) != (256, 4, 512):
            raise ValueError("unsupported expert layout")
        type(self)._original_block_count = self.hparams["text_config"]["num_hidden_layers"]
        expected_files = [f"{stem}-{i:05d}-of-00004.safetensors"
                          for stem in ("expert-steps", "experts") for i in range(1, 5)]
        if sorted(meta["files"]) != sorted(expected_files + [
            "embeddings.safetensors", "shared.safetensors", "small.safetensors",
        ]):
            raise ValueError("expected the complete Pack-of-Pups v2 shard set")
        self.parts = {}
        for name in sorted(meta["files"]):
            shard = safe_open(self.dir_model / name, framework="pt")
            for key in shard.keys():
                self.parts.setdefault(key, []).append(shard)

        tensors = {}
        for key in meta["weight_map"]:
            if key in meta["expert_shapes"] or key in meta["lookup"]:
                continue
            item = self.filter_tensors((key, partial(self.shared_tensor, key)))
            if item is not None:
                tensors[item[0]] = item[1]
        return tensors

    def shared_tensor(self, key):
        if key in self.parts:
            return LazyTorchTensor.from_eager(self.parts[key][0].get_tensor(key))

        def load(name):
            codes = self.parts[name + ".q"][0].get_tensor(name + ".q")
            scales = self.parts[name + ".s"][0].get_tensor(name + ".s")
            weights = codes.view(-1, 128).float().sub_(127)
            weights.mul_(scales.float().clamp_min_(1e-8).view(-1, 1))
            return weights.view(shape).bfloat16()

        shape = tuple(self.pack["shapes"][key])
        return LazyTorchTensor(meta=torch.empty(shape, dtype=torch.bfloat16, device="meta"), args=(key,), func=load)

    def expert_chunks(self, key, shape):
        experts, rows, width = shape
        signs = np.asarray(self.pack["signs"][str(width)])
        if signs.shape != (width,) or not np.all(np.abs(signs) == 1):
            raise ValueError(f"invalid signs for {key}")
        total = 0
        chunks = []
        if len(self.parts[key + ".trits"]) != 4 or len(self.parts[key + ".ratio"]) != 4:
            raise ValueError(f"incomplete expert shards: {key}")
        for part, extra in zip(self.parts[key + ".trits"], self.parts[key + ".ratio"], strict=True):
            height, n = part.get_tensor(key + ".shape").tolist()
            if n != width or part.get_slice(key + ".scale").get_shape() != [height, width//256]:
                raise ValueError(f"bad expert shape: {key}")
            total += height

            def load(part=part, extra=extra):
                return pack_expert(part.get_tensor(key + ".trits").numpy(),
                                   part.get_tensor(key + ".scale").numpy(),
                                   extra.get_tensor(key + ".ratio").numpy(), signs)

            chunks.append(load)
        if total != experts * rows:
            raise ValueError(f"incomplete expert: {key}")
        return gguf.LazyChunkedTensor(chunks, (experts, rows, width//256 * 84), np.uint8)

    def prepare_tensors(self):
        super().prepare_tensors()
        hp = self.hparams
        self.folded = []
        n, d, m = hp["num_experts"], hp["hidden_size"], hp["moe_intermediate_size"]
        for layer in range(self.block_count):
            for proj, kind, shape in [
                ("gate_up_proj", gguf.MODEL_TENSOR.FFN_GATE_UP_EXP, (n, 2*m, d)),
                ("down_proj", gguf.MODEL_TENSOR.FFN_DOWN_EXP, (n, d, m)),
            ]:
                key = f"model.language_model.layers.{layer}.mlp.experts.{proj}"
                if tuple(self.pack["expert_shapes"][key]) != shape:
                    raise ValueError(f"bad expert dimensions: {key}")
                name = self.format_tensor_name(kind, layer)
                self.folded.append(name)
                self.gguf_writer.add_tensor(name, self.expert_chunks(key, shape), raw_dtype=gguf.GGMLQuantizationType.PUPS)

        rows, width = self.pack["lookup_shape"]
        parts = hp["split_ngram_parts"]
        if width != 128 or len(self.pack["lookup"]) != parts:
            raise ValueError("unsupported lookup layout")
        self._ple_row_dim = width
        chunks = []
        for i in range(parts):
            key = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"
            path = f"lookup/{i:03d}.tern"
            if self.pack["lookup"][key] != path:
                raise ValueError(f"unexpected lookup shard for {key}")
            chunks.append(partial(pack_lookup, self.dir_model / path, rows))
        table = gguf.LazyChunkedTensor(chunks, (rows * parts, 28), np.uint8)
        name = self.format_tensor_name(gguf.MODEL_TENSOR.PER_LAYER_TOKEN_EMBD)
        self.gguf_writer.add_tensor(name, table, raw_dtype=gguf.GGMLQuantizationType.PUPS_PLE)
        # The generic converter uses F16 for shared projections only.
        self.ftype = gguf.LlamaFileType.MOSTLY_PUPS

    def add_hadamard_metadata(self):
        writer = self.gguf_writer
        writer.add_prism_hadamard_version(1)
        writer.add_prism_hadamard_block_size(512)
        writer.add_prism_hadamard_transform("normalized-sylvester-walsh-hadamard")
        writer.add_prism_hadamard_axis("input-last-dimension")
        writer.add_prism_hadamard_sign_mode("identity")
        writer.add_prism_hadamard_weight_names(self.folded)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--outfile", type=Path, required=True)
    args = parser.parse_args()
    if args.outfile.exists():
        parser.error(f"{args.outfile} already exists")
    config = json.loads((args.source / "config.json").read_text())
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    tmp = args.outfile.with_name(args.outfile.name + ".part")
    if tmp.exists():
        parser.error(f"{tmp} already exists")
    with torch.inference_mode():
        PackOfPups(args.source, gguf.LlamaFileType.MOSTLY_F16, tmp, hparams=config, model_name="Pack-of-Pups").write()
    tmp.replace(args.outfile)
