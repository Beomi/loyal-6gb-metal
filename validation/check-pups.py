"""Check Pack-of-Pups packing against the source format, without downloading weights."""
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llama.cpp"))
from convert_pack_of_pups import LEVELS, pack_expert, pack_lookup


def encode(digits):
    flat = digits.flatten()
    padded = np.pad(flat, (0, -flat.size % 5)).reshape(-1, 5)
    return (padded * (3 ** np.arange(5))).sum(axis=1).astype(np.uint8)


def check_lookup(rng):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "lookup.tern"
        for rows in range(1, 18):
            digits = rng.integers(0, 3, (rows, 128))
            scales = rng.random(rows).astype("<f2")
            path.write_bytes(encode(digits).tobytes() + scales.tobytes())
            packed = pack_lookup(path, rows)
            np.testing.assert_array_equal(packed[:, 26:].view("<f2").flatten(), scales)
            for row in range(rows):
                np.testing.assert_array_equal(packed[row, :26], encode(digits[row]))


def check_expert(rng, width):
    digits = rng.integers(0, 3, (7, width))
    scales = rng.random((7, width//256)).astype("<f2")
    ratios = rng.integers(0, 256, 7*width//16, dtype=np.uint8)
    signs = rng.choice([-1, 1], width)
    packed = pack_expert(encode(digits), scales, ratios, signs)
    np.testing.assert_array_equal(packed[:, 80:].view("<f4").flatten(), scales.flatten())
    np.testing.assert_array_equal(packed[:, 64:80].flatten(), ratios)
    nz = np.unpackbits(packed[:, :32], axis=1, bitorder="little")
    neg = np.unpackbits(packed[:, 32:64], axis=1, bitorder="little")
    folded = nz * (1 - 2*neg.astype(int))
    np.testing.assert_array_equal(folded.reshape(7, width), (digits-1) * signs)

    # Independent Sylvester construction vs. the activation butterfly.
    x = rng.standard_normal(width)
    h = np.ones((1, 1))
    z = x.copy()
    for i in range(9):
        h = np.block([[h, h], [h, -h]])
        pairs = z.reshape(-1, 2, 2**i)
        a, b = pairs[:, 0].copy(), pairs[:, 1].copy()
        pairs[:, 0], pairs[:, 1] = a+b, a-b
    codes = (ratios[:, None] >> np.arange(0, 8, 2)) & 3
    used = np.count_nonzero((digits-1).reshape(-1, 4), axis=1)
    steps = 1 + np.array(LEVELS)[codes.flatten()] / np.sqrt(np.maximum(used, 1))
    factors = np.repeat(scales, 256) * np.repeat(steps, 4)
    w = (digits-1)*signs*factors.reshape(7, width)
    ref = (w.reshape(-1, 512) @ (h/np.sqrt(512))).reshape(7, width) @ x
    got = (folded.flatten()*factors).reshape(7, width) @ (z/np.sqrt(512))
    np.testing.assert_allclose(got, ref, atol=1e-10)


def check_checkpoint(source, outfile):
    """Read actual GGUF bytes, sampling both ends of every input shard."""
    import json
    import gguf
    from safetensors import safe_open

    pack = json.loads((source / "pack.json").read_text())
    model = gguf.GGUFReader(outfile)
    assert model.get_field("general.file_type").contents() == gguf.LlamaFileType.MOSTLY_PUPS
    assert model.get_field("prism.hadamard.block_size").contents() == 512
    folded = set(model.get_field("prism.hadamard.weight_names").contents())
    experts = {t.name for t in model.tensors if t.tensor_type == gguf.GGMLQuantizationType.PUPS}
    assert folded == experts and len(experts) == 80
    data = {t.name: t.data for t in model.tensors}
    table = data["per_layer_token_embd.weight"]
    rows, width = pack["lookup_shape"]
    for i in range(len(pack["lookup"])):
        raw = np.memmap(source / f"lookup/{i:03d}.tern", mode="r", dtype=np.uint8)
        scales = raw[(rows*width+4)//5:].view("<f2")
        for r in (0, 1, 2, 3, 4, rows-1):
            j = r*width + np.arange(width)
            digits = (raw[j//5] // (3 ** (j%5))) % 3
            row = table[i*rows+r]
            np.testing.assert_array_equal(row[:26], encode(digits))
            np.testing.assert_array_equal(row[26:].view("<f2")[0], scales[r])

    for part in range(4):
        trits = safe_open(source / f"experts-{part+1:05d}-of-00004.safetensors", framework="pt")
        steps = safe_open(source / f"expert-steps-{part+1:05d}-of-00004.safetensors", framework="pt")
        for key, (_, _, width) in pack["expert_shapes"].items():
            layer = key.split(".")[3]
            kind = "gate_up" if key.endswith(".gate_up_proj") else "down"
            packed = data[f"blk.{layer}.ffn_{kind}_exps.weight"].reshape(-1, width//256, 84)
            scales = trits.get_tensor(key + ".scale").numpy()
            raw = trits.get_tensor(key + ".trits").numpy()
            ratios = steps.get_tensor(key + ".ratio").numpy().reshape(-1, width//16)
            signs = np.array(pack["signs"][str(width)])
            for r in (0, len(scales)-1):
                block = packed[part*len(scales)+r]
                nz = np.unpackbits(block[:, :32], bitorder="little")
                neg = np.unpackbits(block[:, 32:64], bitorder="little").astype(int)
                j = r*width + np.arange(width)
                digits = (raw[j//5] // (3 ** (j%5))) % 3
                np.testing.assert_array_equal(nz*(1-2*neg), (digits-1)*signs)
                np.testing.assert_array_equal(block[:, 64:80].flatten(), ratios[r])
                np.testing.assert_array_equal(block[:, 80:].view("<f4").flatten(), scales[r])
    print("All expert and lookup shard samples match the checkpoint")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", nargs=2, type=Path, metavar=("SOURCE", "GGUF"))
    args = parser.parse_args()
    rng = np.random.default_rng(42)
    check_lookup(rng)
    for width in (512, 2048):
        check_expert(rng, width)
    print("PUPS packing, signs, rotation and lookup passed")
    if args.checkpoint:
        check_checkpoint(*args.checkpoint)
