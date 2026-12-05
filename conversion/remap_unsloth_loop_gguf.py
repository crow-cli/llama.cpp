#!/usr/bin/env python3
"""Remap an unsloth Inkling-2 loop GGUF to the fork's loop tensor layout.

unsloth names the per-core-layer message gates blk.N.loop_{q,k,v,ffn}_ctrl_*
and stores one blk.N.loop_msg_query [d, 4] per layer; this fork expects
blk.N.loop_{attn,k,v,mlp}_* plus two global cross-pass queries [d, 2*n_core]
(rows interleaved per layer: (attn, mlp) and (k, v), see conversion/inkling2.py).
The loop KV keys also differ (loop.count/start/end vs num_loops/loop.core_*).

Usage: PYTHONPATH=gguf-py python3 conversion/remap_unsloth_loop_gguf.py in.gguf out.gguf
"""
import re
import sys

import numpy as np

from gguf import GGUFReader, GGUFWriter, GGUFValueType
from gguf.constants import GGML_QUANT_SIZES

KV_RENAME = {
    "loop.count": "num_loops",
    "loop.start": "loop.core_start",
    "loop.end":   "loop.core_end",
}
CTRL = {"q": "attn", "k": "k", "v": "v", "ffn": "mlp"}


def main(src: str, dst: str) -> None:
    r = GGUFReader(src)
    arch = r.fields["general.architecture"].contents()
    prefix = arch + "."

    kv = {}
    for key, field in r.fields.items():
        if key == "general.architecture":
            continue
        short = key[len(prefix):] if key.startswith(prefix) else key
        new_key = prefix + KV_RENAME.get(short, short) if key.startswith(prefix) else key
        types = field.types
        if types[0] == GGUFValueType.ARRAY:
            kv[new_key] = (field.contents(), GGUFValueType.ARRAY, types[-1])
        else:
            kv[new_key] = (field.contents(), types[0], None)

    n_pass = int(kv[prefix + "num_loops"][0])
    start = int(kv[prefix + "loop.core_start"][0])
    end = int(kv[prefix + "loop.core_end"][0])
    d = int(kv[prefix + "embedding_length"][0])
    assert n_pass > 1 and end > start, "not a looped Inkling GGUF"

    # the fork counts layer visits in block_count and the per-layer arrays; the
    # tensors stay physical (every visit aliases its physical layer's weights)
    n_phys = int(kv[prefix + "block_count"][0])
    visits = list(range(start)) + list(range(start, end)) * n_pass + list(range(end, n_phys))
    kv[prefix + "block_count"] = (len(visits), GGUFValueType.UINT32, None)
    for key in ("attention.head_count", "attention.head_count_kv", "attention.sliding_window_pattern"):
        val, vtype, sub = kv[prefix + key]
        assert len(val) == n_phys, f"{key}: expected {n_phys} entries"
        kv[prefix + key] = ([val[p] for p in visits], vtype, sub)

    tensors = {t.name: t for t in r.tensors}
    msg = {}
    for i in range(start, end):
        t = tensors[f"blk.{i}.loop_msg_query.weight"]
        assert list(t.shape) == [d, 4], f"unexpected msg_query shape {t.shape}"
        msg[i] = np.frombuffer(bytes(t.data), dtype=np.float32).reshape(4, d)

    # global queries: row 2i = tap a of layer i, row 2i+1 = tap b (ggml [d, 2*n_core])
    n_core = end - start
    res = np.empty((2 * n_core, d), dtype=np.float32)
    kvq = np.empty((2 * n_core, d), dtype=np.float32)
    for j, i in enumerate(range(start, end)):
        res[2 * j], res[2 * j + 1] = msg[i][0], msg[i][3]
        kvq[2 * j], kvq[2 * j + 1] = msg[i][1], msg[i][2]

    w = GGUFWriter(dst, arch)
    w.add_custom_alignment(r.alignment)
    for key, (val, vtype, sub) in kv.items():
        w.add_key_value(key, val, vtype, sub_type=sub)

    pat = re.compile(r"blk\.(\d+)\.loop_(q|k|v|ffn)_ctrl_(down|gain|forget)\.weight")
    n_renamed = 0
    for t in r.tensors:
        if t.name.endswith(".loop_msg_query.weight"):
            continue
        m = pat.fullmatch(t.name)
        name = t.name
        if m:
            name = f"blk.{m.group(1)}.loop_{CTRL[m.group(2)]}_{m.group(3)}.weight"
            n_renamed += 1
        bs, ts = GGML_QUANT_SIZES[t.tensor_type]
        # t.shape is ggml order (ne[0] first); the writer wants numpy-order byte shapes
        byte_shape = (*[int(x) for x in t.shape[:0:-1]], int(t.shape[0]) // bs * ts)
        raw = np.frombuffer(bytes(t.data), dtype=np.uint8)
        w.add_tensor(name, raw, raw_shape=byte_shape, raw_dtype=t.tensor_type)

    w.add_tensor("loop_res_query.weight", res)
    w.add_tensor("loop_kv_res_query.weight", kvq)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    print(f"remapped {n_renamed} gate tensors, fused {n_core} msg queries -> 2 global queries")
    print(f"passes={n_pass} core=[{start},{end}) d={d} -> {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
