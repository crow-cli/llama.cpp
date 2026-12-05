#!/usr/bin/env python3
"""Remap a stock Qwen4-35B-A3B GGUF + LoopCD adapter into the fork's looped layout.

The fork counts layer VISITS in block_count and the per-layer arrays; the core
[core_start, core_end) runs num_passes times. Physical tensors stay named blk.{ip}
and later visits alias them (llama_model_loop_views). The adapter bridges/gates are
appended as global tensors (loop_entry_*, blk.{p}.loop_entry_g{m,s}, blk.{ip}.loop_mix_*).

Usage: PYTHONPATH=gguf-py python3 conversion/remap_qwen4_loop_gguf.py \
    shard1.gguf shard2.gguf loop_adapter_t3.safetensors out.gguf
"""
import json, struct, sys
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType

CORE_START, CORE_END, N_PASS = 12, 28, 3
MIXER = [15, 19, 23, 27]
RANK = 128


def read_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        data = f.read()
    out = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        s, e = v["data_offsets"]
        raw = data[s:e]
        if v["dtype"] == "F32":
            a = np.frombuffer(raw, dtype=np.float32)
        elif v["dtype"] == "BF16":
            a = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            raise ValueError(v["dtype"])
        out[k] = (a.reshape(v["shape"]), v["dtype"])
    return out


def main(shard1, shard2, adapter, dst):
    r1 = GGUFReader(shard1)
    r2 = GGUFReader(shard2)
    arch = r1.fields["general.architecture"].contents()
    prefix = arch + "."

    n_phys = int(r1.fields[prefix + "block_count"].contents())      # 41 (40 trunk + 1 nextn)
    n_core = CORE_END - CORE_START
    # visit -> physical map over ALL layers incl. nextn
    visits = list(range(CORE_START)) + list(range(CORE_START, CORE_END)) * N_PASS + list(range(CORE_END, n_phys))
    n_visit = len(visits)                                            # 73

    kv = {}
    for key, field in r1.fields.items():
        if key == "general.architecture" or key.startswith("GGUF.") or key.startswith("split."):
            continue  # writer manages GGUF.* meta; output is a single combined file (no split.*)
        types = field.types
        if types[0] == GGUFValueType.ARRAY:
            kv[key] = (field.contents(), GGUFValueType.ARRAY, types[-1])
        else:
            kv[key] = (field.contents(), types[0], None)

    kv[prefix + "block_count"] = (n_visit, GGUFValueType.UINT32, None)
    for key in ("attention.recurrent_layers", "attention.compress_ratios"):
        val, vtype, sub = kv[prefix + key]
        assert len(val) == n_phys, f"{key}: {len(val)} != {n_phys}"
        kv[prefix + key] = ([val[p] for p in visits], vtype, sub)
    kv[prefix + "num_loops"]       = (N_PASS, GGUFValueType.UINT32, None)
    kv[prefix + "loop.core_start"] = (CORE_START, GGUFValueType.UINT32, None)
    kv[prefix + "loop.core_end"]   = (CORE_END, GGUFValueType.UINT32, None)

    w = GGUFWriter(dst, arch)
    w.add_custom_alignment(r1.alignment)
    for key, (val, vtype, sub) in kv.items():
        w.add_key_value(key, val, vtype, sub_type=sub)

    # physical tensors (both shards), unchanged
    n_tensors = 0
    for r in (r1, r2):
        for t in r.tensors:
            bs, ts = GGML_QUANT_SIZES[t.tensor_type]
            byte_shape = (*[int(x) for x in t.shape[:0:-1]], int(t.shape[0]) // bs * ts)
            raw = np.frombuffer(t.data, dtype=np.uint8)
            w.add_tensor(t.name, raw, raw_shape=byte_shape, raw_dtype=t.tensor_type)
            n_tensors += 1

    # adapter tensors
    ad = read_safetensors(adapter)
    hc = int(kv[prefix + "hyper_connection.count"][0])
    d = int(kv[prefix + "embedding_length"][0])

    def add_gate(name, a, fold):
        a = a.astype(np.float32).reshape(hc, d)
        if fold:
            a = a + 1.0
        w.add_tensor(name, np.ascontiguousarray(a))

    def add_bridge(name, a):
        # a is W_t [in, out]; ggml mul_mat wants ne=(in,out) -> write transpose [out,in]
        a = a.reshape(a.shape[0], a.shape[1])
        in_, out_ = a.shape
        u = (a.view(np.uint32) >> 16).astype(np.uint16) if a.dtype == np.float32 else a.astype(np.uint16)
        ut = np.ascontiguousarray(u.T)                               # [out, in] uint16 (BF16 bits)
        raw = ut.view(np.uint8).reshape(-1)
        w.add_tensor(name, raw, raw_shape=(out_, in_ * 2), raw_dtype=GGMLQuantizationType.BF16)

    n_ad = 0
    for k, (a, dt) in ad.items():
        if k == "workspace_entry.entry_a_t":
            add_bridge("loop_entry_a.weight", a); n_ad += 1
        elif k == "workspace_entry.entry_b_t":
            add_bridge("loop_entry_b.weight", a); n_ad += 1
        elif k == "workspace_entry.norm_a.weight":
            add_gate("loop_entry_norm_a.weight", a, True); n_ad += 1
        elif k == "workspace_entry.norm_s.weight":
            add_gate("loop_entry_norm_s.weight", a, True); n_ad += 1
        elif k.startswith("pass.") and k.endswith(".workspace_entry.gm"):
            p = int(k.split(".")[1]); add_gate(f"blk.{p}.loop_entry_gm.weight", a, False); n_ad += 1
        elif k.startswith("pass.") and k.endswith(".workspace_entry.gs_tanh"):
            p = int(k.split(".")[1]); add_gate(f"blk.{p}.loop_entry_gs.weight", a, False); n_ad += 1
        elif k.startswith("mixer.") and k.endswith(".mix_a_t"):
            ip = int(k.split(".")[1]); add_bridge(f"blk.{ip}.loop_mix_a.weight", a); n_ad += 1
        elif k.startswith("mixer.") and k.endswith(".mix_b_t"):
            ip = int(k.split(".")[1]); add_bridge(f"blk.{ip}.loop_mix_b.weight", a); n_ad += 1
        elif k.startswith("mixer.") and k.endswith(".norm.weight"):
            ip = int(k.split(".")[1]); add_gate(f"blk.{ip}.loop_mix_norm.weight", a, True); n_ad += 1
        elif k.startswith("pass.") and ".mixer." in k and k.endswith(".gamma"):
            parts = k.split("."); p = int(parts[1]); ip = int(parts[3])
            add_gate(f"blk.{ip}.loop_mix_gamma.{p}.weight", a, False); n_ad += 1
        elif k.startswith("pass.") and ".mixer." in k and k.endswith(".one_plus_dkappa"):
            parts = k.split("."); p = int(parts[1]); ip = int(parts[3])
            add_gate(f"blk.{ip}.loop_mix_dkappa.{p}.weight", a, False); n_ad += 1
        else:
            raise ValueError(f"unmapped adapter tensor {k}")

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    print(f"physical tensors={n_tensors} adapter tensors={n_ad} visits={n_visit} (block_count {n_phys}->{n_visit})")
    print(f"passes={N_PASS} core=[{CORE_START},{CORE_END}) -> {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
