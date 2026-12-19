#!/usr/bin/env python3
"""Plan how a model is placed over several (possibly unequal) Tesla V100s.

    python3 scripts/gpu_plan.py --model qwen38-flash-next --quant IQ3_S --gpus 32,16,16,16
    python3 scripts/gpu_plan.py --gguf models/X-00001-of-00003.gguf --gpus auto --ctx 262144
    python3 scripts/gpu_plan.py ... --format flags      # only the serve.sh flags, for --plan

Reads the real tensor sizes from a GGUF (all shards, header only) when one is given; otherwise uses
built-in model shapes and quant sizes, marked "estimate". No third-party packages.

What it decides
  * whether the model fits the biggest card alone (fastest single-stream: no hand-offs),
  * a layer split (-sm layer) with exact per-card layer counts, the big card last (it also holds
    the output head and the MTP drafter), every card filled to the same fraction so the headroom
    is even, and the KV cache of each attention layer charged to the card that owns the layer,
  * whether tensor parallelism (-sm tensor) fits: it splits every tensor evenly, so the smallest
    card bounds it,
  * per-step PCIe traffic for each strategy on the links you have (x16 / x8, Gen3).

Numbers marked "calibrated" come from single-V100 Qwen4 measurements in this repo (README, Wave 7F).
They are planning figures, not multi-GPU measurements.
"""
import argparse
import glob
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys

GiB = 1024 ** 3

# ---------------------------------------------------------------- built-in model shapes
# sizes: GiB of weights that go on GPUs (everything except token_embd and the n-gram / PLE table)
# for quants we have numbers for; others are scaled from "bits" (effective bits per weight) and
# flagged as estimates. kv_q / kv_u: KV bytes per token per attention layer: K+V at f16 (2 KV heads x
# 256 x 2) and the rest that does not shrink with --kv-type (indexer keys, k-pool), fitted so Qwen4 at
# 448K q8_0 lands on the measured 32,068 MiB (README). Note the README's "GiB" columns are MiB / 1000.
MODELS = {
    "qwen4-35b-a3b": dict(
        title="Qwen4-35B-A3B + MTP", n_layer=40, attn_every=4, hidden=2048, hidden_assumed=True,
        experts=256, top_k=8, params_b=35.4, expert_frac=0.923, host_table_gib=11.5, host_table="PLE (per_layer_token_embd)", table_lookups=48,
        mtp_gib=1.1, output_gib=0.6, draft_tokens=2, accept=2.4,
        kv_q=2 * 2 * 256 * 2, kv_u=1013, gdn_state_mib=6.0,
        sizes={"UD-IQ4_XS": 21.19}, bits={"UD-IQ4_XS": 4.46, "UD-Q4_K_XL": 4.9, "UD-Q5_K_XL": 5.7, "UD-Q6_K_XL": 6.6, "Q8_0": 8.5},
        default_quant="UD-IQ4_XS", profile="qwen4", default_kv="f16", max_ctx=1048576, native_ctx=1048576),
    "qwen38-27b": dict(
        title="Qwen3.8-27B + DSpine", n_layer=64, attn_every=4, hidden=5120, hidden_assumed=True,
        experts=0, top_k=0, params_b=27.0, expert_frac=0.0, host_table_gib=0.0, host_table=None, table_lookups=0,
        mtp_gib=1.1, output_gib=0.8, draft_tokens=15, accept=5.5,
        kv_q=2 * 4 * 256 * 2, kv_u=0, gdn_state_mib=8.0,
        sizes={"UD-Q4_K_XL": 16.2}, bits={"UD-Q4_K_XL": 4.9, "UD-Q5_K_XL": 5.7, "UD-Q6_K_XL": 6.6, "Q8_0": 8.5},
        default_quant="UD-Q4_K_XL", profile="qwen38", default_kv="q8_0", max_ctx=262144, native_ctx=262144),
    "qwen38-flash-next": dict(
        title="Qwen3.8-Flash-Next (125B-A6B, 512 experts)", n_layer=48, attn_every=4, hidden=2560, hidden_assumed=False,
        experts=512, top_k=10, params_b=129.0, expert_frac=0.94, host_table_gib=27.0, host_table="n-gram embedding (29 GB)", table_lookups=9,
        mtp_gib=0.0, output_gib=0.9, draft_tokens=3, accept=2.8,
        kv_q=2 * 2 * 256 * 2, kv_u=1013, gdn_state_mib=6.0,
        sizes={"Q2_0": 35.0, "IQ2_XS": 36.5, "IQ3_XXS": 43.8, "IQ3_S": 51.0, "UD-IQ4_XS": 67.1, "Q8_0": 126.7},
        bits={"Q2_0": 2.33, "IQ2_XS": 2.43, "IQ3_XXS": 3.06, "IQ3_S": 3.44, "UD-IQ4_XS": 4.46, "UD-Q4_K_XL": 4.9, "Q8_0": 8.5},
        default_quant="IQ3_S", profile="flashnext", default_kv="f16", max_ctx=1048576, native_ctx=262144),
    "deepseek-v4.1-flash": dict(
        title="DeepSeek-V4.1-Flash-1214 (384 experts, DSpark, Engram on NVMe)", n_layer=40, attn_every=1, hidden=5120, hidden_assumed=False,
        experts=384, top_k=6, params_b=552.0, expert_frac=0.925, host_table_gib=103.0, host_table="Engram (110.6 GB)", table_lookups=6,
        default_table="nvme", mtp_gib=0.0, output_gib=0.8, draft_tokens=5, accept=3.4,
        kv_q=512, kv_u=64, gdn_state_mib=0.0,
        sizes={"ISTA-DAS-Coder": 67.1, "1.75bpw": 112.4, "2.00bpw": 128.7, "2.25bpw": 144.5, "UD-Q2_K_XL": 165.0},
        bits={"ISTA-DAS-Coder": 1.45, "1.75bpw": 1.75, "2.00bpw": 2.00, "2.25bpw": 2.25, "UD-Q2_K_XL": 2.55},
        default_quant="ISTA-DAS-Coder", profile="deepseek41", default_kv="f16", max_ctx=1048576, native_ctx=1048576),
    "nemochonk-nano-95b": dict(
        title="NemoChonk-Nano-95B-A7B (Mistral 5 Nano: 40 blk, 512E MXFP4, MQA GQA=16, 4H FP8 DSA, 3-tok MTP)",
        n_layer=40, attn_every=5, attn_layers=8, hidden=3072, hidden_assumed=False, streams=3,
        experts=512, top_k=10, params_b=95.2, expert_frac=0.81, host_table_gib=0.0, host_table=None, table_lookups=0,
        mtp_gib=3.53, output_gib=1.6, draft_tokens=3, accept=2.8,
        kv_q=2 * 1 * 256 * 2, kv_u=256, gdn_state_mib=6.0,
        # Real-world sizes from unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF and
        # AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF (converted from decimal GB to GiB).
        sizes={
            "IQ1_S": 21.9, "IQ2_S": 26.8, "IQ2_XXS": 27.0, "IQ2_M": 32.3,
            "Q3_K_M": 44.3, "UD-Q4_K_XL": 49.7, "MXFP4_MOE": 49.7, "MXFP4": 49.7,
            "UD-Q8_K_XL": 54.0, "Q4_K_M": 55.0, "IQ3_S": 44.0, "IQ2_XS": 32.0,
        },
        bits={
            "IQ1_S": 1.97, "IQ2_S": 2.41, "IQ2_XXS": 2.43, "IQ2_M": 2.91,
            "Q3_K_M": 3.99, "UD-Q4_K_XL": 4.48, "MXFP4_MOE": 4.48, "MXFP4": 4.48,
            "UD-Q8_K_XL": 4.87, "Q4_K_M": 4.96, "IQ3_S": 3.44, "IQ2_XS": 2.43, "Q8_0": 8.5,
        },
        default_quant="UD-Q4_K_XL", profile="nemochonk-nano", default_kv="f16", max_ctx=1048576, native_ctx=1048576),
    "nemochonk-flash-422b": dict(
        title="NemoChonk-Flash-422B-A24B (Mistral 5 Flash: 52 blk, 512E MXFP4, MQA GQA=32, 8H FP8 DSA, 3-tok MTP)",
        n_layer=52, attn_every=4, attn_layers=12, hidden=5632, hidden_assumed=False, streams=3,
        experts=512, top_k=10, params_b=422.0, expert_frac=0.89, host_table_gib=0.0, host_table=None, table_lookups=0,
        mtp_gib=6.8, output_gib=2.9, draft_tokens=3, accept=2.8,
        kv_q=2 * 1 * 256 * 2, kv_u=256, gdn_state_mib=10.0,
        sizes={"MXFP4": 240.0, "IQ3_S": 184.0, "IQ2_XS": 136.0, "IQ1_M": 102.0},
        bits={"MXFP4": 4.5, "IQ3_S": 3.44, "IQ2_XS": 2.43, "IQ1_M": 1.85, "Q8_0": 8.5},
        default_quant="MXFP4", profile="nemochonk-flash", default_kv="f16", max_ctx=1048576, native_ctx=1048576),
}
# Not released when this was written: assume the Flash-Next shape and re-run with --gguf when it ships.
MODELS["qwen4-flash-next"] = dict(MODELS["qwen38-flash-next"], title="Qwen4-Flash-Next (assumed Flash-Next shape)", assumed=True)

V100_HBM_GBS = 800          # practical HBM2 read bandwidth (README: 750-840 GB/s)
PCIE_GBS = {(3, 16): 12.0, (3, 8): 6.0, (3, 4): 3.0, (2, 16): 6.0, (2, 8): 3.0}
KPOOL_MIB_448K = 3.21       # pool_cells + pool_idxs + pool_mask per step at 448K (README, Wave 7)
NVME_FAULT_US = 100         # one 4 KiB random read that misses the page cache (planning figure)
HOP_US = 30                 # one stage hand-off over PCIe incl. stream sync (planning figure)
ALLREDUCE_US = {"p2p": 20, "host": 40}   # small-message all-reduce over 4 PCIe V100s (planning figure)


# ---------------------------------------------------------------- GGUF header reader

GGUF_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class Reader:
    def __init__(self, f):
        self.f = f

    def read(self, fmt):
        n = struct.calcsize(fmt)
        b = self.f.read(n)
        if len(b) != n:
            raise ValueError("truncated GGUF header")
        return struct.unpack(fmt, b)[0]

    def string(self):
        n = self.read("<Q")
        if n > 1 << 24:
            raise ValueError("GGUF string too long")
        return self.f.read(n).decode("utf-8", "replace")

    def value(self, t):
        if t in GGUF_SCALAR:
            return self.read(GGUF_SCALAR[t])
        if t == 8:
            return self.string()
        if t == 9:
            it, n = self.read("<I"), self.read("<Q")
            if it == 8:
                return [self.string() for _ in range(n)]
            if it in GGUF_SCALAR:
                size = struct.calcsize(GGUF_SCALAR[it])
                if n > 4096:  # big arrays (vocab scores, token types): skip, we never need them
                    self.f.seek(n * size, 1)
                    return f"<array of {n}>"
                return [self.read(GGUF_SCALAR[it]) for _ in range(n)]
            raise ValueError(f"unsupported GGUF array type {it}")
        raise ValueError(f"unsupported GGUF value type {t}")


def read_gguf(path):
    """Return (kv dict, [(name, shape, type, size_bytes)]) for one GGUF file, header only."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        r = Reader(f)
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        version = r.read("<I")
        if version < 2:
            raise ValueError(f"{path}: GGUF v{version} is too old")
        n_tensors, n_kv = r.read("<Q"), r.read("<Q")
        kv = {}
        for _ in range(n_kv):
            k = r.string()
            kv[k] = r.value(r.read("<I"))
        infos = []
        for _ in range(n_tensors):
            name = r.string()
            nd = r.read("<I")
            shape = [r.read("<Q") for _ in range(nd)]
            infos.append([name, shape, r.read("<I"), r.read("<Q")])
        align = int(kv.get("general.alignment", 32))
        data_start = (f.tell() + align - 1) // align * align
    # sizes from the offsets: works for every quant type, including ones newer than this script
    order = sorted(range(len(infos)), key=lambda i: infos[i][3])
    for j, i in enumerate(order):
        end = infos[order[j + 1]][3] if j + 1 < len(order) else size - data_start
        infos[i][3] = max(0, end - infos[i][3])
    return kv, [tuple(t) for t in infos]


def shards_of(path):
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", path)
    if not m:
        return [path]
    return sorted(glob.glob(path[:m.start()] + "-*-of-" + m.group(2) + ".gguf"))


def model_from_gguf(path):
    kv, tensors = {}, []
    files = shards_of(path)
    for p in files:
        k, t = read_gguf(p)
        kv.update(k)
        tensors += t
    arch = kv.get("general.architecture", "?")
    g = lambda key, d=None: kv.get(f"{arch}.{key}", d)
    layers = {}
    out = dict(title=kv.get("general.name", os.path.basename(path)), arch=arch, files=len(files),
               host_table_gib=0.0, output_gib=0.0, mtp_gib=0.0, cpu_gib=0.0, exact=True)
    for name, shape, typ, nbytes in tensors:
        m = re.match(r"blk\.(\d+)\.(.+)", name)
        if re.search(r"per_layer_token_embd|ngram|engram", name):
            out["host_table_gib"] += nbytes / GiB
        elif name.startswith("token_embd"):
            out["cpu_gib"] += nbytes / GiB          # llama.cpp keeps the input layer on the CPU
        elif m:
            L = layers.setdefault(int(m.group(1)), {"dense": 0, "experts": 0, "attn": False})
            L["experts" if "_exps" in m.group(2) else "dense"] += nbytes
            if re.match(r"attn_(k|q|kv|k_b)\b|attn_k\.|attn_q\.|indexer", m.group(2)):
                L["attn"] = True
        else:
            out["output_gib"] += nbytes / GiB      # output head, output norm, misc globals
    n_kv_heads = g("attention.head_count_kv", 2)
    if isinstance(n_kv_heads, list):
        n_kv_heads = max(n_kv_heads) or 2
    k_len = g("attention.key_length", 256)
    v_len = g("attention.value_length", k_len)
    n_exp = g("expert_count", 0)
    is_nemochonk = (arch == "nemochonk")
    out.update(layers=[layers[i] for i in sorted(layers)], hidden=g("embedding_length", 2048), hidden_assumed=False,
               experts=n_exp, top_k=g("expert_used_count", 0), n_layer=len(layers),
               kv_q=n_kv_heads * (k_len + v_len) * 2,
               kv_u=256 if is_nemochonk else (1013 if n_exp else 0),
               gdn_state_mib=(10.0 if is_nemochonk and g("embedding_length", 0) >= 4096 else 6.0),
               streams=3 if is_nemochonk else 4,
               default_kv="f16" if is_nemochonk else "q8_0",
               draft_tokens=3 if is_nemochonk else 2, accept=2.8 if is_nemochonk else 2.4,
               max_ctx=int(g("context_length", 1048576 if is_nemochonk else 262144)),
               native_ctx=int(g("context_length", 1048576 if is_nemochonk else 262144)),
               # rows read from the table per step: per-layer tables (PLE) once per layer, n-gram tables once
               table_lookups=48 if any("per_layer_token_embd" in t[0] for t in tensors) else (9 if out["host_table_gib"] else 0))
    return out


def model_from_preset(name, quant):
    p = dict(MODELS[name])
    quant = quant or p["default_quant"]
    if quant in p["sizes"]:
        total, exact_size = p["sizes"][quant], True
    elif quant in p["bits"]:
        base_q = next(q for q in p["sizes"] if q in p["bits"])
        total, exact_size = p["sizes"][base_q] * p["bits"][quant] / p["bits"][base_q], False
    else:
        raise SystemExit(f"unknown quant {quant} for {name}; known: {', '.join(sorted(set(p['sizes']) | set(p['bits'])))}")
    per_layer = (total - p["output_gib"] - p["mtp_gib"]) * GiB / p["n_layer"]
    attn_cap = p.get("attn_layers", p["n_layer"])
    attn_so_far = 0
    layers = []
    for i in range(p["n_layer"]):
        is_attn = ((i % p["attn_every"]) == p["attn_every"] - 1) and (attn_so_far < attn_cap)
        if is_attn:
            attn_so_far += 1
        layers.append({"dense": per_layer * (1 - p["expert_frac"]), "experts": per_layer * p["expert_frac"], "attn": is_attn})
    p["layers"] = layers
    p.update(quant=quant, exact=False, size_known=exact_size, cpu_gib=0.0)
    return p


# ---------------------------------------------------------------- GPUs

def detect_gpus():
    if not shutil.which("nvidia-smi"):
        raise SystemExit("--gpus auto needs nvidia-smi; give sizes instead, e.g. --gpus 32,16,16,16")
    q = "index,name,memory.total,memory.used,pcie.link.gen.max,pcie.link.width.max,power.limit,pci.bus_id"
    out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=10).stdout
    gpus = []
    for line in out.strip().splitlines():
        v = [x.strip() for x in line.split(",")]
        num = lambda s, d: float(s) if re.fullmatch(r"[0-9.]+", s) else d
        gpus.append(dict(index=int(v[0]), name=v[1], total_gib=num(v[2], 0) / 1024, used_gib=num(v[3], 0) / 1024,
                         gen=int(num(v[4], 3)), width=int(num(v[5], 16)), power=num(v[6], 0), bus=v[7]))
    return gpus, detect_p2p()


def detect_p2p():
    """'p2p' when every GPU pair shares a PCIe switch (PIX/PXB) or NVLink, else 'host'."""
    try:
        out = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return "host"
    rows = [l.split() for l in out.splitlines() if re.match(r"\s*GPU\d+\s", l)]
    links = {c for r in rows for c in r[1:len(rows) + 1] if c != "X"}
    return "p2p" if links and links <= {"PIX", "PXB", "NV1", "NV2", "NV3", "NV4", "NV6", "NV8", "NV12", "NV18"} else "host"


def host_ram_gib():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) / 2 ** 20
    except OSError:
        pass
    try:
        return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / GiB
    except (OSError, ValueError):
        return None


def parse_gpus(spec):
    """'32,16,16,16' or '32@x16,16@x8,...' (GiB, link width; Gen3 assumed)."""
    gpus = []
    for i, part in enumerate(spec.split(",")):
        m = re.fullmatch(r"\s*([0-9.]+)\s*(?:@\s*x?(\d+))?\s*", part)
        if not m:
            raise SystemExit(f"bad --gpus entry {part!r}; use e.g. 32,16,16,16 or 32@x16,16@x8")
        gpus.append(dict(index=i, name=f"V100-{m.group(1)}GB", total_gib=float(m.group(1)) * 0.992, used_gib=0.0,
                         gen=3, width=int(m.group(2) or 16), power=0, bus=""))
    return gpus


# ---------------------------------------------------------------- planning

def kv_bytes_per_token(model, kv_type):
    scale = {"f16": 1.0, "q8_0": 34 / 64, "q4_0": 18 / 64}[kv_type]
    return model["kv_q"] * scale + model["kv_u"]


CTX = {"n": 0}


def reserve_gib(ub, is_main, model, n_layers_here):
    """CUDA context, compute buffers and recurrent state on one card (planning figures)."""
    r = 0.45 + 1.1 * ub / 2048 + n_layers_here * model["gdn_state_mib"] / 1024
    if is_main:
        r += 0.5 + 0.35 * ub / 2048   # logits / sampling buffers, draft compute
        if model.get("profile") == "qwen4" and CTX["n"] >= 262144:
            r -= 1.5                   # serve.sh trims the MTP draft micro-batch to 128 (README: ~1.6 GB freed)
    return r


def layer_split(model, gpus, ctx, kv_type, ub, parallel):
    """Contiguous layers per card, big card last, equal fill fraction. Returns (counts, per-card rows)."""
    order = sorted(range(len(gpus)), key=lambda i: (gpus[i]["total_gib"], -i))  # biggest last
    kv_tok = kv_bytes_per_token(model, kv_type) * ctx * parallel
    L = model["layers"]
    layer_gib = [(l["dense"] + l["experts"] + (kv_tok if l["attn"] else 0)) / GiB for l in L]
    tail = model.get("output_gib", 0) + model.get("mtp_gib", 0)

    def place(u):
        counts, rows, i = [], [], 0
        for pos, gi in enumerate(order):
            last = pos == len(order) - 1
            free = gpus[gi]["total_gib"] - gpus[gi]["used_gib"]
            used, n = (tail if last else 0.0), 0
            while i < len(L):
                need = used + layer_gib[i] + reserve_gib(ub, last, model, n + 1)
                if not last and need > free * u:
                    break
                used += layer_gib[i]
                i, n = i + 1, n + 1
            res = reserve_gib(ub, last, model, n)
            counts.append(n)
            rows.append(dict(gpu=gi, layers=n, weights_kv_gib=used, reserve_gib=res, free_gib=free))
        # every card, the big last one included, must stay under the same fill fraction u
        ok = i == len(L) and all(r["weights_kv_gib"] + r["reserve_gib"] <= r["free_gib"] * u for r in rows)
        return ok, counts, rows

    lo, hi, best = 0.05, 1.0, None
    ok, counts, rows = place(hi)
    if not ok:
        return None, rows, order
    best = (counts, rows)
    for _ in range(30):
        mid = (lo + hi) / 2
        ok, c, r = place(mid)
        if ok:
            hi, best = mid, (c, r)
        else:
            lo = mid
    counts, rows = best
    return counts, rows, order


def balanced_layer_split(model, gpus, ctx, kv_type, ub, parallel, max_fill=0.94):
    """Contiguous layers per card, big card last, minimizing the slowest pipeline stage (max layers/card)
    subject to each card staying under max_fill of its free VRAM. Falls back to layer_split if tighter."""
    order = sorted(range(len(gpus)), key=lambda i: (gpus[i]["total_gib"], -i))  # biggest last
    n_gpu = len(order)
    L = model["layers"]
    n_lay = len(L)
    if n_gpu <= 1:
        return layer_split(model, gpus, ctx, kv_type, ub, parallel)
    kv_tok = kv_bytes_per_token(model, kv_type) * ctx * parallel
    layer_gib = [(l["dense"] + l["experts"] + (kv_tok if l["attn"] else 0)) / GiB for l in L]
    pref_gib = [0.0]
    pref_attn = [0]
    for l, g in zip(L, layer_gib):
        pref_gib.append(pref_gib[-1] + g)
        pref_attn.append(pref_attn[-1] + (1 if l["attn"] else 0))
    tail = model.get("output_gib", 0) + model.get("mtp_gib", 0)

    def solve(fill_cap):
        # dp[k][i] = (best_tuple, prev_i) using first k cards to cover layers [0..i)
        # Minimize (max_layers_on_a_card, max_attn_layers_on_a_card, max_fill_fraction)
        inf = (10 ** 9, 10 ** 9, 10.0)
        dp = [[(inf, -1)] * (n_lay + 1) for _ in range(n_gpu + 1)]
        dp[0][0] = ((0, 0, 0.0), -1)
        for k in range(1, n_gpu + 1):
            gi = order[k - 1]
            last = k == n_gpu
            free = gpus[gi]["total_gib"] - gpus[gi]["used_gib"]
            extra = tail if last else 0.0
            for prev_i in range(n_lay + 1):
                prev_cost = dp[k - 1][prev_i][0]
                if prev_cost[0] >= 10 ** 9:
                    continue
                # Each card gets at least 1 layer when possible, up to remaining layers
                lo_n = 1 if (n_lay - prev_i) >= (n_gpu - k + 1) else 0
                hi_n = n_lay - prev_i if last else (n_lay - prev_i - (n_gpu - k))
                for n in range(lo_n, max(lo_n, hi_n) + 1):
                    end_i = prev_i + n
                    if last and end_i != n_lay:
                        continue
                    used = extra + (pref_gib[end_i] - pref_gib[prev_i])
                    res = reserve_gib(ub, last, model, n)
                    frac = (used + res) / free if free > 0 else 10.0
                    if frac > fill_cap:
                        break
                    qsa = pref_attn[end_i] - pref_attn[prev_i]
                    cand = (max(prev_cost[0], n), max(prev_cost[1], qsa), max(prev_cost[2], frac))
                    if cand < dp[k][end_i][0]:
                        dp[k][end_i] = (cand, prev_i)
        if dp[n_gpu][n_lay][0][0] >= 10 ** 9:
            return None
        counts = [0] * n_gpu
        cur = n_lay
        for k in range(n_gpu, 0, -1):
            prev_i = dp[k][cur][1]
            counts[k - 1] = cur - prev_i
            cur = prev_i
        rows, idx = [], 0
        for pos, (gi, n) in enumerate(zip(order, counts)):
            last = pos == n_gpu - 1
            free = gpus[gi]["total_gib"] - gpus[gi]["used_gib"]
            used = (tail if last else 0.0) + (pref_gib[idx + n] - pref_gib[idx])
            res = reserve_gib(ub, last, model, n)
            rows.append(dict(gpu=gi, layers=n, weights_kv_gib=used, reserve_gib=res, free_gib=free))
            idx += n
        return counts, rows, order

    for cap in (max_fill, 0.98, 1.0):
        res = solve(cap)
        if res is not None:
            return res
    return layer_split(model, gpus, ctx, kv_type, ub, parallel)


def pipeline_prefill_speedup(model, counts, batch=16384, ub=2048):
    """Planning estimate of multi-GPU pipeline-parallel prefill speedup over 1 card."""
    active = [c for c in (counts or []) if c > 0]
    p = len(active)
    if p <= 1:
        return 1.0, 1.0, 1.0
    n_lay = len(model["layers"])
    stage_factor = n_lay / max(active)
    m = max(1, batch // max(1, ub))
    fill_eff = m / (m + p - 1)
    return stage_factor * fill_eff, stage_factor, fill_eff


def tensor_split_plan(model, gpus, ctx, kv_type, ub, parallel):
    """Asymmetric tensor-parallel placement (-sm tensor -ts) via water-filling.
    Minimizes the bottleneck GPU's split fraction (maximizing aggregate HBM2 bandwidth)
    while keeping every card under VRAM cap including mirrored indexer/shared-expert tensors."""
    n = len(gpus)
    if n == 0:
        return dict(ok=False, ts=None, rows=[], max_frac=1.0, per_card_even=0.0, smallest=0.0)
    weights = sum(l["dense"] + l["experts"] for l in model["layers"]) / GiB + model.get("output_gib", 0) + model.get("mtp_gib", 0)
    n_attn = sum(l["attn"] for l in model["layers"])
    kv_scale = {"f16": 1.0, "q8_0": 34 / 64, "q4_0": 18 / 64}[kv_type]
    kv_total = kv_bytes_per_token(model, kv_type) * ctx * parallel * n_attn / GiB
    # Shared experts (~1.5% on Qwen4/Flash-Next) and indexer/MLA caches stay mirrored per card in llama-model.cpp.
    prof = model.get("profile")
    if prof in ("nemochonk", "nemochonk-nano", "nemochonk-flash"):
        # NemoChonk uses MQA (n_kv_heads=1) + FP8 indexer K cache (both mirrored in TP) + ~2.5% shared experts
        mirrored_weights = weights * 0.025
        mirrored_kv = kv_total
        split_kv = 0.0
    elif prof == "deepseek41":
        mirrored_weights = 0.0
        # MLA latent cache is mirrored across TP ranks (llama-model.cpp:603).
        mirrored_kv = kv_total
        split_kv = 0.0
    elif prof in ("qwen4", "flashnext"):
        mirrored_weights = weights * 0.015 if model.get("experts", 0) > 0 else 0.0
        # QSA cache_idx_k (1 head * 128 * 2 * sizeof(type_k) = 512 B/tok/layer at f16) is mirrored; K/V heads split.
        mirrored_kv = min(kv_total, 512.0 * kv_scale * ctx * parallel * n_attn / GiB)
        split_kv = max(0.0, kv_total - mirrored_kv)
    else:
        mirrored_weights = 0.0
        mirrored_kv = model.get("kv_u", 0) * ctx * parallel * n_attn / GiB
        split_kv = max(0.0, kv_total - mirrored_kv)
    split_total = max(0.0, weights - mirrored_weights) + split_kv
    mirrored_total = mirrored_weights + mirrored_kv

    main_i = max(range(n), key=lambda i: (gpus[i]["total_gib"], i))
    # In TP each card holds a slice of all layers; compute buffers scale with ub (only main card holds sampling/logits).
    reserves = [reserve_gib(ub, i == main_i, model, math.ceil(len(model["layers"]) / n)) for i in range(n)]
    frees = [g["total_gib"] - g["used_gib"] for g in gpus]
    per_card_even = mirrored_total + split_total / n + max(reserves)
    smallest = min(frees)

    def solve(fill_cap):
        avails = [frees[i] * fill_cap - mirrored_total - reserves[i] for i in range(n)]
        if any(a <= 0.05 for a in avails) or sum(avails) < split_total:
            return None
        # Water-filling: minimize max_i(share_i) subject to 0 < share_i <= avail_i and sum(share_i) == split_total.
        shares = [0.0] * n
        rem = split_total
        open_idx = list(range(n))
        while open_idx:
            target = rem / len(open_idx)
            capped = [i for i in open_idx if avails[i] < target - 1e-9]
            if not capped:
                for i in open_idx:
                    shares[i] = target
                rem = 0.0
                break
            for i in capped:
                shares[i] = avails[i]
                rem -= avails[i]
            open_idx = [i for i in open_idx if i not in capped]
        if rem > 1e-6:
            return None
        fracs = [s / split_total if split_total > 0 else 1.0 / n for s in shares]
        min_f = min(fracs)
        is_even = (max(fracs) - min_f) < 1e-3
        if is_even:
            ts = [1] * n
        else:
            ts = [max(1, int(round(f / min_f * 10.0))) for f in fracs]
        rows = []
        for i in range(n):
            rows.append(dict(
                gpu=i,
                frac=fracs[i],
                weights_kv_gib=mirrored_total + shares[i],
                reserve_gib=reserves[i],
                free_gib=frees[i],
            ))
        return dict(ok=True, ts=ts, is_even=is_even, rows=rows, max_frac=max(fracs),
                    per_card_even=per_card_even, smallest=smallest, fill_cap=fill_cap)

    for cap in (0.94, 0.97, 0.995):
        res = solve(cap)
        if res is not None:
            return res
    return dict(ok=False, ts=None, is_even=True, rows=[], max_frac=1.0 / n,
                per_card_even=per_card_even, smallest=smallest, fill_cap=1.0)


def tensor_split_fit(model, gpus, ctx, kv_type, ub, parallel):
    tp = tensor_split_plan(model, gpus, ctx, kv_type, ub, parallel)
    return tp["per_card_even"], tp["smallest"]


def step_traffic(model, gpus, strategy, link_mode, counts=None, tp_max_frac=None):
    """Per decode step (one verify window): bytes each card reads, PCIe events and their cost."""
    m = model.get("draft_tokens", 2) + 1
    E, k = model.get("experts", 0), model.get("top_k", 0)
    touched = 1 - (1 - k / E) ** m if E else 1.0   # experts hit by m tokens, independent routing
    per_layer = [(l["dense"] + l["experts"] * touched) for l in model["layers"]]
    hidden = model["hidden"]
    slow = min(PCIE_GBS.get((g["gen"], g["width"]), 6.0) for g in gpus)
    if strategy == "single":
        return dict(read_gb=sum(per_layer) / 1e9, link_us=0.0, events=0)
    if strategy == "layer":
        hops = sum(1 for c in counts if c) - 1
        n_streams = model.get("streams", 4)
        act = m * hidden * n_streams * 4       # 3 wide-residual (NemoChonk) or 4 HC streams, f32
        return dict(read_gb=sum(per_layer) / 1e9, link_us=hops * (HOP_US + act / (slow * 1e3)), events=hops)
    n_ar = 2 * len(model["layers"])
    frac = tp_max_frac if tp_max_frac is not None else (1.0 / len(gpus))
    return dict(read_gb=sum(per_layer) / 1e9 * frac, link_us=n_ar * ALLREDUCE_US[link_mode], events=n_ar)


def prefill_link_ms(model, gpus, strategy, ub, counts=None):
    hidden = model["hidden"]
    slow = min(PCIE_GBS.get((g["gen"], g["width"]), 6.0) for g in gpus)
    if strategy == "layer":
        hops = sum(1 for c in counts if c) - 1
        n_streams = model.get("streams", 4)
        return hops * ub * hidden * n_streams * 4 / (slow * 1e6)
    if strategy == "tensor":
        n = len(gpus)
        vol = 2 * len(model["layers"]) * ub * hidden * 2 * 2 * (n - 1) / n   # ring all-reduce, f16
        return vol / (slow * 1e6)
    return 0.0


# ---------------------------------------------------------------- report

def plan(a):
    if a.gguf:
        model = model_from_gguf(a.gguf)
        model["quant"] = "from GGUF"
        arch = model.get("arch", "")
        # Qwen4-35B and Flash-Next may share the qwen4exp architecture name: tell them apart by expert count
        if "qwen4" in arch:
            model["profile"] = "flashnext" if model.get("experts", 0) >= 512 else "qwen4"
        elif "deepseek4" in arch:
            model["profile"] = "deepseek41"
            if model.get("host_table_gib", 0.0) > 40.0:
                model["default_table"] = "nvme"
        elif arch == "nemochonk":
            model["profile"] = "nemochonk-flash" if model.get("hidden", 0) >= 4096 else "nemochonk-nano"
        else:
            model["profile"] = None
    else:
        model = model_from_preset(a.model, a.quant)
    if getattr(a, "gpus_list", None):
        gpus, link_mode = a.gpus_list, a.link
    elif a.gpus == "auto":
        gpus, link_mode = detect_gpus()
    else:
        gpus, link_mode = parse_gpus(a.gpus), a.link
    kv_type = a.kv_type or model.get("default_kv", "q8_0")
    CTX["n"] = a.ctx
    weights = sum(l["dense"] + l["experts"] for l in model["layers"]) / GiB + model.get("output_gib", 0) + model.get("mtp_gib", 0)
    kv_all = kv_bytes_per_token(model, kv_type) * a.ctx * a.parallel * sum(l["attn"] for l in model["layers"]) / GiB
    main = max(range(len(gpus)), key=lambda i: (gpus[i]["total_gib"], i))
    main_free = gpus[main]["total_gib"] - gpus[main]["used_gib"]
    single_need = weights + kv_all + reserve_gib(a.ub, True, model, len(model["layers"]))
    balance = getattr(a, "balance", "vram")
    splitter = balanced_layer_split if balance == "prefill" else layer_split
    counts, rows, order = splitter(model, gpus, a.ctx, kv_type, a.ub, a.parallel)
    tp_plan = tensor_split_plan(model, gpus, a.ctx, kv_type, a.ub, a.parallel)
    tp_card, tp_smallest = tp_plan["per_card_even"], tp_plan["smallest"]
    split_gpus = gpus

    # Use the fewest cards that hold it with headroom: every extra card is one more hand-off per step
    # (and one more k-pool copy). The biggest card stays; the others join largest first.
    # In --balance prefill mode, keep all cards so pipeline-parallel prefill maximizes throughput.
    if counts and getattr(a, "fewest", True) and balance != "prefill" and len(gpus) > 2:
        others = sorted((i for i in range(len(gpus)) if i != main), key=lambda i: (-gpus[i]["total_gib"], i))
        for k in range(1, len(others)):
            sub = [gpus[main]] + [gpus[i] for i in others[:k]]
            c, r, o = splitter(model, sub, a.ctx, kv_type, a.ub, a.parallel)
            if c and max((x["weights_kv_gib"] + x["reserve_gib"]) / x["free_gib"] for x in r) <= 0.92:
                split_gpus, counts, rows, order = sub, c, r, o
                break

    # Too big for the cards: keep the experts of the first N layers in host RAM (--n-cpu-moe N).
    # Their share of each step then runs on the CPU at host memory speed.
    n_cpu_moe, cpu_experts_gib = 0, 0.0
    if not counts and single_need > main_free and model.get("experts") and a.strategy == "auto":
        for n in range(1, len(model["layers"]) + 1):
            trial = dict(model, layers=[dict(l, experts=0) if i < n else l for i, l in enumerate(model["layers"])])
            c, r, o = splitter(trial, gpus, a.ctx, kv_type, a.ub, a.parallel)
            if c:
                split_gpus = gpus
                n_cpu_moe = n
                cpu_experts_gib = sum(l["experts"] for l in model["layers"][:n]) / GiB
                model = trial
                counts, rows, order = c, r, o
                break

    # Host RAM: the n-gram / PLE table (unless on NVMe), offloaded experts, prompt cache, the OS.
    ram = a.ram_gib or host_ram_gib()
    table = model.get("host_table_gib", 0.0)
    ram_other = cpu_experts_gib + a.cache_ram_gib + 6.0
    if a.table == "auto":
        if model.get("default_table") == "nvme":
            table_on = "nvme"
        else:
            table_on = "ram" if (ram is None or table == 0 or ram_other + table <= ram) else "nvme"
    else:
        table_on = a.table
    ram_need = ram_other + (table if table_on == "ram" else 0.0)

    if a.strategy != "auto":
        strategy = a.strategy
    elif balance == "prefill" and len(gpus) > 1 and counts:
        strategy = "layer"
    elif single_need <= main_free:
        strategy = "single"
    elif counts:
        strategy = "layer"
    else:
        strategy = "none"
    if ram is not None and ram_need > ram and strategy != "none":
        strategy = "none"

    flags = []
    if strategy == "single":
        flags = ["--gpus", str(gpus[main]["index"])]
    elif strategy in ("layer", "tensor"):
        sg = gpus if strategy == "tensor" else split_gpus
        if strategy == "tensor":
            order = list(range(len(gpus)))
        keep = [j for j, i in enumerate(order) if strategy == "tensor" or (counts and counts[j] > 0)]
        visible = [sg[order[j]]["index"] for j in keep]
        flags = ["--gpus", ",".join(map(str, visible)), "--split-mode", strategy]
        if strategy == "tensor":
            if tp_plan["ok"] and tp_plan["ts"] and not tp_plan.get("is_even", True):
                flags += ["--tensor-split", ",".join(map(str, tp_plan["ts"]))]
            flags += ["--opt-all"]
        if strategy == "layer" and counts:
            c = [counts[j] for j in keep]
            c[-1] += 1                         # llama.cpp counts the output head as one more layer on the last card
            flags += ["--tensor-split", ",".join(map(str, c))]
            if len(keep) > 1 and not n_cpu_moe:
                pipe_batch = max(8 * a.ub, 8192)
                if pipe_batch > 16384:
                    pipe_batch = 16384
                if balance == "prefill":
                    flags += ["--batch", str(pipe_batch), "--opt-all"]
        if model.get("profile") in ("qwen4", "flashnext"):
            # Pin any drafter (MTP or DFlash2) to the largest card in CUDA_VISIBLE_DEVICES order.
            main_idx = gpus[main]["index"]
            draft_pos = visible.index(main_idx) if main_idx in visible else (len(visible) - 1)
            flags += ["--draft-device", f"CUDA{draft_pos}"]
    if model.get("profile"):
        flags = ["--profile", model["profile"]] + flags
    if n_cpu_moe:
        flags += ["--n-cpu-moe", str(n_cpu_moe)]
    if table and table_on == "nvme":
        flags += ["--table-on", "nvme"]
    flags += ["--ctx", str(a.ctx), "--kv-type", kv_type]
    if a.ub != 2048:
        flags += ["--ub", str(a.ub)]
    if a.power_limit:
        flags += ["--power-limit", str(a.power_limit)]

    return dict(model=model, gpus=gpus, split_gpus=split_gpus, link_mode=link_mode, kv_type=kv_type, weights_gib=weights, kv_gib=kv_all,
                main=main, single_need=single_need, main_free=main_free, counts=counts, rows=rows, order=order,
                tp_card=tp_card, tp_smallest=tp_smallest, tp_plan=tp_plan, strategy=strategy, flags=flags,
                n_cpu_moe=n_cpu_moe, cpu_experts_gib=cpu_experts_gib, ram=ram, ram_need=ram_need, table_on=table_on)


def copy_args(a):
    return argparse.Namespace(**{k: getattr(a, k) for k in dir(a) if not k.startswith("_")})


def longest_context(a, step=32768):
    """Largest --ctx (multiple of step) whose plan keeps every weight on the GPUs with headroom."""
    probe = copy_args(a)
    probe.ctx = 65536
    limit = plan(probe)["model"].get("max_ctx", 262144)
    best = None
    ctx = 65536
    while ctx <= limit:
        probe.ctx = ctx
        p = plan(probe)
        ok = p["strategy"] in ("single", "layer") and not p["n_cpu_moe"]
        if ok and p["strategy"] == "single":
            ok = p["single_need"] / p["main_free"] <= 0.95
        if ok and p["strategy"] == "layer":
            ok = max((r["weights_kv_gib"] + r["reserve_gib"]) / r["free_gib"] for r in p["rows"]) <= 0.95
        if ok:
            best = ctx
        ctx += step
    return best, limit


def plan_pair(a):
    """Two models at once: the first on the cards its own plan picks, the second on the cards left over."""
    first = plan(a)
    if first["strategy"] == "none":
        return first, None
    used = set()
    if first["strategy"] == "single":
        used = {first["main"]}
    else:
        f = first["flags"]
        used_idx = {int(x) for x in f[f.index("--gpus") + 1].split(",")}
        used = {i for i, g in enumerate(first["gpus"]) if g["index"] in used_idx}
    rest = [g for i, g in enumerate(first["gpus"]) if i not in used]
    if not rest:
        return first, None
    name, _, quant = a.second.partition(":")
    b = copy_args(a)
    b.model, b.quant, b.gguf, b.ctx, b.strategy = name, quant or None, None, a.second_ctx, "auto"
    b.kv_type = None
    b.gpus_list = rest
    if first["ram"] is not None:
        # the second model gets the RAM the first leaves (the OS is counted once, in the first plan); a short budget
        # sends its n-gram table to NVMe, which costs Flash-Next ~1 ms a step
        b.ram_gib = first["ram"] - first["ram_need"] + 6.0
    second = plan(b)
    if second["strategy"] != "none":
        second["flags"] += ["--port", str(a.second_port)]
    return first, second


def fmt_report(p, a):
    m, g = p["model"], p["gpus"]
    est = "" if m.get("exact") or m.get("size_known") else "  (size estimated from bits per weight; pass --gguf for exact)"
    L = []
    L.append(f"Model   {m['title']} · {m.get('quant', '')}{est}")
    if m.get("assumed"):
        L.append("        Not released yet: shape assumed equal to Qwen3.8-Flash-Next. Re-run with --gguf once it ships.")
    L.append(f"        GPU weights {p['weights_gib']:.1f} GiB · KV {p['kv_gib']:.1f} GiB ({p['kv_type']}, {a.ctx:,} ctx × {a.parallel} slot)"
             + (f" · host table {m['host_table_gib']:.1f} GiB stays in RAM" if m.get("host_table_gib") else ""))
    L.append("GPUs    " + " · ".join(f"[{x['index']}] {x['total_gib']:.0f} GiB x{x['width']}" for x in g)
             + f" · links: {'peer-to-peer' if p['link_mode'] == 'p2p' else 'through host RAM'}"
             + (f" · cap {a.power_limit} W" if a.power_limit else ""))
    L.append("")
    fits1 = p["single_need"] <= p["main_free"]
    L.append(f"Single card  needs {p['single_need']:.1f} of {p['main_free']:.1f} GiB on GPU {g[p['main']]['index']}: "
             + ("fits. Fastest for one stream; use the other cards for a second model or more slots." if fits1 else "does not fit."))
    if p["counts"]:
        mode_note = "compute-balanced for pipeline prefill" if getattr(a, "balance", "vram") == "prefill" else "VRAM-balanced"
        L.append(f"Layer split  fits (-sm layer, {mode_note}). Decode runs stage-by-stage; prefill pipelines ubatches across cards:")
        start = 0
        sg = p["split_gpus"]
        if len(sg) < len(g):
            L.append(f"   Fewest cards that fit with headroom: {len(sg)} of {len(g)} (fewer hand-offs per step). The rest stay free.")
        for r, c in zip(p["rows"], p["counts"]):
            x = sg[r["gpu"]]
            used = r["weights_kv_gib"] + r["reserve_gib"]
            L.append(f"   GPU {x['index']} ({x['total_gib']:.0f} GiB): layers {start}-{start + c - 1:<3} "
                     f"{used:5.1f} / {r['free_gib']:.1f} GiB ({used / r['free_gib'] * 100:3.0f}%)"
                     + ("  + output head, drafter" if r is p["rows"][-1] else ""))
            start += c
        if len([c for c in p["counts"] if c > 0]) > 1 and not p["n_cpu_moe"]:
            pipe_b = max(8 * a.ub, 8192)
            if pipe_b > 16384:
                pipe_b = 16384
            sp, sf, fe = pipeline_prefill_speedup(m, p["counts"], batch=pipe_b, ub=a.ub)
            L.append(f"   Pipeline prefill (-b {pipe_b} -ub {a.ub} --opt-all): up to ~{sp:.2f}x vs 1 card "
                     f"(stage balance {sf:.2f}x × {pipe_b // max(1, a.ub)}-ubatch fill {fe * 100:.0f}%)")
            if getattr(a, "balance", "vram") != "prefill":
                bc, _, _ = balanced_layer_split(m, g, a.ctx, p["kv_type"], a.ub, a.parallel)
                if bc:
                    bsp, bsf, _ = pipeline_prefill_speedup(m, bc, batch=pipe_b, ub=a.ub)
                    if bsp > sp * 1.08:
                        L.append(f"   tip: --balance prefill ({','.join(map(str, bc))} layers across {len(bc)} cards) raises pipeline prefill ceiling to ~{bsp:.2f}x (stage balance {bsf:.2f}x)")
    else:
        short = sum(r["weights_kv_gib"] + r["reserve_gib"] - r["free_gib"] for r in p["rows"] if r["weights_kv_gib"] + r["reserve_gib"] > r["free_gib"])
        L.append(f"Layer split  does not fit (about {max(short, 0.5):.1f} GiB short). Try a smaller quant, --kv-type q8_0, a shorter --ctx,"
                 " or keep some layers' experts in RAM.")
    if p["n_cpu_moe"]:
        L.append(f"   with the experts of layers 0-{p['n_cpu_moe'] - 1} ({p['cpu_experts_gib']:.1f} GiB) kept in host RAM (--n-cpu-moe {p['n_cpu_moe']})")
    tp = p.get("tp_plan") or {}
    tp_ok = bool(tp.get("ok"))
    if tp_ok:
        ts_str = ",".join(map(str, tp["ts"]))
        bw_x = 1.0 / tp["max_frac"]
        kind = "even" if tp.get("is_even", True) else f"asymmetric -ts {ts_str}"
        L.append(f"Tensor split fits ({kind}, ~{bw_x:.2f}x HBM2 bandwidth ceiling via LLAMA_SM70_TP_FFN_FINE=1 + LLAMA_SM70_AR_NGPU=1; run scripts/parity.py first):")
        for r in tp["rows"]:
            x = g[r["gpu"]]
            used = r["weights_kv_gib"] + r["reserve_gib"]
            L.append(f"   GPU {x['index']} ({x['total_gib']:.0f} GiB): {r['frac'] * 100:4.1f}% split "
                     f"{used:5.1f} / {r['free_gib']:.1f} GiB ({used / r['free_gib'] * 100:3.0f}%)")
    else:
        L.append(f"Tensor split does not fit at --ub {a.ub} (even split needs {p['tp_card']:.1f} GiB/card, smallest has {p['tp_smallest']:.1f} GiB;"
                 " try --ub 1024, --kv-type q8_0, or a 5th card).")
    L.append("")
    L.append("Per decode step (one verify window), planning figures:")
    for s in ("single", "layer", "tensor"):
        if (s == "single" and not fits1) or (s == "layer" and not p["counts"]) or (s == "tensor" and not tp_ok):
            continue
        t = step_traffic(m, p["split_gpus"] if s == "layer" else g, s, p["link_mode"], p["counts"],
                         tp_max_frac=(tp.get("max_frac") if s == "tensor" else None))
        hbm_ms = t["read_gb"] / V100_HBM_GBS * 1e3
        pf = prefill_link_ms(m, g, s, a.ub, p["counts"])
        L.append(f"   {s:<7} reads {t['read_gb']:.2f} GB per card ({hbm_ms:.1f} ms at HBM speed) · "
                 f"{t['events']} PCIe events ≈ {t['link_us'] / 1000:.2f} ms" + (f" · prefill link time {pf:.0f} ms per {a.ub}-token batch" if s != "single" else ""))
    if p["n_cpu_moe"]:
        E, k, mt = m.get("experts", 0), m.get("top_k", 0), m.get("draft_tokens", 2) + 1
        touched = 1 - (1 - k / E) ** mt if E else 0
        cpu_ms = p["cpu_experts_gib"] * GiB * touched / (a.ram_bw * 1e9) * 1e3 + p["n_cpu_moe"] * 2 * HOP_US / 1e3
        L.append(f"   + RAM experts: ~{cpu_ms:.1f} ms per step on the CPU at {a.ram_bw:.0f} GB/s (prefill streams them over PCIe instead)")
        if cpu_ms > 10:
            L.append("     That makes decode CPU-bound. A smaller quant that fits the cards will be faster; NVMe is slower still.")
    if m.get("host_table_gib"):
        look = m.get("table_lookups", 0)
        if p["table_on"] == "nvme":
            L.append(f"   + {m.get('host_table', 'table')} on NVMe: ~{look} page faults per step ≈ {look * NVME_FAULT_US / 1000:.1f} ms"
                     + (" (cheap: one lookup layer)" if look < 16 else " (per-layer table: keep it in RAM if you can)"))
        else:
            L.append(f"   + {m.get('host_table', 'table')} preloaded in RAM: no disk reads during decode")
    if p["strategy"] == "layer" and p["counts"]:
        start, cards_with_attn = 0, 0
        for c in p["counts"]:
            cards_with_attn += any(l["attn"] for l in m["layers"][start:start + c])
            start += c
        extra = max(0, cards_with_attn - 1)
        if extra and any(l["attn"] for l in m["layers"]):
            mib = KPOOL_MIB_448K * a.ctx / 458752 * a.parallel
            slow = min(PCIE_GBS.get((x["gen"], x["width"]), 6.0) for x in g)
            ms = extra * mib * 1.048576 / slow * (2 if p["link_mode"] == "host" else 1)
            L.append(f"   + long context: one k-pool copy per card ({mib:.1f} MiB each at {a.ctx // 1024}K, LLAMA_SM70_KPOOL_PEERS=1)"
                     f" saves ≈ {ms:.2f} ms of cross-card copies per step; only the small per-step deltas go to each card")
    n_attn = sum(l["attn"] for l in m["layers"])
    if n_attn and m.get("experts") and a.ctx > 262144:
        # Neon (Qwen4, 10 QSA layers): 250K -> 400K added under ~0.5 ms per step; only the indexer and top-k grow
        grow = (a.ctx - 262144) / 150000 * 0.5 * n_attn / 10
        L.append(f"   + context beyond 256K: about +{grow:.1f} ms per step for the indexer and top-k (scaled from Neon's"
                 " 250K->400K measurement); everything else stays flat")
    L.append("   Measured on one V100 (Qwen4, Wave 7F): 3.74 GB/step took ~14.0 ms, ~3x the HBM time. Most of a step is")
    L.append("   per-kernel latency that splitting does not shrink, so tensor split's gain is far below the card count.")
    if a.power_limit and a.power_limit < 200:
        L.append(f"   At {a.power_limit} W the SM clock drops under load: expect prefill to lose more than decode, which is memory-bound.")
    if m.get("hidden_assumed"):
        L.append("   (hidden size assumed for link estimates; --gguf gives the real one)")
    L.append("")
    if p["ram"] is not None:
        L.append(f"Host RAM: needs ~{p['ram_need']:.0f} of {p['ram']:.0f} GiB"
                 + (f" (table on {p['table_on'].upper()})" if m.get("host_table_gib") else "")
                 + ("" if p["ram_need"] <= p["ram"] else "  -> not enough RAM for this plan"))
    L.append(f"Recommended: {p['strategy']}" + (f" + {p['n_cpu_moe']} layers' experts in RAM" if p["n_cpu_moe"] else ""))
    if p["strategy"] != "none":
        L.append("   scripts/serve.sh " + " ".join(p["flags"]))
    tight = [r for r in (p["rows"] if p["strategy"] == "layer" else [])
             if (r["weights_kv_gib"] + r["reserve_gib"]) / r["free_gib"] > 0.92]
    if p["strategy"] == "single" and p["single_need"] / p["main_free"] > 0.95:
        L.append(f"   Tight: {p['single_need'] / p['main_free'] * 100:.0f}% of GPU {g[p['main']]['index']}. Measured on Qwen4 at 448K q8_0:"
                 " 32,068 of 32,494 MiB, so it does run; close other GPU users first.")
    if tight:
        L.append("   Tight: " + ", ".join(f"GPU {p['split_gpus'][r['gpu']]['index']}" for r in tight) + " above 92%. These are planning numbers;"
                 " leave room (shorter --ctx or --ub 1024) until a real load confirms it.")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description="Plan model placement over several V100s.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--model", choices=sorted(MODELS))
    src.add_argument("--gguf", help="first shard of the model; all shards are read (header only)")
    ap.add_argument("--quant", help="for --model: quant name, e.g. UD-IQ4_XS, IQ3_S, Q8_0")
    ap.add_argument("--gpus", default="auto", help="'auto' (nvidia-smi) or sizes in GiB with optional link, e.g. 32@x16,16@x8,16@x8,16@x8")
    ap.add_argument("--link", choices=["host", "p2p"], default="host", help="with manual --gpus: can the cards talk peer-to-peer")
    ap.add_argument("--ctx", default="131072", help="tokens, or 'max' for the longest context that fits on the GPUs (no CPU experts)")
    ap.add_argument("--all-cards", dest="fewest", action="store_false", help="split over every card, not the fewest that fit")
    ap.add_argument("--balance", choices=["vram", "prefill"], default="vram",
                    help="layer split objective: 'vram' (equal fill fraction) or 'prefill' (equalize stage lengths across all cards for pipeline-parallel prefill)")
    ap.add_argument("--kv-type", choices=["f16", "q8_0", "q4_0"])
    ap.add_argument("--ub", type=int, default=2048)
    ap.add_argument("--parallel", type=int, default=1, help="server slots (-np); KV grows with it")
    ap.add_argument("--power-limit", type=int, default=150)
    ap.add_argument("--strategy", choices=["auto", "single", "layer", "tensor"], default="auto")
    ap.add_argument("--ram-gib", type=float, help="host RAM in GiB (default: this machine's)")
    ap.add_argument("--ram-bw", type=float, default=40.0, help="host memory read GB/s for CPU-side experts (planning figure)")
    ap.add_argument("--table", choices=["auto", "ram", "nvme"], default="auto", help="where the n-gram / PLE table lives")
    ap.add_argument("--cache-ram-gib", type=float, default=4.0, help="prompt cache in RAM (--cache-ram)")
    ap.add_argument("--second", metavar="MODEL[:QUANT]", help="also plan a second model on the cards the first one leaves free")
    ap.add_argument("--second-ctx", type=int, default=131072)
    ap.add_argument("--second-port", type=int, default=8081)
    ap.add_argument("--format", choices=["text", "json", "flags"], default="text")
    a = ap.parse_args()
    if a.ctx == "max":
        best, limit = longest_context(a)
        if best is None:
            sys.exit("gpu_plan: not even 64K fits on these cards without CPU experts")
        a.ctx = best
        if a.format == "text":
            m = MODELS.get(a.model or "", {})
            note = (f" (beyond {m['native_ctx'] // 1024}K this model uses its extended-context setting; see its model card)"
                    if m.get("native_ctx") and best > m["native_ctx"] else "")
            print(f"Longest context on the GPUs with {a.kv_type or 'the default'} KV: {best:,} tokens (model limit {limit:,}){note}\n")
    else:
        a.ctx = int(a.ctx)
    if a.second:
        if a.second.partition(":")[0] not in MODELS:
            sys.exit(f"--second: unknown model; choose from {', '.join(sorted(MODELS))}")
        first, second = plan_pair(a)
        print(fmt_report(first, a))
        print("\n" + "=" * 72 + "\nSecond model on the remaining cards\n")
        if second is None:
            print("No cards left over.")
        else:
            b = copy_args(a)
            b.ctx = a.second_ctx
            print(fmt_report(second, b))
            if first["ram"] is not None:
                both = first["ram_need"] + second["ram_need"] - 6.0   # one OS
                print(f"\nBoth models together: host RAM ~{both:.0f} of {first['ram']:.0f} GiB"
                      + ("" if both <= first["ram"] else "  -> not enough RAM to run both"))
        return
    p = plan(a)
    if a.format == "flags":
        if p["strategy"] == "none":
            sys.exit("gpu_plan: the model does not fit these cards; run without --format flags for details")
        print(" ".join(p["flags"]))
    elif a.format == "json":
        out = {k: v for k, v in p.items() if k != "model"}
        out["model"] = {k: v for k, v in p["model"].items() if k != "layers"}
        print(json.dumps(out, indent=2, default=str))
    else:
        print(fmt_report(p, a))


if __name__ == "__main__":
    main()
