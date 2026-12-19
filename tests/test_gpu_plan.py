"""Tests for scripts/gpu_plan.py: GGUF header reading and placement.  python3 -m unittest discover tests"""
import os
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import gpu_plan  # noqa: E402


def gguf_string(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, kv, tensors, align=32):
    """Minimal GGUF v3 writer: kv values are int (u32), str or list[int] (i32 array); tensors (name, shape, nbytes)."""
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for k, v in kv.items():
        out += gguf_string(k)
        if isinstance(v, str):
            out += struct.pack("<I", 8) + gguf_string(v)
        elif isinstance(v, list):
            out += struct.pack("<II", 9, 5) + struct.pack("<Q", len(v)) + b"".join(struct.pack("<i", x) for x in v)
        else:
            out += struct.pack("<I", 4) + struct.pack("<I", v)
    off = 0
    for name, shape, nbytes in tensors:
        out += gguf_string(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", d) for d in shape)
        out += struct.pack("<IQ", 8, off)
        off += (nbytes + align - 1) // align * align
    out += b"\0" * ((align - len(out) % align) % align)
    data = bytearray()
    for _, _, nbytes in tensors:
        data += b"\1" * nbytes
        data += b"\0" * ((align - len(data) % align) % align)
    with open(path, "wb") as f:
        f.write(out + bytes(data))


def tiny_moe(path, n_layer=8, attn_every=4, expert_bytes=3_000_000, dense_bytes=400_000):
    kv = {"general.architecture": "qwen4exp", "general.name": "tiny-moe", "qwen4exp.embedding_length": 1024,
          "qwen4exp.expert_count": 64, "qwen4exp.expert_used_count": 4,
          "qwen4exp.attention.head_count_kv": [2] * n_layer, "qwen4exp.attention.key_length": 128}
    t = [("token_embd.weight", [1024, 1000], 500_000), ("per_layer_token_embd.weight", [1024, 4000], 2_000_000)]
    for i in range(n_layer):
        t.append((f"blk.{i}.ffn_up_exps.weight", [1024, 256, 64], expert_bytes))
        t.append((f"blk.{i}.ffn_down_shexp.weight", [256, 1024], dense_bytes))
        if i % attn_every == attn_every - 1:
            t.append((f"blk.{i}.attn_k.weight", [1024, 256], 100_000))
        else:
            t.append((f"blk.{i}.ssm_in.weight", [1024, 2048], 100_000))
    t.append(("output.weight", [1024, 1000], 300_000))
    write_gguf(path, kv, t)


class GGUFReader(unittest.TestCase):
    def test_sizes_and_classes(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.gguf")
            tiny_moe(p)
            kv, tensors = gpu_plan.read_gguf(p)
            self.assertEqual(kv["general.name"], "tiny-moe")
            sizes = {n: s for n, _, _, s in tensors}
            # every size is the tensor's bytes rounded up to the 32-byte alignment
            self.assertEqual(sizes["blk.0.ffn_up_exps.weight"], 3_000_000)
            self.assertEqual(sizes["output.weight"], 300_000)
            m = gpu_plan.model_from_gguf(p)
            self.assertEqual(m["n_layer"], 8)
            self.assertEqual(m["experts"], 64)
            self.assertEqual(sum(l["attn"] for l in m["layers"]), 2)
            self.assertAlmostEqual(m["host_table_gib"] * gpu_plan.GiB, 2_000_000, delta=32)
            self.assertAlmostEqual(m["cpu_gib"] * gpu_plan.GiB, 500_000, delta=32)
            self.assertEqual(m["kv_q"], 2 * (128 + 128) * 2)

    def test_shards(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = os.path.join(d, "m-00001-of-00002.gguf"), os.path.join(d, "m-00002-of-00002.gguf")
            tiny_moe(a, n_layer=4)
            write_gguf(b, {"general.architecture": "qwen4exp"}, [("blk.4.ffn_up_exps.weight", [1], 1_000_000)])
            self.assertEqual(gpu_plan.shards_of(a), [a, b])
            self.assertEqual(gpu_plan.model_from_gguf(a)["n_layer"], 5)

    def test_rejects_non_gguf(self):
        with tempfile.NamedTemporaryFile(suffix=".gguf") as f:
            f.write(b"nope" * 8)
            f.flush()
            with self.assertRaises(ValueError):
                gpu_plan.read_gguf(f.name)


def args(**kw):
    base = dict(model="qwen4-35b-a3b", quant=None, gguf=None, gpus="32,16,16,16", link="host", ctx=131072,
                kv_type=None, ub=2048, parallel=1, power_limit=150, strategy="auto", ram_gib=64.0, ram_bw=40.0,
                table="auto", cache_ram_gib=4.0)
    base.update(kw)
    return type("A", (), base)


class Placement(unittest.TestCase):
    def run_plan(self, *args):
        return subprocess.run([sys.executable, os.path.join(HERE, "..", "scripts", "gpu_plan.py"), *args],
                              capture_output=True, text=True)

    def test_small_model_stays_on_big_card(self):
        r = self.run_plan("--model", "qwen4-35b-a3b", "--gpus", "32,16,16,16", "--format", "flags")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--gpus 0 ", r.stdout + " ")
        self.assertNotIn("--split-mode", r.stdout)

    def test_layer_split_counts_cover_every_layer(self):
        r = self.run_plan("--model", "qwen38-flash-next", "--quant", "IQ3_S", "--gpus", "32,16,16,16", "--format", "flags")
        self.assertEqual(r.returncode, 0, r.stderr)
        f = r.stdout.split()
        self.assertEqual(f[f.index("--gpus") + 1].split(",")[-1], "0")          # the 32 GB card is last
        counts = [int(x) for x in f[f.index("--tensor-split") + 1].split(",")]
        self.assertEqual(sum(counts), 48 + 1)                                    # 48 layers + output head
        self.assertTrue(all(c > 0 for c in counts))

    def test_balanced_fill(self):
        p = gpu_plan.plan(args(model="qwen38-flash-next", quant="IQ3_S"))
        fills = [(r["weights_kv_gib"] + r["reserve_gib"]) / r["free_gib"] for r in p["rows"]]
        self.assertLess(max(fills) - min(fills), 0.15)
        self.assertLessEqual(max(fills), 0.9)

    def test_too_big_reports_none(self):
        r = self.run_plan("--model", "qwen38-flash-next", "--quant", "Q8_0", "--gpus", "32,16,16,16", "--format", "flags")
        self.assertNotEqual(r.returncode, 0)

    def test_qwen4_448k_fits_one_card_like_the_measurement(self):
        p = gpu_plan.plan(args(ctx=458752, kv_type="q8_0"))
        self.assertEqual(p["strategy"], "single")              # measured: 32,068 of 32,494 MiB
        self.assertGreater(p["single_need"] / p["main_free"], 0.95)

    def test_experts_go_to_ram_when_vram_is_short(self):
        p = gpu_plan.plan(args(model="qwen38-flash-next", quant="UD-IQ4_XS", ctx=262144, ram_gib=128.0))
        self.assertEqual(p["strategy"], "layer")
        self.assertGreater(p["n_cpu_moe"], 0)
        self.assertIn("--n-cpu-moe", p["flags"])

    def test_table_moves_to_nvme_when_ram_is_short(self):
        p = gpu_plan.plan(args(model="qwen38-flash-next", quant="IQ3_S", ram_gib=24.0))
        self.assertEqual(p["table_on"], "nvme")
        self.assertIn("--table-on", p["flags"])

    def test_not_enough_ram_means_no_plan(self):
        p = gpu_plan.plan(args(model="qwen38-flash-next", quant="Q8_0", ram_gib=32.0))
        self.assertEqual(p["strategy"], "none")

    def test_five_cards_hold_flash_next_iq4_without_ram(self):
        p = gpu_plan.plan(args(model="qwen38-flash-next", quant="UD-IQ4_XS", ctx=262144, gpus="32,16,16,16,16", ram_gib=128.0))
        self.assertEqual(p["strategy"], "layer")
        self.assertEqual(p["n_cpu_moe"], 0)
        f = p["flags"]
        self.assertEqual(len(f[f.index("--gpus") + 1].split(",")), 5)

    def test_pair_puts_second_model_on_the_other_cards(self):
        a = args(ctx=131072, gpus="32,16,16,16,16")
        a.second, a.second_ctx, a.second_port, a.gpus_list = "qwen38-flash-next:IQ2_XS", 65536, 8081, None
        first, second = gpu_plan.plan_pair(a)
        self.assertEqual(first["strategy"], "single")
        self.assertEqual(second["strategy"], "layer")
        f = second["flags"]
        self.assertNotIn("0", f[f.index("--gpus") + 1].split(","))     # the 32 GB card belongs to the first model
        self.assertEqual(f[f.index("--port") + 1], "8081")

    def test_pair_respects_shared_ram(self):
        a = args(ctx=131072, gpus="32,16,16,16,16", ram_gib=64.0)
        a.second, a.second_ctx, a.second_port, a.gpus_list = "qwen38-flash-next:IQ3_S", 131072, 8081, None
        first, second = gpu_plan.plan_pair(a)
        self.assertLessEqual(first["ram_need"] + second["ram_need"] - 6.0, 64.0)

    def test_fewest_cards_for_qwen4_512k_f16(self):
        p = gpu_plan.plan(args(ctx=524288, kv_type="f16", gpus="32,16,16,16,16"))
        self.assertEqual(p["strategy"], "layer")
        self.assertEqual(len(p["split_gpus"]), 2)                       # 32 GB + one 16 GB card
        f = p["flags"]
        self.assertEqual(f[f.index("--gpus") + 1].split(",")[-1], "0")

    def test_ctx_max_reaches_1m_for_qwen4_f16_on_four_cards(self):
        best, limit = gpu_plan.longest_context(args(kv_type="f16", gpus="32,16,16,16"))
        self.assertEqual(limit, 1048576)
        self.assertEqual(best, 1048576)

    def test_ctx_max_never_counts_cpu_experts(self):
        best, _ = gpu_plan.longest_context(args(model="qwen38-flash-next", quant="UD-IQ4_XS", kv_type="f16", gpus="32,16,16,16"))
        self.assertIsNone(best)

    def test_matches_llama_cpp_layer_rule(self):
        """--tensor-split counts must land each layer where llama.cpp's upper_bound rule puts it."""
        import bisect
        counts = [10, 10, 10, 19]                       # 48 layers + output head
        total = sum(counts)
        splits, acc = [], 0.0
        for c in counts:
            acc += c
            splits.append(acc / total)
        dev = [bisect.bisect_right(splits, il / total) for il in range(total)]
        expect = [i for i, c in enumerate(counts) for _ in range(c)]
        self.assertEqual(dev, expect)

    def test_deepseek_coder_fits_four_cards_with_engram_on_nvme(self):
        p = gpu_plan.plan(args(model="deepseek-v4.1-flash", quant="ISTA-DAS-Coder", gpus="32,16,16,16", ram_gib=64.0))
        self.assertEqual(p["strategy"], "layer")
        self.assertEqual(p["n_cpu_moe"], 0)
        self.assertEqual(p["table_on"], "nvme")
        self.assertIn("--table-on", p["flags"])
        self.assertIn("deepseek41", p["flags"])

    def test_deepseek_2bpw_fits_five_cards_and_64gb_ram(self):
        p = gpu_plan.plan(args(model="deepseek-v4.1-flash", quant="2.00bpw", gpus="32,16,16,16,16", ram_gib=64.0))
        self.assertEqual(p["strategy"], "layer")
        self.assertGreater(p["n_cpu_moe"], 0)
        self.assertEqual(p["table_on"], "nvme")
        self.assertLessEqual(p["ram_need"], 64.0)

    def test_prefill_balance_equalizes_five_card_flash_next(self):
        p_vram = gpu_plan.plan(args(model="qwen38-flash-next", quant="IQ3_S", ctx=262144, gpus="32,16,16,16,16", ram_gib=64.0, balance="vram"))
        p_pf   = gpu_plan.plan(args(model="qwen38-flash-next", quant="IQ3_S", ctx=262144, gpus="32,16,16,16,16", ram_gib=64.0, balance="prefill"))
        self.assertEqual(p_pf["strategy"], "layer")
        self.assertEqual(sum(p_pf["counts"]), 48)
        self.assertLessEqual(max(p_pf["counts"]), 10)
        self.assertLess(max(p_pf["counts"]), max(p_vram["counts"]))
        self.assertIn("--batch", p_pf["flags"])
        self.assertIn("--opt-all", p_pf["flags"])

    def test_prefill_balance_splits_evenly_when_vram_allows(self):
        p = gpu_plan.plan(args(model="qwen38-flash-next", quant="IQ3_XXS", ctx=262144, gpus="32,16,16,16", ram_gib=64.0, balance="prefill"))
        self.assertEqual(p["counts"], [12, 12, 12, 12])
        p35 = gpu_plan.plan(args(model="qwen4-35b-a3b", ctx=131072, gpus="32,16,16,16", ram_gib=64.0, balance="prefill"))
        self.assertEqual(p35["strategy"], "layer")
        self.assertEqual(p35["counts"], [10, 10, 10, 10])

    def test_asymmetric_tensor_split_5gpu_ud_iq4_xs_256k(self):
        p = gpu_plan.plan(args(model="qwen38-flash-next", quant="UD-IQ4_XS", ctx=262144, kv_type="f16",
                               ub=1024, gpus="32,16,16,16,16", ram_gib=64.0, strategy="tensor"))
        self.assertTrue(p["tp_plan"]["ok"])
        self.assertFalse(p["tp_plan"]["is_even"])
        self.assertGreater(p["tp_plan"]["ts"][0], p["tp_plan"]["ts"][1])
        self.assertIn("--tensor-split", p["flags"])
        self.assertIn("--opt-all", p["flags"])
        self.assertIn("--draft-device", p["flags"])
        self.assertEqual(p["flags"][p["flags"].index("--draft-device") + 1], "CUDA0")
        self.assertLess(p["tp_plan"]["max_frac"], 0.40)

    def test_nemochonk_nano_mxfp4_fits_four_cards_no_cpu_moe(self):
        p = gpu_plan.plan(args(model="nemochonk-nano-95b", quant="MXFP4", ctx=262144, kv_type="f16",
                               gpus="32,16,16,16", ram_gib=64.0))
        self.assertEqual(p["strategy"], "layer")
        self.assertEqual(p["n_cpu_moe"], 0)
        self.assertIn("--profile", p["flags"])
        self.assertIn("nemochonk-nano", p["flags"])
        self.assertEqual(sum(p["counts"]), 40)
        self.assertEqual(sum(l["attn"] for l in p["model"]["layers"]), 8)

    def test_nemochonk_nano_reaches_1m_f16_on_five_cards(self):
        best, limit = gpu_plan.longest_context(args(model="nemochonk-nano-95b", quant="MXFP4",
                                                    kv_type="f16", gpus="32,16,16,16,16"))
        self.assertEqual(limit, 1048576)
        self.assertEqual(best, 1048576)

    def test_nemochonk_flash_iq3s_fits_eight_v100_32gb_and_mxfp4_offloads_few(self):
        p_iq3 = gpu_plan.plan(args(model="nemochonk-flash-422b", quant="IQ3_S", ctx=262144, kv_type="f16",
                                   gpus="32,32,32,32,32,32,32,32", ram_gib=128.0))
        self.assertEqual(p_iq3["strategy"], "layer")
        self.assertEqual(p_iq3["n_cpu_moe"], 0)
        self.assertIn("nemochonk-flash", p_iq3["flags"])
        self.assertEqual(sum(p_iq3["counts"]), 52)
        self.assertEqual(sum(l["attn"] for l in p_iq3["model"]["layers"]), 12)
        p_mx = gpu_plan.plan(args(model="nemochonk-flash-422b", quant="MXFP4", ctx=262144, kv_type="f16",
                                  gpus="32,32,32,32,32,32,32,32", ram_gib=128.0))
        self.assertEqual(p_mx["strategy"], "layer")
        self.assertGreater(p_mx["n_cpu_moe"], 0)
        self.assertLessEqual(p_mx["n_cpu_moe"], 10)

    def test_nemochonk_flash_offloads_on_five_card_rig(self):
        p = gpu_plan.plan(args(model="nemochonk-flash-422b", quant="IQ2_XS", ctx=131072, kv_type="f16",
                               gpus="32,16,16,16,16", ram_gib=128.0))
        self.assertEqual(p["strategy"], "layer")
        self.assertGreater(p["n_cpu_moe"], 0)
        self.assertLessEqual(p["ram_need"], 128.0)

    def test_nemochonk_gguf_arch_detection(self):
        with tempfile.TemporaryDirectory() as d:
            for name, hidden, expected_prof in [("nano.gguf", 3072, "nemochonk-nano"),
                                                ("flash.gguf", 5632, "nemochonk-flash")]:
                p_path = os.path.join(d, name)
                kv = {"general.architecture": "nemochonk", "general.name": name,
                      "nemochonk.embedding_length": hidden,
                      "nemochonk.expert_count": 512, "nemochonk.expert_used_count": 10,
                      "nemochonk.attention.head_count_kv": 1, "nemochonk.attention.key_length": 256,
                      "nemochonk.context_length": 1048576}
                t = [("token_embd.weight", [hidden, 262144], 500_000),
                     ("blk.0.ffn_up_exps.weight", [768, 4096, 512], 3_000_000),
                     ("blk.0.attn_k.weight", [hidden, 256], 100_000),
                     ("output.weight", [hidden, 262144], 300_000)]
                write_gguf(p_path, kv, t)
                res = gpu_plan.plan(args(gguf=p_path, model=None, gpus="32,16,16,16"))
                self.assertEqual(res["model"]["profile"], expected_prof)
                self.assertEqual(res["model"]["kv_q"], 1024)
                self.assertEqual(res["model"]["kv_u"], 256)
                self.assertEqual(res["model"]["streams"], 3)


if __name__ == "__main__":
    unittest.main()
