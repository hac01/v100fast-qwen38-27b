#!/usr/bin/env python3
"""v100fast control panel.

A small, dependency-free web server that loads and unloads models through
scripts/serve.sh, keeps named launch configs, and samples GPU, system and
llama-server throughput once a second for the dashboard in panel/index.html.

    python3 panel/server.py                 # http://127.0.0.1:8090
    python3 panel/server.py --host 0.0.0.0 --token SECRET

Binding anywhere other than loopback requires --token (or PANEL_TOKEN),
because the panel can start and stop processes on this machine.
"""
import argparse
import collections
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PANEL_DIR = Path(__file__).resolve().parent
REPO_DIR = PANEL_DIR.parent
SERVE_SH = Path(os.environ.get("PANEL_SERVE_SH", REPO_DIR / "scripts" / "serve.sh"))
MODELS_DIR = Path(os.environ.get("PANEL_MODELS_DIR", REPO_DIR / "models"))
CONFIGS_FILE = PANEL_DIR / "configs.json"
LOG_FILE = REPO_DIR / "v100fast-panel-server.log"
STATE_FILE = PANEL_DIR / ".server-state.json"
HISTORY = 900  # seconds of samples kept for charts

BUILTIN = [
    {"name": "Qwen4-35B-A3B · 128K f16", "profile": "qwen4", "ctx": 131072, "kv_type": "f16",
     "note": "Default. 142.8 tok/s chat, 3,486 tok/s prefill at 100K. ~27.6 GiB VRAM."},
    {"name": "Qwen4-35B-A3B · 448K q8_0", "profile": "qwen4", "ctx": 458752, "kv_type": "q8_0",
     "note": "Ultra-long context. ~153 tok/s decode at 400K. ~32.1 GiB VRAM."},
    {"name": "Qwen3.8-27B + DSpine · 224K", "profile": "qwen38", "ctx": 229376, "kv_type": "q8_0",
     "note": "175–182 tok/s on code, up to 206 tok/s on 12K agent turns. ~31.3 GiB VRAM."},
    {"name": "Qwen4-35B-A3B · stock baseline", "profile": "qwen4", "ctx": 131072, "kv_type": "f16", "stock": True,
     "note": "Unpatched llama.cpp b13023 build, for A/B comparisons."},
]
for c in BUILTIN:
    c["builtin"] = True

# Every field the editor may set, with its validator. Anything else is dropped.
INT = lambda lo, hi: (lambda v: int(v) if lo <= int(v) <= hi else (_ for _ in ()).throw(ValueError))
FIELDS = {
    "profile": lambda v: v if v in ("qwen4", "qwen38", "flashnext") else (_ for _ in ()).throw(ValueError),
    "ctx": INT(512, 1_048_576), "ub": INT(32, 8192), "draft_ub": INT(0, 8192), "n_max": INT(0, 32),
    "cache_ram": INT(0, 262_144), "port": INT(1024, 65535), "power_limit": INT(0, 400), "threads": INT(1, 256),
    "kv_type": lambda v: v if v in ("f16", "q8_0", "q4_0") else (_ for _ in ()).throw(ValueError),
    "stock": bool, "host": lambda v: v if re.fullmatch(r"[0-9a-fA-F.:]+|localhost", v) else (_ for _ in ()).throw(ValueError),
    "model_path": str, "draft_path": str, "alias": lambda v: v if re.fullmatch(r"[\w.\-]{0,64}", v) else (_ for _ in ()).throw(ValueError),
    "api_key_file": str, "note": lambda v: str(v)[:240], "name": lambda v: str(v).strip()[:80] or (_ for _ in ()).throw(ValueError),
    "env": dict,
    # several cards (see scripts/gpu_plan.py)
    "gpus": lambda v: v if re.fullmatch(r"\d{1,2}(,\d{1,2}){0,15}", v) else (_ for _ in ()).throw(ValueError),
    "split_mode": lambda v: v if v in ("none", "layer", "row", "tensor") else (_ for _ in ()).throw(ValueError),
    "tensor_split": lambda v: v if re.fullmatch(r"[0-9.]+(,[0-9.]+){0,15}", v) else (_ for _ in ()).throw(ValueError),
    "draft_device": lambda v: v if re.fullmatch(r"CUDA\d{1,2}", v) else (_ for _ in ()).throw(ValueError),
}
ENV_KEY = re.compile(r"LLAMA_SM70_[A-Z0-9_]+|CKPT|THREADS")
ENV_VAL = re.compile(r"[\w.\-]{0,32}")


def clean_config(raw):
    out = {}
    for k, v in (raw or {}).items():
        if k not in FIELDS or v in (None, ""):
            continue
        try:
            out[k] = FIELDS[k](v)
        except (ValueError, TypeError):
            raise ValueError(f"invalid value for {k}: {v!r}")
    for k in ("model_path", "draft_path", "api_key_file"):
        if k in out and out[k] != "none" and not Path(out[k]).is_absolute():
            out[k] = str(MODELS_DIR / out[k]) if k != "api_key_file" else str(Path(out[k]).expanduser())
    env = out.get("env") or {}
    for k, v in env.items():
        if not ENV_KEY.fullmatch(str(k)) or not ENV_VAL.fullmatch(str(v)):
            raise ValueError(f"invalid env override {k}={v}")
    out["env"] = {str(k): str(v) for k, v in env.items()}
    if "name" not in out:
        raise ValueError("config needs a name")
    out.setdefault("profile", "qwen4")
    return out


def load_configs():
    saved = []
    if CONFIGS_FILE.exists():
        try:
            saved = json.loads(CONFIGS_FILE.read_text())
        except (OSError, json.JSONDecodeError):
            saved = []
    return BUILTIN + [c for c in saved if c.get("name") not in {b["name"] for b in BUILTIN}]


def save_configs(user):
    tmp = CONFIGS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(user, indent=2))
    tmp.replace(CONFIGS_FILE)


def serve_args(cfg):
    a = [str(SERVE_SH), "--profile", cfg.get("profile", "qwen4")]
    flag = {"ctx": "--ctx", "kv_type": "--kv-type", "ub": "--ub", "draft_ub": "--draft-ub", "n_max": "--n-max",
            "cache_ram": "--cache-ram", "port": "--port", "host": "--host", "power_limit": "--power-limit",
            "model_path": "--model-path", "draft_path": "--draft-path", "alias": "--alias", "api_key_file": "--api-key-file",
            "gpus": "--gpus", "split_mode": "--split-mode", "tensor_split": "--tensor-split", "draft_device": "--draft-device"}
    for k, f in flag.items():
        if k in cfg and cfg[k] not in (None, "", 0) or (k == "power_limit" and cfg.get(k) == 0):
            a += [f, str(cfg[k])]
    if cfg.get("stock"):
        a.append("--stock")
    return a


# ---------------------------------------------------------------- llama-server process

class Engine:
    """Owns the llama-server process. The model keeps running if the panel exits;
    the next panel start adopts it again from STATE_FILE."""

    def __init__(self):
        self.lock = threading.Lock()
        self.proc = None         # Popen when we started it in this run
        self.adopted = None      # pid of a server started by an earlier panel run
        self.cfg = None
        self.state = "stopped"   # stopped | loading | ready | stopping | error | external
        self.started = None
        self.error = ""
        try:
            st = json.loads(STATE_FILE.read_text())
            os.kill(st["pid"], 0)
            self.adopted, self.cfg, self.started, self.state = st["pid"], st["cfg"], st["started"], "loading"
        except (OSError, ValueError, KeyError, TypeError):
            STATE_FILE.unlink(missing_ok=True)

    def pid(self):
        if self.proc and self.proc.poll() is None:
            return self.proc.pid
        if self.adopted:
            try:
                os.kill(self.adopted, 0)
                return self.adopted
            except OSError:
                self.adopted = None
        return None

    def port(self):
        return int((self.cfg or {}).get("port", 8080))

    def base(self):
        return f"http://127.0.0.1:{self.port()}"

    def api_key(self):
        f = (self.cfg or {}).get("api_key_file")
        try:
            return Path(f).read_text().strip() if f else ""
        except OSError:
            return ""

    def load(self, cfg):
        with self.lock:
            if self.pid():
                raise RuntimeError("a model is already loaded; unload it first")
            if self.state == "external":
                raise RuntimeError("a server started outside the panel is using the port; stop it first")
            if not SERVE_SH.exists():
                raise RuntimeError(f"launcher not found: {SERVE_SH}")
            env = dict(os.environ, **cfg.get("env", {}))
            if "threads" in cfg:
                env["THREADS"] = str(cfg["threads"])
            log = open(LOG_FILE, "w")
            log.write(f"[panel] {' '.join(serve_args(cfg))}\n")
            if cfg.get("env"):
                log.write("[panel] env " + " ".join(f"{k}={v}" for k, v in cfg["env"].items()) + "\n")
            log.flush()
            self.proc = subprocess.Popen(serve_args(cfg), cwd=REPO_DIR, env=env, stdout=log, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, start_new_session=True)
            log.close()
            self.adopted = None
            self.cfg, self.state, self.started, self.error = cfg, "loading", time.time(), ""
            STATE_FILE.write_text(json.dumps({"pid": self.proc.pid, "cfg": cfg, "started": self.started}))

    def unload(self):
        with self.lock:
            pid = self.pid()
            if not pid:
                self.state = "stopped"
                return
            self.state = "stopping"
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
        deadline = time.time() + 30
        while time.time() < deadline and self._alive(pid):
            time.sleep(0.25)
        if self._alive(pid):
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        with self.lock:
            self.proc, self.adopted, self.state, self.started = None, None, "stopped", None
            STATE_FILE.unlink(missing_ok=True)

    def _alive(self, pid):
        if self.proc and self.proc.pid == pid:
            return self.proc.poll() is None
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    def refresh(self, healthy):
        """Called by the sampler with whether /health answered ok."""
        with self.lock:
            alive = self.pid() is not None
            if not alive and self.state in ("loading", "ready"):
                code = self.proc.returncode if self.proc else "unknown"
                self.state, self.error = "error", f"server exited (code {code}); see the log"
                STATE_FILE.unlink(missing_ok=True)
            elif alive and self.state == "loading" and healthy:
                self.state = "ready"
            elif alive and self.state == "ready" and not healthy:
                self.state = "loading"
            elif not alive and self.state in ("stopped", "external", "error"):
                if healthy:
                    self.state = "external"
                elif self.state == "external":
                    self.state = "stopped"


ENGINE = Engine()


def http_get(url, timeout=1.0, key=""):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"} if key else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def parse_prom(text):
    out = {}
    for line in text.splitlines():
        if not line or line[0] == "#":
            continue
        m = re.match(r"llamacpp:(\w+)(?:\{[^}]*\})?\s+([-+0-9.eE]+|nan|NaN|inf)", line)
        if m:
            try:
                out[m.group(1)] = float(m.group(2))
            except ValueError:
                pass
    return out


# ---------------------------------------------------------------- system stats

GPU_FIELDS = ["name", "utilization.gpu", "utilization.memory", "memory.used", "memory.total", "temperature.gpu",
              "power.draw", "power.limit", "clocks.sm", "clocks.max.sm", "clocks.mem", "pstate",
              "pcie.link.gen.current", "pcie.link.width.current", "fan.speed"]


def gpu_stats():
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=" + ",".join(GPU_FIELDS), "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=3).stdout
    except (subprocess.SubprocessError, OSError):
        return None
    gpus = []
    for line in out.strip().splitlines():
        vals = [v.strip() for v in line.split(",")]
        if len(vals) != len(GPU_FIELDS):
            continue
        g = {}
        for k, v in zip(GPU_FIELDS, vals):
            key = k.replace(".", "_")
            try:
                g[key] = v if k in ("name", "pstate") else float(v)
            except ValueError:
                g[key] = None
        gpus.append(g)
    return gpus


class Cpu:
    prev = None

    @classmethod
    def percent(cls):
        try:
            f = [int(x) for x in open("/proc/stat").readline().split()[1:]]
        except OSError:
            return None
        idle, total = f[3] + (f[4] if len(f) > 4 else 0), sum(f)
        p, cls.prev = cls.prev, (idle, total)
        if not p or total == p[1]:
            return None
        return round(100 * (1 - (idle - p[0]) / (total - p[1])), 1)


def mem_stats():
    try:
        info = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
        return {"total_gib": info["MemTotal"] / 2**20, "used_gib": (info["MemTotal"] - info["MemAvailable"]) / 2**20,
                "cached_gib": info.get("Cached", 0) / 2**20}
    except (OSError, KeyError, ValueError):
        pass
    try:  # macOS fallback, for trying the panel off the GPU box
        total = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout)
        vm = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
        page = int(re.search(r"page size of (\d+)", vm).group(1))
        free = sum(int(re.search(rf"{k}:\s+(\d+)", vm).group(1)) for k in ("Pages free", "Pages inactive", "Pages speculative"))
        return {"total_gib": total / 2**30, "used_gib": (total - free * page) / 2**30, "cached_gib": None}
    except (OSError, ValueError, AttributeError, subprocess.SubprocessError):
        return None


def rss_gib(pid):
    if not pid:
        return None
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 2**20
    except OSError:
        pass
    try:
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, timeout=2).stdout
        return int(out.strip()) / 2**20 if out.strip() else None
    except (ValueError, subprocess.SubprocessError, OSError):
        return None


# ---------------------------------------------------------------- sampler

class Sampler(threading.Thread):
    daemon = True

    def __init__(self):
        super().__init__()
        self.lock = threading.Lock()
        self.hist = collections.deque(maxlen=HISTORY)
        self.requests = collections.deque(maxlen=30)
        self.latest = {}
        self.prev_metrics = None
        self.prev_slots = None
        self.last = {"prefill": None, "decode": None}

    def run(self):
        while True:
            t0 = time.time()
            try:
                self.sample()
            except Exception as e:  # never let the sampler die
                print(f"[panel] sampler error: {e}", file=sys.stderr)
            time.sleep(max(0.2, 1.0 - (time.time() - t0)))

    def sample(self):
        now = time.time()
        key = ENGINE.api_key()
        base = ENGINE.base()
        healthy, metrics, slots = False, {}, []
        try:
            healthy = '"ok"' in http_get(base + "/health", 0.8, key)
        except (urllib.error.URLError, OSError, ValueError):
            pass
        if healthy:
            try:
                metrics = parse_prom(http_get(base + "/metrics", 1.0, key))
            except (urllib.error.URLError, OSError, ValueError):
                pass
            try:
                slots = json.loads(http_get(base + "/slots", 1.0, key))
            except (urllib.error.URLError, OSError, ValueError):
                slots = []
        ENGINE.refresh(healthy)

        # live decode speed from /slots (tokens decoded so far in the running request)
        live_decode, busy, n_ctx = None, 0, None
        decoded = {}
        for s in slots if isinstance(slots, list) else []:
            n_ctx = s.get("n_ctx", n_ctx)
            if s.get("is_processing"):
                busy += 1
                decoded[s.get("id")] = (s.get("next_token") or {}).get("n_decoded")
        if self.prev_slots and decoded:
            pt, pd = self.prev_slots
            # only count samples where the slot was already decoding (skips the prefill phase)
            rates = [(v - pd[i]) / (now - pt) for i, v in decoded.items()
                     if v is not None and pd.get(i) and v > pd[i]]
            live_decode = sum(rates) if rates else None
        self.prev_slots = (now, decoded)

        # completed-request speeds from /metrics counter deltas
        pm, m = self.prev_metrics, metrics
        if pm and m:
            dpt = m.get("prompt_tokens_total", 0) - pm.get("prompt_tokens_total", 0)
            dps = m.get("prompt_seconds_total", 0) - pm.get("prompt_seconds_total", 0)
            dgt = m.get("tokens_predicted_total", 0) - pm.get("tokens_predicted_total", 0)
            dgs = m.get("tokens_predicted_seconds_total", 0) - pm.get("tokens_predicted_seconds_total", 0)
            if dpt > 0 and dps > 0:
                self.last["prefill"] = dpt / dps
            if dgt > 0 and dgs > 0:
                self.last["decode"] = dgt / dgs
            # llama-server books prompt stats when the prompt finishes and generation stats when the
            # request ends, so join a generation-only delta onto the prompt row it belongs to.
            if dgt > 0 and dgs > 0 and dpt <= 0 and self.requests and not self.requests[0]["gen"]:
                self.requests[0].update(t=now, gen=int(dgt), decode=dgt / dgs)
            elif (dpt > 0 and dps > 0) or (dgt > 0 and dgs > 0):
                self.requests.appendleft({"t": now, "prompt": int(dpt), "prefill": dpt / dps if dps > 0 else None,
                                          "gen": int(dgt), "decode": dgt / dgs if dgs > 0 else None})
        if m:
            self.prev_metrics = m

        gpus = gpu_stats()
        mem = mem_stats()
        cpu = Cpu.percent()
        try:
            load = os.getloadavg()
        except OSError:
            load = None
        pid = ENGINE.pid()
        gs = gpus or []
        val = lambda g, k: g.get(k)
        tot = lambda k: sum(g[k] for g in gs if g.get(k) is not None) if any(g.get(k) is not None for g in gs) else None
        # per-card traces (busy %, VRAM %) plus totals: summed watts, the hottest card
        point = {"t": now, "decode": live_decode, "prefill": None, "cpu": cpu,
                 "gpu": [val(g, "utilization_gpu") for g in gs],
                 "vram": [g["memory_used"] / g["memory_total"] * 100 if g.get("memory_used") is not None and g.get("memory_total") else None for g in gs],
                 "power": tot("power_draw"),
                 "temp": max((g["temperature_gpu"] for g in gs if g.get("temperature_gpu") is not None), default=None)}
        if pm and m:
            dpt = m.get("prompt_tokens_total", 0) - pm.get("prompt_tokens_total", 0)
            dps = m.get("prompt_seconds_total", 0) - pm.get("prompt_seconds_total", 0)
            point["prefill"] = dpt / dps if dpt > 0 and dps > 0 else None
        with self.lock:
            self.hist.append(point)
            self.latest = {
                "t": now, "gpus": gpus, "cpu": cpu, "cpus": os.cpu_count(), "load": load, "mem": mem,
                "server": {"healthy": healthy, "busy": busy, "n_ctx": n_ctx, "live_decode": live_decode,
                           "last_prefill": self.last["prefill"], "last_decode": self.last["decode"],
                           "rss_gib": rss_gib(pid), "metrics": m},
            }

    def snapshot(self, since=0):
        with self.lock:
            return dict(self.latest, history=[p for p in self.hist if p["t"] > since],
                        requests=list(self.requests))


SAMPLER = Sampler()


# ---------------------------------------------------------------- speed test

FILLER = ("The V100 streams model weights from HBM2 on every decode step, so throughput depends on how few bytes "
          "each token has to touch and how well the kernels keep the tensor cores fed. ")


def speed_test(prompt_tokens, n_predict):
    words = FILLER.split()
    n_words = max(8, int(prompt_tokens / 1.3))
    text = " ".join(words[i % len(words)] for i in range(n_words))
    prompt = f"Summarize the following notes in one paragraph.\n\n{text}\n\nSummary:"
    body = json.dumps({"prompt": prompt, "n_predict": n_predict, "temperature": 0, "cache_prompt": False}).encode()
    headers = {"Content-Type": "application/json"}
    if ENGINE.api_key():
        headers["Authorization"] = f"Bearer {ENGINE.api_key()}"
    req = urllib.request.Request(ENGINE.base() + "/completion", data=body, headers=headers)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        res = json.loads(r.read())
    t = res.get("timings", {})
    return {"wall_s": time.time() - t0, "prompt_n": t.get("prompt_n"), "prefill": t.get("prompt_per_second"),
            "gen_n": t.get("predicted_n"), "decode": t.get("predicted_per_second"),
            "draft_n": t.get("draft_n"), "draft_accepted": t.get("draft_n_accepted")}


# ---------------------------------------------------------------- placement plan

PLANNER = REPO_DIR / "scripts" / "gpu_plan.py"
PLAN_MODEL = {"qwen4": "qwen4-35b-a3b", "qwen38": "qwen38-27b"}


def run_plan(cfg):
    """Ask scripts/gpu_plan.py where this config should go on the cards in this box."""
    args = [sys.executable, str(PLANNER), "--gpus", os.environ.get("PANEL_PLAN_GPUS", "auto")]
    if cfg.get("model_path") and cfg["model_path"] != "none":
        args += ["--gguf", cfg["model_path"]]
    elif cfg.get("profile") in PLAN_MODEL:
        args += ["--model", PLAN_MODEL[cfg["profile"]]]
    else:
        raise ValueError("pick a model file first: Flash-Next is planned from its GGUF")
    for k, f in (("ctx", "--ctx"), ("kv_type", "--kv-type"), ("ub", "--ub"), ("power_limit", "--power-limit")):
        if cfg.get(k) not in (None, ""):
            args += [f, str(cfg[k])]
    report = subprocess.run(args, capture_output=True, text=True, timeout=60)
    if report.returncode != 0:
        raise ValueError((report.stderr or report.stdout).strip()[-400:] or "planner failed")
    flags = subprocess.run(args + ["--format", "flags"], capture_output=True, text=True, timeout=60)
    fields = {}
    if flags.returncode == 0:
        f = flags.stdout.split()
        for flag, key in (("--gpus", "gpus"), ("--split-mode", "split_mode"), ("--tensor-split", "tensor_split"),
                          ("--draft-device", "draft_device")):
            if flag in f:
                fields[key] = f[f.index(flag) + 1]
    return {"report": report.stdout, "fields": fields, "fits": flags.returncode == 0}


# ---------------------------------------------------------------- HTTP

def tail(path, n=200):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 64_000))
            return f.read().decode("utf-8", "replace").splitlines()[-n:]
    except OSError:
        return []


def list_models():
    if not MODELS_DIR.exists():
        return []
    out = []
    for p in sorted(MODELS_DIR.rglob("*.gguf")):
        m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", p.name)
        if m and m.group(1) != "00001":
            continue
        size = sum(q.stat().st_size for q in p.parent.glob(re.sub(r"-\d{5}-of-", "-*-of-", p.name))) if m else p.stat().st_size
        out.append({"path": str(p.relative_to(MODELS_DIR)), "gib": round(size / 2**30, 2),
                    "drafter": bool(re.search(r"mtp|dspine|draft", p.name, re.I))})
    return out


class Handler(BaseHTTPRequestHandler):
    token = ""
    server_version = "v100fast-panel"

    def log_message(self, fmt, *args):
        pass

    def send(self, code, obj=None, ctype="application/json", raw=None):
        data = raw if raw is not None else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def authed(self):
        if not self.token or self.headers.get("X-Panel-Token") == self.token:
            return True
        self.send(401, {"error": "token required"})
        return False

    def body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    def do_GET(self):
        path, _, query = self.path.partition("?")
        if path in ("/", "/index.html"):
            return self.send(200, ctype="text/html; charset=utf-8", raw=(PANEL_DIR / "index.html").read_bytes())
        if not self.authed():
            return
        if path == "/api/state":
            e = ENGINE
            return self.send(200, {"state": e.state, "config": e.cfg, "pid": e.pid(), "started": e.started,
                                   "error": e.error, "endpoint": f"http://{(e.cfg or {}).get('host', '127.0.0.1')}:{e.port()}/v1",
                                   "launcher": str(SERVE_SH), "now": time.time()})
        if path == "/api/stats":
            since = float(dict(x.split("=", 1) for x in query.split("&") if "=" in x).get("since", 0) or 0)
            return self.send(200, SAMPLER.snapshot(since))
        if path == "/api/configs":
            return self.send(200, load_configs())
        if path == "/api/models":
            return self.send(200, {"dir": str(MODELS_DIR), "models": list_models()})
        if path == "/api/logs":
            return self.send(200, {"lines": tail(LOG_FILE)})
        self.send(404, {"error": "not found"})

    def do_POST(self):
        if not self.authed():
            return
        try:
            b = self.body()
            if self.path == "/api/load":
                cfg = clean_config(b.get("config") or next((c for c in load_configs() if c["name"] == b.get("name")), None))
                ENGINE.load(cfg)
                return self.send(200, {"ok": True})
            if self.path == "/api/unload":
                if ENGINE.state == "external":
                    raise RuntimeError("this server was started outside the panel; stop it from its shell")
                ENGINE.unload()
                return self.send(200, {"ok": True})
            if self.path == "/api/configs":
                cfg = clean_config(b)
                if cfg["name"] in {c["name"] for c in BUILTIN}:
                    raise ValueError("that name belongs to a built-in config; pick another")
                cfg.pop("builtin", None)
                user = [c for c in load_configs() if not c.get("builtin") and c["name"] != cfg["name"]] + [cfg]
                save_configs(user)
                return self.send(200, {"ok": True})
            if self.path == "/api/configs/delete":
                user = [c for c in load_configs() if not c.get("builtin") and c["name"] != b.get("name")]
                save_configs(user)
                return self.send(200, {"ok": True})
            if self.path == "/api/plan":
                return self.send(200, run_plan(clean_config(dict(b, name=b.get("name") or "plan"))))
            if self.path == "/api/test":
                if ENGINE.state not in ("ready", "external"):
                    raise RuntimeError("load a model first")
                pt = max(16, min(int(b.get("prompt_tokens", 512)), 200_000))
                return self.send(200, speed_test(pt, max(1, min(int(b.get("n_predict", 256)), 4096))))
        except (ValueError, RuntimeError, TypeError, json.JSONDecodeError, subprocess.SubprocessError) as e:
            return self.send(400, {"error": str(e)})
        except (urllib.error.URLError, OSError) as e:
            return self.send(502, {"error": f"llama-server: {e}"})
        self.send(404, {"error": "not found"})


def main():
    ap = argparse.ArgumentParser(description="v100fast control panel")
    ap.add_argument("--host", default=os.environ.get("PANEL_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PANEL_PORT", 8090)))
    ap.add_argument("--token", default=os.environ.get("PANEL_TOKEN", ""))
    a = ap.parse_args()
    if a.host not in ("127.0.0.1", "localhost", "::1") and not a.token:
        sys.exit("Refusing to listen on a non-loopback address without --token (the panel can start processes).")
    Handler.token = a.token
    SAMPLER.start()
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"v100fast panel on http://{a.host}:{a.port}  (launcher: {SERVE_SH})")

    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))  # the model keeps running; next start adopts it
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
