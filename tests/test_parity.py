"""scripts/parity.py against a fake llama-server.  python3 -m unittest discover tests"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "parity.py")


def server(diverge_at=None, drift=0.0):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seed = sum(map(ord, b["prompt"])) % 97
            steps = []
            for k in range(b["n_predict"]):
                tid = (seed + 7 * k) % 1000
                if diverge_at is not None and k >= diverge_at:
                    tid += 1
                lp = -0.1 * (k % 5) - drift
                steps.append({"id": tid, "token": f"t{tid}", "logprob": lp, "top_logprobs": [{"id": tid, "logprob": lp}]})
            out = json.dumps({"content": "x", "completion_probabilities": steps, "timings": {}}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, f"http://127.0.0.1:{s.server_address[1]}"


class Parity(unittest.TestCase):
    def run_cmp(self, **kw):
        a, ua = server()
        b, ub = server(**kw)
        with tempfile.TemporaryDirectory() as d:
            base = os.path.join(d, "b.json")
            r = subprocess.run([sys.executable, SCRIPT, "record", "--url", ua, "--out", base, "--tokens", "40"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            r = subprocess.run([sys.executable, SCRIPT, "compare", "--url", ub, "--base", base], capture_output=True, text=True)
        a.shutdown(); b.shutdown()
        return r

    def test_identical_passes(self):
        r = self.run_cmp()
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertIn("identical", r.stdout)

    def test_late_divergence_passes(self):
        r = self.run_cmp(diverge_at=30)
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertIn("diverges at token 30", r.stdout)

    def test_early_divergence_fails(self):
        r = self.run_cmp(diverge_at=3)
        self.assertEqual(r.returncode, 1, r.stdout)

    def test_drift_fails(self):
        r = self.run_cmp(drift=0.2)
        self.assertEqual(r.returncode, 1, r.stdout)


if __name__ == "__main__":
    unittest.main()
