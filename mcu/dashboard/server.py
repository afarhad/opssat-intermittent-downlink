#!/usr/bin/env python3
"""Local, read-only dashboard for the runs in ../logs. Standard library only."""
import argparse, csv, json, re, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
HERE = Path(__file__).resolve().parent
LOGS = HERE.parent / "logs"
NAME = re.compile(r"\d{8}_\d{6}_(board|emulator)_(double|float)_(test|train|all)")

def read_json(p):
    try: return json.loads(p.read_text())
    except (FileNotFoundError, json.JSONDecodeError): return {}

def num(x): return float(x) if x != "" else None

def snapshot(key):
    keys = sorted((p.name for p in LOGS.glob("*") if p.is_dir() and NAME.fullmatch(p.name)), reverse=True)
    out = dict(runs=[], key="", rows=[], meta={}, summary={}, status="Waiting for a run")
    for k in keys:
        m, s = read_json(LOGS / k / "meta.json"), read_json(LOGS / k / "summary.json")
        out["runs"].append(dict(key=k, complete=bool(s), **{f: (s or m).get(f) for f in ("source", "precision", "split", "segments", "decisions_different_from_reference",
            "test_f1", "time_ms_median", "time_ms_p95", "time_ms_max", "flash_bytes", "static_ram_bytes", "stack_bytes")}))
    if not keys: return out
    key = key if key in keys else keys[0]
    f, m, s = LOGS / key / "segments.csv", read_json(LOGS / key / "meta.json"), read_json(LOGS / key / "summary.json")
    if f.exists():
        text = f.read_text(); text = text[:text.rfind("\n") + 1]
        out["rows"] = [[r["segment"], r["channel"], int(r["samples"]), int(r["label"]), float(r["raw"]), int(r["decision"]),
                        int(r["reference_decision"]), num(r["time_ms"])] for r in csv.DictReader(text.splitlines())]
    age = time.time() - f.stat().st_mtime if f.exists() else 0
    out.update(key=key, meta=m, summary=s, status="Complete" if s else "Stopped early" if age > 30 else "Receiving")
    return out

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        if self.headers.get("Host", "").split(":")[0] not in ("localhost", "127.0.0.1"): return self.send_error(403)
        u = urlsplit(self.path)
        if u.path in ("/", "/app.js", "/style.css"):
            name = u.path[1:] or "index.html"
            body, mime = (HERE / name).read_bytes(), {"html": "text/html", "js": "text/javascript", "css": "text/css"}[name.split(".")[-1]]
        elif u.path == "/api":
            body, mime = json.dumps(snapshot(parse_qs(u.query).get("run", [""])[0]), allow_nan=False).encode(), "application/json"
        else: return self.send_error(404)
        self.send_response(200)
        for k, v in (("Content-Type", mime + "; charset=utf-8"), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff"),
                     ("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")): self.send_header(k, v)
        self.end_headers()
        try: self.wfile.write(body)
        except BrokenPipeError: pass

if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__); a.add_argument("--port", type=int, default=8766); a = a.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", a.port), Handler) as server:
        print(f"Dashboard: http://127.0.0.1:{a.port}/  (Ctrl+C stops it)", flush=True)
        try: server.serve_forever()
        except KeyboardInterrupt: pass
