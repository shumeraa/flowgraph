"""Optional browser page for grading review/. Reads and writes the same answers CSV files as grading by hand in VS Code.
Usage: python rv_serve.py [port=8765]      (reachable from this machine only, and only with the secret in the printed link)"""
import csv, json, os, re, secrets, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
from sn_common import ROOT
from rv_build import COLS, RV

TOK, LOCK, PAGE = secrets.token_urlsafe(8), threading.Lock(), ROOT / "src/rv_page.html"
okset, okkind = re.compile(r"set_\d+").fullmatch, COLS.__contains__


def sheet(st, kind, name):
    """This reviewer's answers: answers.csv without a name, answers_<name>.csv (starts empty) with one."""
    D = RV / st / kind; p = D / (f"answers_{name}.csv" if name else "answers.csv")
    if p.exists(): rows = [{c: r.get(c) or "" for c in COLS[kind]} for r in csv.DictReader(open(p, newline=""))]
    else: rows = [{c: r["image"] if c == "image" else "" for c in COLS[kind]} for r in csv.DictReader(open(D / "answers.csv", newline=""))]
    return p, rows


class Hd(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, body, typ="application/json", code=200):
        body = body if isinstance(body, bytes) else (body if isinstance(body, str) else json.dumps(body)).encode()
        self.send_response(code); self.send_header("Content-Type", typ); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def args(self):
        u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}; parts = [x for x in u.path.split("/") if x] or [""]
        return (parts[1:] if parts[0] == TOK else None), q, re.sub(r"[^A-Za-z0-9-]", "", q.get("name", ""))[:30]

    def do_GET(self):
        p, q, name = self.args()
        if p is None: return self.send("wrong link", "text/plain", 403)
        if p == []: return self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
        if p == ["sets"]: return self.send(sorted(d.name for d in RV.glob("set_*")))
        if p == ["sheet"] and okset(q.get("set", "")):
            out = []
            for k in COLS:
                if not (RV / q["set"] / k).exists(): continue
                key = json.load(open(RV / "key" / f"{q['set']}_{k}.json"))
                for r in sheet(q["set"], k, name)[1]:
                    x = key[r["image"]]; out.append(dict(kind=k, row=r, info={a: x[a] for a in ("objects", "relations", "n", "found") if a in x}))
            return self.send(out)
        if p[0] == "img" and len(p) in (4, 5) and okset(p[1]) and okkind(p[2]) and (len(p) == 4 or p[3] == "m1_says") and re.fullmatch(r"\d+\.jpg", p[-1]):
            f = RV.joinpath(*p[1:])
            if f.exists(): return self.send(f.read_bytes(), "image/jpeg")
        self.send("not found", "text/plain", 404)

    def do_POST(self):
        p, q, name = self.args()
        if p != ["save"]: return self.send("no", "text/plain", 403)
        b = json.loads(self.rfile.read(min(int(self.headers["Content-Length"]), 100000)))
        if not (okset(b["set"]) and okkind(b["kind"])): return self.send("bad", "text/plain", 400)
        with LOCK:
            f, rows = sheet(b["set"], b["kind"], name)
            for r in rows:
                if r["image"] == b["row"]["image"]: r.update({c: str(b["row"].get(c, "")) for c in COLS[b["kind"]][1:]})
            tmp = f.with_suffix(".tmp")
            with open(tmp, "w", newline="") as fh: w = csv.DictWriter(fh, COLS[b["kind"]], lineterminator="\n"); w.writeheader(); w.writerows(rows)
            os.replace(tmp, f)
        self.send({"ok": True})


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    s = ThreadingHTTPServer(("127.0.0.1", port), Hd); print(f"Open http://localhost:{port}/{TOK}/   (Ctrl-C to stop)", flush=True)
    try: s.serve_forever()
    except KeyboardInterrupt: pass
