#!/usr/bin/env python3
"""BigAI: run one language model across the PCs on your network.

  python bigai.py

Run the same app on every PC. They find each other; type the code shown on one PC
into another to let that PC borrow its memory.

Needs only Python 3.9+. The llama.cpp engine is downloaded on first run.
"""
import argparse, atexit, ctypes, hashlib, hmac, http.client, ipaddress, json, os, platform
import re, secrets, shutil, signal, socket, subprocess, sys, tarfile, threading, time
import urllib.request, webbrowser, zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENGINE, MODELS = ROOT / "engine", ROOT / "models"
BUILD = "b13368"  # both PCs must run the same engine build
UI_PORT, LLAMA_PORT = 8800, 8801
ANNOUNCE_PORT, CONTROL_PORT, GATE_PORT, RPC_PORT = 48800, 48801, 48802, 48803
GB = 1e9
ENGINES = {  # (system, machine, cuda) -> (archive, sha256)
    ("Linux", "x64", True): (f"llama-{BUILD}-bin-ubuntu-cuda-13.5-x64.tar.gz", "5e02a5c20816617e12a1a80bccb28adb796effd60a277280bedece458d7f3ebd"),
    ("Linux", "x64", False): (f"llama-{BUILD}-bin-ubuntu-x64.tar.gz", "20bc773e5520fd593df1cd7f51d9845f4b7e565296fbda940db739727358ba83"),
    ("Windows", "x64", False): (f"llama-{BUILD}-bin-win-cpu-x64.zip", "6ddc1b22f4d41c191097cb1474e6ccc64d76f006c2b178cb04c61e64cddc103f"),
}
HF = "https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/main/"
CATALOG = [
    ("Qwen3.6-35B-A3B-UD-IQ3_S.gguf", "Small quant. Best chance of fitting on one PC."),
    ("Qwen3.6-35B-A3B-UD-IQ4_XS.gguf", "Better quality, more memory."),
    ("Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf", "Best quality here. Needs two PCs."),
]
CATALOG_GB = {CATALOG[0][0]: 13.7, CATALOG[1][0]: 17.7, CATALOG[2][0]: 22.4}


# ---------------------------------------------------------------- this machine
def memory():
    """(total, available) RAM in bytes."""
    if sys.platform == "win32":
        class Status(ctypes.Structure):
            _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in ("total", "avail", "tp", "ap", "tv", "av", "ae")]
        s = Status()
        s.len = ctypes.sizeof(s)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return s.total, s.avail
    info = dict(l.split(":", 1) for l in open("/proc/meminfo"))
    return tuple(int(info[k].split()[0]) * 1024 for k in ("MemTotal", "MemAvailable"))


def cpu_name():
    try:
        name = re.search(r"model name\s*:\s*(.+)", open("/proc/cpuinfo").read()).group(1)
    except (OSError, AttributeError):
        name = platform.processor() or "CPU"
    return re.sub(r"\((R|TM)\)|\bCPU\b|@.*", "", name).strip()


def gpu():
    """First NVIDIA GPU as (name, total, free), or None. Only the Linux engine uses it."""
    if sys.platform != "linux":
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        name, total, free = out.splitlines()[0].split(",")
        return name.replace("NVIDIA", "").strip(), int(total) * 2**20, int(free) * 2**20
    except (OSError, IndexError, ValueError, subprocess.SubprocessError):
        return None


def ensure_engine(cuda):
    folder = ENGINE / ("cuda" if cuda else "cpu")
    exe = ".exe" if sys.platform == "win32" else ""
    if (folder / f"ggml-rpc-server{exe}").exists():
        return folder
    machine = "x64" if platform.machine().lower() in ("x86_64", "amd64") else platform.machine()
    if (platform.system(), machine, cuda) not in ENGINES:
        sys.exit(f"No ready-made engine for {platform.system()} {machine}.")
    name, digest = ENGINES[platform.system(), machine, cuda]
    print(f"Downloading the engine ({name})...", flush=True)
    ENGINE.mkdir(exist_ok=True)
    archive, tmp = ENGINE / name, ENGINE / (folder.name + ".tmp")
    urllib.request.urlretrieve(f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}/{name}", archive)
    with open(archive, "rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != digest:
        archive.unlink()
        sys.exit("The engine download is damaged (checksum mismatch). Run this again.")
    shutil.rmtree(tmp, ignore_errors=True)
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(tmp)
    else:
        with tarfile.open(archive) as t:
            t.extractall(tmp, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
    found = next(tmp.rglob(f"ggml-rpc-server{exe}")).parent
    found.rename(folder)
    shutil.rmtree(tmp, ignore_errors=True)
    archive.unlink()
    return folder


def spawn(folder, program, args, log, **extra):
    env = {**os.environ, **extra}
    libs = [str(folder)] + [p for p in ("/opt/cuda/lib", "/usr/local/cuda/lib64") if os.path.isdir(p)]
    env["LD_LIBRARY_PATH"] = os.pathsep.join(libs + [env.get("LD_LIBRARY_PATH", "")]).rstrip(os.pathsep)
    exe = folder / (program + (".exe" if sys.platform == "win32" else ""))
    return subprocess.Popen([str(exe), *map(str, args)], env=env, stdout=log, stderr=subprocess.STDOUT)


def end(proc):
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


class Handler(BaseHTTPRequestHandler):
    timeout = 30

    def log_message(self, *a):
        pass

    def reply(self, data, code=200, kind="application/json"):
        body = data if isinstance(data, bytes) else json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def body(self, limit):
        n = int(self.headers.get("Content-Length") or 0)
        if not 0 <= n <= limit:
            raise ValueError("Request too large")
        data = json.loads(self.rfile.read(n) or b"{}")
        if not isinstance(data, dict):
            raise ValueError("Bad request")
        return data


# ---------------------------------------------------------------- lending this PC
def new_code():
    return f"{secrets.randbelow(10**6):06d}"


class Lender:
    """Lets paired PCs use this one. The engine only starts once somebody has paired."""

    def __init__(self, folder, has_gpu, describe):
        self.folder, self.has_gpu, self.describe = folder, has_gpu, describe
        self.id, self.code = secrets.token_hex(8), new_code()
        self.allowed, self.fails, self.locked_until = {}, 0, 0
        self.lock, self.proc = threading.RLock(), None

    def info(self, ip):
        return {**self.describe(), "app": "bigai", "id": self.id, "build": BUILD, "paired": ip in self.allowed}

    def pair(self, ip, code, name):
        with self.lock:
            if time.time() < self.locked_until:
                return "Too many wrong codes. Wait a minute, then use the new code."
            if hmac.compare_digest(str(code).encode(), self.code.encode()):
                self.allowed[ip] = str(name)[:60] or ip
                self.fails = 0
                self.start_rpc()
                return None
            self.fails += 1
            if self.fails >= 5:
                self.fails, self.locked_until, self.code = 0, time.time() + 60, new_code()
            return "That code doesn't match the one on the other PC."

    def start_rpc(self):
        # The engine's RPC server has no login, so it only listens on this PC.
        with self.lock:
            if self.allowed and (not self.proc or self.proc.poll() is not None):
                threads = max(1, (os.cpu_count() or 2) // 2)
                devices = "CUDA0,CPU" if self.has_gpu else "CPU"
                with open(ROOT / "lending.log", "ab") as log:
                    self.proc = spawn(self.folder, "ggml-rpc-server", ["-H", "127.0.0.1", "-p", RPC_PORT,
                                      "-t", threads, "-d", devices, "-c"], log)

    def stop(self):
        with self.lock:
            self.allowed, self.code = {}, new_code()
            proc, self.proc = self.proc, None
        end(proc)

    def gate(self, srv):
        """Pass traffic to the RPC server, but only from paired PCs."""
        while True:
            try:
                client, (ip, _) = srv.accept()
            except OSError:
                time.sleep(0.2)
                continue
            if ip in self.allowed:
                threading.Thread(target=self.connect, args=(client,), daemon=True).start()
            else:
                client.close()

    def connect(self, client):
        self.start_rpc()
        for _ in range(40):  # the engine needs a moment after it starts
            try:
                upstream = socket.create_connection(("127.0.0.1", RPC_PORT), 5)
                break
            except OSError:
                time.sleep(0.25)
        else:
            return client.close()
        upstream.settimeout(None)
        for a, b in ((client, upstream), (upstream, client)):
            a.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            threading.Thread(target=self.pipe, args=(a, b), daemon=True).start()

    @staticmethod
    def pipe(a, b):
        buf = memoryview(bytearray(1 << 20))
        try:
            while n := a.recv_into(buf):
                b.sendall(buf[:n])
        except OSError:
            pass
        for s in (a, b):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def announce(self):
        msg = json.dumps({"app": "bigai", "id": self.id}).encode()
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        while True:
            try:
                s.sendto(msg, ("255.255.255.255", ANNOUNCE_PORT))
            except OSError:
                pass
            time.sleep(2)

    def serve(self):
        lender = self

        class Control(Handler):
            def do_GET(self):
                ok = self.path == "/info"
                self.reply(lender.info(self.client_address[0]) if ok else {}, 200 if ok else 404)

            def do_POST(self):
                try:
                    d = self.body(1000)
                    err = lender.pair(self.client_address[0], d.get("code", ""), d.get("name", ""))
                    self.reply({"error": err} if err else {"ok": True}, 403 if err else 200)
                except ValueError:
                    self.reply({"error": "Bad request"}, 400)

        control = ThreadingHTTPServer(("0.0.0.0", CONTROL_PORT), Control)
        gate = socket.create_server(("0.0.0.0", GATE_PORT))
        atexit.register(self.stop)
        for job, args in ((control.serve_forever, ()), (self.gate, (gate,)), (self.announce, ())):
            threading.Thread(target=job, args=args, daemon=True).start()


# ---------------------------------------------------------------- the app
def private_ip(text):
    ip = ipaddress.IPv4Address(str(text).strip())
    if not (ip.is_private or ip.is_loopback):
        raise ValueError("That isn't an address on your local network.")
    return str(ip)


class BigAI:
    def __init__(self):
        self.gpu = gpu()
        self.folder = ensure_engine(bool(self.gpu))
        self.lock = threading.RLock()
        self.peers, self.downloads = {}, {}
        self.proc, self.status, self.error, self.model, self.used = None, "idle", "", None, []
        self.info_cache = (0, None)
        self.lender = Lender(self.folder, bool(self.gpu), self.me)
        self.key = secrets.token_hex(16)  # keeps web pages and other programs out of the engine

    # --- finding PCs
    def listen(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("", ANNOUNCE_PORT))
        while True:
            try:
                data, (ip, _) = s.recvfrom(1024)
                msg = json.loads(data)
                if msg.get("app") == "bigai" and msg["id"] != self.lender.id:
                    known = self.peers.get(str(msg["id"]))
                    # One PC can be heard on two addresses; keep the first that works.
                    if not known or time.time() - known["seen"] > 6 or known["ip"] == ip:
                        self.refresh(private_ip(ip))
            except (OSError, ValueError, KeyError, AttributeError, TypeError):
                pass

    def refresh(self, ip):
        c = http.client.HTTPConnection(ip, CONTROL_PORT, timeout=2)
        try:
            c.request("GET", "/info")
            d = json.loads(c.getresponse().read(10000))
        finally:
            c.close()
        if d.get("app") != "bigai":
            raise ValueError("BigAI isn't running there.")
        if d["id"] == self.lender.id:
            raise ValueError("That's this PC.")
        for old in [k for k, p in self.peers.items() if p["ip"] == ip and k != d["id"]]:
            self.peers.pop(old, None)  # BigAI was restarted there
        g = d.get("gpu")
        self.peers[str(d["id"])] = {
            "id": str(d["id"]), "ip": ip, "seen": time.time(), "name": str(d["name"])[:60], "cpu": str(d["cpu"])[:60],
            "ram_total": int(d["ram_total"]), "ram_free": int(d["ram_free"]),
            "gpu": g and {"name": str(g["name"])[:60], "total": int(g["total"]), "free": int(g["free"])},
            "paired": bool(d["paired"]), "same_build": d["build"] == BUILD}

    def add(self, ip):
        try:
            self.refresh(private_ip(ip))
        except ipaddress.AddressValueError:
            raise ValueError("Type an address like 192.168.1.20.")
        except (OSError, http.client.HTTPException):
            raise ValueError(f"No answer from {ip}. Is BigAI running there?")

    def pair(self, pid, code):
        peer = self.peers[pid]
        c = http.client.HTTPConnection(peer["ip"], CONTROL_PORT, timeout=4)
        try:
            c.request("POST", "/pair", json.dumps({"code": re.sub(r"\s", "", str(code)), "name": socket.gethostname()}))
            d = json.loads(c.getresponse().read(10000))
        except OSError:
            raise ValueError("That PC stopped answering.")
        finally:
            c.close()
        if d.get("error"):
            raise ValueError(str(d["error"])[:200])
        self.refresh(peer["ip"])

    # --- models
    def models(self):
        out, names = [], [c[0] for c in CATALOG]
        for name, note in CATALOG:
            f, part = MODELS / name, MODELS / (name + ".part")
            size = f.stat().st_size if f.exists() else int(CATALOG_GB[name] * GB)
            d = self.downloads.get(name, {})
            out.append({"file": name, "note": note, "size": size, "ready": f.exists(),
                        "done": part.stat().st_size if part.exists() else 0,
                        "downloading": bool(d.get("active")), "error": d.get("error", "")})
        for f in sorted(MODELS.glob("*.gguf")):
            if f.name not in names:
                out.append({"file": f.name, "note": "From your models folder.", "size": f.stat().st_size,
                            "ready": True, "done": 0, "downloading": False, "error": ""})
        return out

    def download(self, name):
        if name not in CATALOG_GB:
            raise ValueError("Unknown model")
        with self.lock:
            if self.downloads.get(name, {}).get("active") or (MODELS / name).exists():
                return
            if shutil.disk_usage(MODELS).free < (CATALOG_GB[name] + 2) * GB:
                raise ValueError("Not enough free disk space for this model.")
            job = self.downloads[name] = {"active": True, "cancel": False}
        threading.Thread(target=self.fetch, args=(name, job), daemon=True).start()

    def fetch(self, name, job):
        part = MODELS / (name + ".part")
        try:
            have = part.stat().st_size if part.exists() else 0
            req = urllib.request.Request(HF + name, headers={"Range": f"bytes={have}-"})
            with urllib.request.urlopen(req, timeout=30) as r:
                resumed = r.status == 206
                total = int(r.headers["Content-Range"].split("/")[1]) if resumed else int(r.headers["Content-Length"])
                with open(part, "ab" if resumed else "wb") as f:
                    while chunk := r.read(1 << 20):
                        if job["cancel"]:
                            return
                        f.write(chunk)
            if part.stat().st_size != total:
                raise OSError("connection dropped")
            part.rename(MODELS / name)
        except Exception as e:
            job["error"] = f"Download stopped ({e}). Click again to resume."
        finally:
            job["active"] = False

    # --- running
    def start(self, name, peer_ids):
        with self.lock:
            if self.status in ("loading", "ready"):
                raise ValueError("A model is already running.")
            if name not in [m["file"] for m in self.models() if m["ready"]]:
                raise ValueError("Download that model first.")
            peers = []
            for pid in peer_ids:
                p = self.peers.get(pid)
                if not p or time.time() - p["seen"] > 8:
                    raise ValueError("A selected PC went offline.")
                if not p["paired"] or not p["same_build"]:
                    raise ValueError(f"{p['name']} isn't paired, or runs a different BigAI version.")
                peers.append(p)
            args = ["-m", MODELS / name, "--host", "127.0.0.1", "--port", LLAMA_PORT, "-c", 8192, "-np", 1,
                    "--fit", "on", "--jinja", "--no-webui"]
            # Memory (MiB) to leave free per device: helpers (GPU, then RAM), then our GPU. A helper's
            # engine reports all its RAM as free, so what is already in use there has to be added.
            spare = []
            for p in peers:
                spare += [768] if p["gpu"] else []
                spare.append(int((p["ram_total"] - p["ram_free"] + 1.5 * GB) / 2**20))
            spare += [768] if self.gpu else []
            if spare:
                args += ["--fit-target", ",".join(map(str, spare))]
            if peers:
                args += ["--rpc", ",".join(f"{p['ip']}:{GATE_PORT}" for p in peers)]
            with open(ROOT / "engine.log", "wb") as log:
                self.proc = spawn(self.folder, "llama-server", args, log, LLAMA_API_KEY=self.key)
            self.status, self.error, self.model = "loading", "", name
            self.used = [p["name"] for p in peers]
            threading.Thread(target=self.watch, args=(self.proc,), daemon=True).start()

    def watch(self, proc):
        while proc.poll() is None:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{LLAMA_PORT}/health", timeout=2) as r:
                    ok = r.status == 200
            except OSError:
                ok = False
            with self.lock:
                if self.proc is proc and self.status == "loading" and ok:
                    self.status = "ready"
            time.sleep(1)
        with self.lock:
            if self.proc is proc:
                lines = (ROOT / "engine.log").read_text(errors="replace").splitlines()
                bad = [l for l in lines if re.search(r"error|failed|unable|out of memory", l, re.I)]
                self.proc, self.status = None, "failed"
                self.error = (bad or lines or ["The engine stopped."])[-1][-300:]

    def stop(self):
        with self.lock:
            proc, self.proc, self.status, self.model, self.used = self.proc, None, "idle", None, []
        end(proc)

    def me(self):
        when, val = self.info_cache
        if time.time() - when > 2:
            total, free = memory()
            g = gpu() if self.gpu else None
            val = {"name": socket.gethostname(), "cpu": cpu_name(), "ram_total": total, "ram_free": free,
                   "gpu": g and {"name": g[0], "total": g[1], "free": g[2]}}
            self.info_cache = (time.time(), val)
        return val

    def state(self):
        now = time.time()
        return {"me": self.me(), "models": self.models(), "status": self.status, "error": self.error,
                "model": self.model, "used": self.used,
                "code": self.lender.code, "helping": list(self.lender.allowed.values()),
                "peers": [{**p, "online": now - p["seen"] < 8} for p in list(self.peers.values()) if now - p["seen"] < 60]}

    def run(self, open_browser):
        app = self
        hosts = {f"127.0.0.1:{UI_PORT}", f"localhost:{UI_PORT}"}

        class App(Handler):
            def ours(self):
                # Stops other websites from driving this app through the browser.
                origin = self.headers.get("Origin")
                return self.headers.get("Host") in hosts and (not origin or origin.removeprefix("http://") in hosts)

            def do_GET(self):
                if not self.ours():
                    return self.reply({"error": "Forbidden"}, 403)
                if self.path == "/":
                    return self.reply((ROOT / "ui.html").read_bytes(), kind="text/html; charset=utf-8")
                if self.path == "/api/state":
                    return self.reply(app.state())
                self.reply({"error": "Not found"}, 404)

            def do_POST(self):
                if not self.ours() or self.headers.get("Content-Type") != "application/json":
                    return self.reply({"error": "Forbidden"}, 403)
                try:
                    d = self.body(4_000_000)
                    if self.path == "/api/chat":
                        return self.chat(d)
                    actions = {
                        "/api/add": lambda: app.add(d["ip"]),
                        "/api/pair": lambda: app.pair(d["id"], d["code"]),
                        "/api/download": lambda: app.download(d["file"]),
                        "/api/cancel": lambda: app.downloads.get(d["file"], {}).update(cancel=True),
                        "/api/start": lambda: app.start(d["file"], d.get("peers", [])),
                        "/api/stop": app.stop,
                        "/api/unshare": app.lender.stop,
                    }
                    if self.path not in actions:
                        return self.reply({"error": "Not found"}, 404)
                    actions[self.path]()
                    self.reply(app.state())
                except KeyError:
                    self.reply({"error": "That PC is no longer listed."}, 400)
                except (ValueError, OSError) as e:
                    self.reply({"error": str(e)}, 400)

            def chat(self, d):
                if app.status != "ready":
                    return self.reply({"error": "Start a model first."}, 409)
                payload = json.dumps({"messages": d["messages"], "stream": True,
                                      "chat_template_kwargs": {"enable_thinking": bool(d.get("think"))}})
                c = http.client.HTTPConnection("127.0.0.1", LLAMA_PORT, timeout=900)
                try:
                    c.request("POST", "/v1/chat/completions", payload,
                              {"Content-Type": "application/json", "Authorization": f"Bearer {app.key}"})
                    r = c.getresponse()
                    if r.status != 200:
                        err = json.loads(r.read() or b"{}").get("error", {})
                        return self.reply({"error": err.get("message", "The model couldn't answer.")}, 502)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.close_connection = True
                    while line := r.readline():
                        self.wfile.write(line)
                        self.wfile.flush()
                except (OSError, http.client.HTTPException):
                    self.close_connection = True  # browser pressed Stop, or the engine died
                finally:
                    c.close()

        MODELS.mkdir(exist_ok=True)
        atexit.register(self.stop)
        self.lender.serve()
        server = ThreadingHTTPServer(("127.0.0.1", UI_PORT), App)
        threading.Thread(target=self.listen, daemon=True).start()
        url = f"http://localhost:{UI_PORT}"
        print(f"BigAI is running at {url}  (Ctrl+C to quit)\n"
              f"Pairing code for this PC: {self.lender.code}", flush=True)
        if open_browser:
            webbrowser.open(url)
        server.serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run one language model across the PCs on your network.")
    ap.add_argument("--no-browser", action="store_true", help="don't open the browser")
    opts = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
    try:
        with socket.socket() as probe:
            running = probe.connect_ex(("127.0.0.1", UI_PORT)) == 0
        if running:
            print(f"BigAI is already running at http://localhost:{UI_PORT}")
            if not opts.no_browser:
                webbrowser.open(f"http://localhost:{UI_PORT}")
        else:
            BigAI().run(not opts.no_browser)
    except KeyboardInterrupt:
        pass
