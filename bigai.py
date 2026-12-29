#!/usr/bin/env python3
"""BigAI: run one language model across the PCs on your network.

  python bigai.py

Run the same app on every PC. Press Connect on one and Allow on the other, then start a
model on one of them. It can use the memory of both.

Needs only Python 3.9+. The llama.cpp engine is downloaded on first run.
"""
import argparse, atexit, ctypes, hashlib, hmac, http.client, ipaddress, json, os, platform
import re, secrets, shutil, signal, socket, socketserver, subprocess, sys, tarfile, threading, time
import urllib.request, webbrowser, zipfile
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENGINE, MODELS = ROOT / "engine", ROOT / "models"
BUILD = "b13368"  # both PCs must run the same engine build
UI_PORT, LLAMA_PORT = 8800, 8801
ANNOUNCE_PORT, CONTROL_PORT, GATE_PORT, RPC_PORT = 48800, 48801, 48802, 48803
GB = 1e9
PROTO = 2  # how PCs talk to each other; raise it when that changes
CONFIG = ROOT / "config.json"  # this PC's name and its connections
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
        if sys.platform == "win32":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                name = winreg.QueryValueEx(k, "ProcessorNameString")[0]
        else:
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


def check_windows():
    """The engine needs Microsoft's C++ runtime, which a fresh Windows doesn't have."""
    system = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    if not all((system / dll).exists() for dll in ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll")):
        sys.exit("\nWindows is missing a Microsoft component that BigAI needs.\n\n"
                 "  1. Download and install it: https://aka.ms/vs/17/release/vc_redist.x64.exe\n"
                 "  2. Run BigAI again.\n")
    # If the engine can't start, let it fail right away instead of waiting behind an error window.
    ctypes.windll.kernel32.SetErrorMode(0x8001)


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
    proc = subprocess.Popen([str(exe), *map(str, args)], env=env, stdout=log, stderr=subprocess.STDOUT)
    if sys.platform == "win32":
        tie_to_us(proc)
    return proc


JOB = None


def tie_to_us(proc):
    """Windows keeps started programs running when the window closes. A job object ends them with us."""
    global JOB
    k = ctypes.windll.kernel32
    if JOB is None:
        k.CreateJobObjectW.restype = ctypes.c_void_p
        JOB = ctypes.c_void_p(k.CreateJobObjectW(None, None))
        limits = ctypes.create_string_buffer(144)  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION on x64
        limits[16:20] = (0x2000).to_bytes(4, "little")  # LimitFlags = KILL_ON_JOB_CLOSE
        k.SetInformationJobObject(JOB, 9, limits, len(limits))
    k.AssignProcessToJobObject(JOB, ctypes.c_void_p(int(proc._handle)))


def bytes_read(proc):
    """How much a program has read from disk so far, or None if the system won't say."""
    try:
        if sys.platform == "win32":
            counters = (ctypes.c_ulonglong * 6)()
            ok = ctypes.windll.kernel32.GetProcessIoCounters(ctypes.c_void_p(int(proc._handle)), counters)
            return counters[3] if ok else None
        with open(f"/proc/{proc.pid}/io") as f:
            return int(re.search(r"rchar: (\d+)", f.read())[1])
    except (OSError, TypeError):
        return None


def end(proc):
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


class Server(ThreadingHTTPServer):
    def server_bind(self):
        # The standard version also looks up this PC's network name, which can take many seconds.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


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


# ---------------------------------------------------------------- load on this PC
class Monitor:
    """Samples CPU, memory and GPU in the background so pages and other PCs get quick answers."""

    def __init__(self, has_gpu):
        self.has_gpu, self.cpu_name, self.last = has_gpu, cpu_name(), None
        self.sample()
        threading.Thread(target=self.loop, daemon=True).start()

    @staticmethod
    def cpu_times():
        """(busy, total) since boot, in any unit."""
        if sys.platform == "win32":
            idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))
            ctypes.windll.kernel32.GetSystemTimes(*map(ctypes.byref, (idle, kernel, user)))
            total = kernel.value + user.value  # kernel time includes idle time
            return total - idle.value, total
        with open("/proc/stat") as f:
            t = [int(x) for x in f.readline().split()[1:9]]
        return sum(t) - t[3] - t[4], sum(t)

    def sample(self):
        now, cpu = self.cpu_times(), 0
        if self.last and now[1] > self.last[1]:
            cpu = 100 * (now[0] - self.last[0]) / (now[1] - self.last[1])
        self.last = now
        total, free = memory()
        g = gpu() if self.has_gpu else None
        self.now = {"cpu": self.cpu_name, "cpu_load": round(min(100, max(0, cpu))), "ram_total": total,
                    "ram_free": free, "gpu": g and {"name": g[0], "total": g[1], "free": g[2]}}

    def loop(self):
        while True:
            time.sleep(1.5)
            try:
                self.sample()
            except (OSError, ValueError):
                pass


# ---------------------------------------------------------------- other PCs
class Network:
    """Finds other PCs, connects to them, and lets connected ones use this PC's memory.

    Connecting: one PC sends a random key, a person presses Allow on the other. From then on each
    side proves it knows the key by signing its own address, so the key isn't sent again.
    """

    def __init__(self, folder, has_gpu, monitor, run_info):
        self.folder, self.has_gpu, self.monitor, self.run_info = folder, has_gpu, monitor, run_info
        self.lock, self.proc, self.idle_since = threading.RLock(), None, 0
        self.peers, self.heard = {}, {}  # id -> what it told us; id -> (address, when)
        self.waiting, self.requests, self.declined = {}, {}, {}
        self.allowed = {}  # address -> (id, when it last proved the key)
        self.in_use = {}   # open engine connection -> address
        try:
            cfg = json.loads(CONFIG.read_text())
        except (OSError, ValueError):
            cfg = {}
        self.id = cfg.get("id") or secrets.token_hex(8)
        self.name = cfg.get("name") or socket.gethostname()
        self.links = cfg.get("links") or {}  # id -> name, key, ip
        self.save()

    def save(self):
        with self.lock:
            tmp = CONFIG.with_suffix(".tmp")
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as f:
                json.dump({"id": self.id, "name": self.name, "links": self.links}, f, indent=1)
            os.replace(tmp, CONFIG)

    def rename(self, name):
        name = " ".join(str(name).split())[:40]
        if not name:
            raise ValueError("Type a name first.")
        self.name = name
        self.save()

    @staticmethod
    def sign(key, ip, target):
        return hmac.new(key.encode(), f"{ip}|{target}".encode(), hashlib.sha256).hexdigest()

    # --- answering other PCs
    def relation(self, ip, headers):
        """How the calling PC stands with us: (id, linked / pending / declined / none)."""
        pid, proof = headers.get("X-BigAI-Id", ""), headers.get("X-BigAI-Proof", "").encode("latin-1", "ignore")
        with self.lock:
            def proves(entry):
                return entry and hmac.compare_digest(self.sign(entry["key"], ip, self.id).encode(), proof)
            if not proves(self.links.get(pid)) and proves(self.waiting.get(pid)):
                self.connected(pid, ip)  # only the PC we asked knows this key, so it said yes
            if proves(self.links.get(pid)):
                self.allowed[ip] = (pid, time.time())
                return pid, "linked"
            if proves(self.requests.get(pid)):
                return pid, "pending"
            return pid, "declined" if time.time() - self.declined.get(pid, 0) < 60 else "none"

    def info(self, ip, headers):
        pid, link = self.relation(ip, headers)
        m, run = self.monitor.now, self.run_info()
        out = {"app": "bigai", "proto": PROTO, "id": self.id, "name": self.name, "build": BUILD, "link": link,
               "cpu": m["cpu"], "ram_total": m["ram_total"], "gpu": m["gpu"], "windows": sys.platform == "win32",
               "busy": run["status"] in ("loading", "ready") or bool(self.in_use)}
        if link == "linked":
            out.update(ram_free=m["ram_free"], cpu_load=m["cpu_load"], run=run)
        return out

    def asked(self, ip, d):
        """Another PC wants to connect. Shown to the person here, who decides."""
        pid, key = str(d.get("id", "")), str(d.get("key", ""))
        if not re.fullmatch(r"[0-9a-f]{16}", pid) or not re.fullmatch(r"[0-9a-f]{64}", key) or pid == self.id:
            raise ValueError("Bad request")
        with self.lock:
            if time.time() - self.declined.get(pid, 0) < 60:
                return
            others = {k: r for k, r in self.requests.items() if r["ip"] != ip and k != pid}
            if len(others) >= 5:
                raise ValueError("Too many requests")
            self.requests = {**others, pid: {"name": str(d.get("name", ""))[:40] or ip, "ip": ip, "key": key,
                                             "when": time.time()}}

    def answer(self, pid, allow):
        with self.lock:
            r = self.requests.pop(pid, None)
            if not r:
                raise ValueError("That request has expired.")
            if allow:
                self.waiting.pop(pid, None)
                self.links[pid] = {"name": r["name"], "key": r["key"], "ip": r["ip"]}
                self.heard[pid] = (r["ip"], time.time())
                self.save()
            else:
                self.declined[pid] = time.time()

    # --- asking other PCs
    def call(self, ip, pid, method="GET", path="/info", body=None, timeout=3):
        entry = self.links.get(pid) or self.waiting.get(pid)
        c = http.client.HTTPConnection(ip, CONTROL_PORT, timeout=timeout)
        try:
            c.connect()
            headers = {"X-BigAI-Id": self.id}
            if entry:
                headers["X-BigAI-Proof"] = self.sign(entry["key"], c.sock.getsockname()[0], pid)
            c.request(method, path, None if body is None else json.dumps(body), headers)
            r = c.getresponse()
            d = json.loads(r.read(100_000))
            if not isinstance(d, dict):
                raise ValueError("Unexpected answer")
            return r.status, d
        finally:
            c.close()

    def refresh(self, ip, pid=None):
        d = self.call(ip, pid)[1]
        if d.get("app") != "bigai":
            raise ValueError("BigAI isn't running there.")
        if d["id"] == self.id:
            raise ValueError("That's this PC.")
        if d["id"] != pid:  # first contact, or another PC has this address now
            pid = str(d["id"])
            d = self.call(ip, pid)[1]
        g, run, link = d.get("gpu"), d.get("run"), d.get("link")
        with self.lock:
            if pid in self.waiting:
                w = self.waiting[pid]
                if link == "linked":
                    self.connected(pid, ip)
                elif link == "declined":
                    w["declined"] = w.get("declined") or time.time()
                elif link == "none" and time.time() - w["when"] > 6:
                    del self.waiting[pid]
            elif pid in self.links and link == "none":
                self.forget(pid)  # it disconnected us
            if pid in self.links and (self.links[pid]["ip"], self.links[pid]["name"]) != (ip, str(d["name"])[:40]):
                self.links[pid].update(ip=ip, name=str(d["name"])[:40])
                self.save()
            self.peers[pid] = {
                "id": pid, "ip": ip, "seen": time.time(), "name": str(d["name"])[:40], "cpu": str(d["cpu"])[:60],
                "ram_total": int(d["ram_total"]), "ram_free": int(d.get("ram_free") or 0),
                "cpu_load": int(d.get("cpu_load") or 0), "busy": bool(d.get("busy")),
                "windows": bool(d.get("windows")),
                "gpu": g and {"name": str(g["name"])[:60], "total": int(g["total"]), "free": int(g["free"])},
                "run": run if isinstance(run, dict) and link == "linked" else None,
                "up_to_date": d.get("proto") == PROTO and d["build"] == BUILD}
        return pid

    def connected(self, pid, ip):
        w = self.waiting.pop(pid)
        self.requests.pop(pid, None)
        self.links[pid] = {"name": w["name"], "key": w["key"], "ip": ip}
        self.allowed[ip] = (pid, time.time())
        self.save()

    def connect(self, pid):
        p = self.peers[pid]
        with self.lock:
            if pid in self.links:
                return
            if pid in self.requests:  # it already asked us, so this is a yes
                return self.answer(pid, True)
            w = {"name": p["name"], "key": secrets.token_hex(32), "ip": p["ip"], "when": time.time()}
        try:
            status, _ = self.call(p["ip"], pid, "POST", "/request", {"id": self.id, "name": self.name, "key": w["key"]})
        except (OSError, ValueError, http.client.HTTPException):
            raise ValueError(f"{p['name']} stopped answering.")
        if status != 200:
            raise ValueError(f"{p['name']} couldn't take the request. Update BigAI there and try again.")
        self.waiting[pid] = w

    def add(self, ip):
        try:
            ip = private_ip(ip)
            pid = self.refresh(ip)
        except ipaddress.AddressValueError:
            raise ValueError("Type an address like 192.168.1.20.")
        except (OSError, http.client.HTTPException, KeyError, TypeError):
            raise ValueError(f"No answer from {ip}. Is BigAI open there?")
        self.heard[pid] = (ip, time.time() + 600)  # keep trying it for a while, even without broadcasts
        self.connect(pid)

    def prepare(self, p):
        """Have a helper start its engine now. The first start can take longer than ours would wait."""
        try:
            status, d = self.call(p["ip"], p["id"], "POST", "/prepare", {}, timeout=45)
        except (OSError, ValueError, http.client.HTTPException):
            raise ValueError(f"{p['name']} stopped answering.")
        if status not in (200, 404):  # 404: an older version, which starts it when we connect
            raise ValueError(f"{p['name']} couldn't start its engine. Look in lending.log there.")

    def forget(self, pid):
        with self.lock:
            self.links.pop(pid, None)
            self.waiting.pop(pid, None)
            ips = [ip for ip, (who, _) in self.allowed.items() if who == pid]
            for ip in ips:
                del self.allowed[ip]
            using = any(ip in ips for ip in self.in_use.values())
            self.save()
        if using:
            self.stop_engine()

    def disconnect(self, pid):
        entry = self.links.get(pid)
        if entry:
            try:
                self.call(entry["ip"], pid, "POST", "/unlink", {})
            except (OSError, ValueError, http.client.HTTPException):
                pass  # it finds out the next time it asks
        self.forget(pid)

    # --- lending memory
    def start_engine(self):
        # The engine's RPC server has no login, so it only listens on this PC.
        with self.lock:
            if not self.proc or self.proc.poll() is not None:
                threads = max(1, (os.cpu_count() or 2) // 2)
                devices = "CUDA0,CPU" if self.has_gpu else "CPU"
                with open(ROOT / "lending.log", "wb") as log:
                    self.proc = spawn(self.folder, "ggml-rpc-server", ["-H", "127.0.0.1", "-p", RPC_PORT,
                                      "-t", threads, "-d", devices, "-c"], log)

    def stop_engine(self):
        with self.lock:
            proc, self.proc = self.proc, None
        end(proc)

    def gate(self, srv):
        """Pass traffic to the RPC server, but only from connected PCs."""
        while True:
            try:
                client, (ip, _) = srv.accept()
            except OSError:
                time.sleep(0.2)
                continue
            # Two models at once would fight over the same memory.
            ok = time.time() - self.allowed.get(ip, ("", 0))[1] < 30
            if ok and self.run_info()["status"] not in ("loading", "ready"):
                self.in_use[client] = ip
                threading.Thread(target=self.bridge, args=(client,), daemon=True).start()
            else:
                client.close()

    def reach_engine(self, wait=30):
        """Start the engine if needed and connect to it, or None if it doesn't come up."""
        self.idle_since = time.time()
        try:
            self.start_engine()
        except OSError:
            return None
        until = time.time() + wait
        while time.time() < until:
            try:
                return socket.create_connection(("127.0.0.1", RPC_PORT), 5)
            except OSError:
                proc = self.proc
                if not proc or proc.poll() is not None:
                    return None
                time.sleep(0.2)
        return None

    def bridge(self, client):
        upstream = self.reach_engine()
        if not upstream:
            self.in_use.pop(client, None)
            return client.close()
        upstream.settimeout(None)
        for a, b in ((client, upstream), (upstream, client)):
            a.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            threading.Thread(target=self.pipe, args=(a, b), daemon=True).start()

    def pipe(self, a, b):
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
            self.in_use.pop(s, None)

    # --- background jobs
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

    def listen(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("", ANNOUNCE_PORT))
        while True:
            try:
                data, (ip, _) = s.recvfrom(1024)
                msg = json.loads(data)
                pid = str(msg["id"])[:32]
                if msg.get("app") == "bigai" and pid != self.id and (pid in self.heard or len(self.heard) < 50):
                    old = self.heard.get(pid)
                    # A PC can be heard on two addresses; stay with one while it keeps working.
                    if not old or old[0] == ip or time.time() - self.peers.get(pid, {}).get("seen", 0) > 8:
                        self.heard[pid] = (private_ip(ip), time.time())
            except (OSError, ValueError, KeyError, AttributeError, TypeError):
                pass

    def poll(self):
        def visit(target):
            try:
                self.refresh(target[1], target[0])
            except (OSError, ValueError, KeyError, TypeError, AttributeError, http.client.HTTPException):
                pass

        with ThreadPoolExecutor(8) as pool:
            while True:
                now = time.time()
                with self.lock:
                    targets = {pid: e["ip"] for pid, e in [*self.links.items(), *self.waiting.items()]}
                    targets.update({pid: ip for pid, (ip, when) in self.heard.items() if now - when < 10})
                    self.requests = {k: r for k, r in self.requests.items() if now - r["when"] < 120}
                    self.waiting = {k: w for k, w in self.waiting.items()
                                    if now - w["when"] < 120 and now - w.get("declined", now) < 15}
                try:
                    list(pool.map(visit, targets.items()))
                except RuntimeError:
                    return  # the app is closing
                if self.in_use or not self.proc:
                    self.idle_since = now
                elif now - self.idle_since > 60:
                    self.stop_engine()  # nobody needs it; give the memory back
                time.sleep(2)

    def serve(self):
        net = self

        class Control(Handler):
            def do_GET(self):
                if self.path != "/info":
                    return self.reply({}, 404)
                self.reply(net.info(self.client_address[0], self.headers))

            def do_POST(self):
                ip = self.client_address[0]
                try:
                    d = self.body(2000)
                    if self.path == "/request":
                        net.asked(ip, d)
                    elif self.path == "/unlink":
                        pid, link = net.relation(ip, self.headers)
                        if link != "linked":
                            return self.reply({"error": "Not connected"}, 403)
                        net.forget(pid)
                    elif self.path == "/prepare":
                        if net.relation(ip, self.headers)[1] != "linked":
                            return self.reply({"error": "Not connected"}, 403)
                        engine = net.reach_engine()
                        if not engine:
                            return self.reply({"error": "The engine didn't start"}, 500)
                        engine.close()
                    elif self.path == "/pair":  # BigAI before connect requests existed
                        return self.reply({"error": "Update BigAI on your PC, then press Connect."}, 403)
                    else:
                        return self.reply({}, 404)
                    self.reply({"ok": True})
                except ValueError as e:
                    self.reply({"error": str(e)}, 400)

        control = Server(("0.0.0.0", CONTROL_PORT), Control)
        gate = socket.create_server(("0.0.0.0", GATE_PORT))
        atexit.register(self.stop_engine)
        for job, args in ((control.serve_forever, ()), (self.gate, (gate,)), (self.announce, ()),
                          (self.listen, ()), (self.poll, ())):
            threading.Thread(target=job, args=args, daemon=True).start()

    def view(self):
        now, out = time.time(), []
        for pid in {**self.peers, **self.links}:
            p = self.peers.get(pid) or {"id": pid, "seen": 0, "name": self.links[pid]["name"], "cpu": "", "gpu": None,
                                        "ip": self.links[pid]["ip"], "ram_total": 0, "ram_free": 0, "cpu_load": 0,
                                        "busy": False, "run": None, "up_to_date": True}
            w = self.waiting.get(pid)
            link = "linked" if pid in self.links else ("declined" if w.get("declined") else "waiting") if w else "none"
            online = now - p["seen"] < 12
            if online or link == "linked":
                out.append({**p, "online": online, "link": link, "run": p["run"] if online else None})
        return sorted(out, key=lambda p: (p["link"] != "linked", p["name"], p["id"]))


# ---------------------------------------------------------------- the app
def private_ip(text):
    ip = ipaddress.IPv4Address(str(text).strip())
    if not (ip.is_private or ip.is_loopback):
        raise ValueError("That isn't an address on your local network.")
    return str(ip)


class BigAI:
    def __init__(self):
        if sys.platform == "win32":
            check_windows()
        self.gpu = gpu()
        self.folder = ensure_engine(bool(self.gpu))
        self.lock = threading.RLock()
        self.downloads = {}
        self.proc, self.status, self.error, self.model = None, "idle", "", None
        self.started, self.progress, self.direct = 0, None, False
        self.used, self.alloc = [], {}  # the other PCs in use, and who holds how much
        self.key = secrets.token_hex(16)  # keeps web pages and other programs out of the engine
        self.monitor = Monitor(bool(self.gpu))
        self.net = Network(self.folder, bool(self.gpu), self.monitor, self.run_info)

    def run_info(self):
        return {"status": self.status, "model": self.model, "with": [p["id"] for p in self.used], "alloc": self.alloc,
                "progress": self.progress, "seconds": int(time.time() - self.started) if self.status == "loading" else 0}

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
            if self.net.in_use:
                raise ValueError("Another PC is running a model with this PC's memory. Use that one, or stop it there.")
            if name not in [m["file"] for m in self.models() if m["ready"]]:
                raise ValueError("Download that model first.")
            peers = []
            for pid in peer_ids:
                link = self.net.links.get(pid)
                if not link:
                    raise ValueError("Connect to that PC first.")
                try:
                    self.net.refresh(link["ip"], pid)  # it may have started something a moment ago
                except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException):
                    raise ValueError(f"{link['name']} is offline. Open BigAI there.")
                p = self.net.peers[pid]
                if pid not in self.net.links:
                    raise ValueError(f"{p['name']} disconnected. Connect to it again.")
                if not p["up_to_date"]:
                    raise ValueError(f"{p['name']} runs a different BigAI version. Update both PCs.")
                if p["busy"]:
                    raise ValueError(f"{p['name']} is already busy with a model. Stop that one first.")
                peers.append(p)
            for p in peers:
                self.net.prepare(p)
            args = ["-m", MODELS / name, "--host", "127.0.0.1", "--port", LLAMA_PORT, "-c", 8192, "-np", 1,
                    "--fit", "on", "--jinja", "--no-webui", "-lv", 4]
            here = self.monitor.now
            need = (MODELS / name).stat().st_size * 1.05 + 0.6 * GB
            graphics = sum(max(0, m["gpu"]["free"] - 0.8 * GB) for m in [here, *peers] if m["gpu"])
            room = [max(0, p["ram_free"] - 1.5 * GB) for p in peers]
            share = 1.0  # how much of their free RAM the helpers give
            if self.gpu or not any(p["gpu"] for p in peers):
                # Fill this PC first. What goes to a helper has to travel, and usually runs slower there.
                wanted = need - graphics - max(0, here["ram_free"] - 3 * GB)
                share = min(1, max(0.1, wanted / max(1, sum(room))))
            # Memory (MiB) to leave free per device: helpers (GPU, then RAM), then our GPU. The engine
            # on Linux reports all RAM as free, on Windows only what really is.
            spare = []
            for p, r in zip(peers, room):
                spare += [768] if p["gpu"] else []
                spare.append(int(((p["ram_free"] if p["windows"] else p["ram_total"]) - r * share) / 2**20))
            spare += [768] if self.gpu else []
            # Direct reading goes through the file once instead of twice, but then this PC's part has to
            # stay in RAM. If that would be tight, the default lets the system drop and re-read it.
            if need - graphics - sum(room) * share <= here["ram_free"] - 2.5 * GB:
                args += ["--load-mode", "dio"]
                self.direct = True
            else:
                self.direct = False
            if spare:
                args += ["--fit-target", ",".join(map(str, spare))]
            if peers:
                args += ["--rpc", ",".join(f"{p['ip']}:{GATE_PORT}" for p in peers)]
            with open(ROOT / "engine.log", "wb") as log:
                self.proc = spawn(self.folder, "llama-server", args, log, LLAMA_API_KEY=self.key)
            self.status, self.error, self.model, self.used, self.alloc = "loading", "", name, peers, {}
            self.started, self.progress = time.time(), None
            threading.Thread(target=self.watch, args=(self.proc,), daemon=True).start()

    def read_alloc(self):
        """Who holds how much of the model, from the engine's own log."""
        alloc, compute, rpc = {}, {}, []  # the engine numbers remote devices PC by PC, GPU before RAM
        for p in self.used:
            rpc += [(p["id"], "gpu")] if p["gpu"] else []
            rpc.append((p["id"], "ram"))
        for line in (ROOT / "engine.log").read_text(errors="replace").splitlines():
            if re.search(r"offloaded \d+/\d+ layers", line):
                alloc, compute = {}, {}  # earlier lines were trial runs
            m = re.search(r":\s+([A-Za-z_]+\d*)\S*\s+(?:\w+ )*buffer size =\s*([\d.]+) MiB", line)
            if not m:
                continue
            device, size = m[1], int(float(m[2]) * 2**20)
            if re.fullmatch(r"RPC\d+", device):
                if int(device[3:]) >= len(rpc):
                    continue
                pid, kind = rpc[int(device[3:])]
            else:
                pid = self.net.id
                kind = "gpu" if re.fullmatch(r"CUDA\d+", device) else "mapped" if device.endswith("_Mapped") else "ram"
            entry = alloc.setdefault(pid, {"gpu": 0, "ram": 0, "mapped": 0})
            if "compute buffer" in line:  # can be printed again with a new size
                entry[kind] -= compute.get(device, 0)
                compute[device] = size
            entry[kind] += size
        return alloc

    def watch(self, proc):
        lost, unreachable, size = None, False, (MODELS / self.model).stat().st_size
        while proc.poll() is None:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{LLAMA_PORT}/health", timeout=2) as r:
                    ok = r.status == 200
            except OSError:
                ok = False
            if self.status == "loading" and self.proc is proc:
                alloc = self.read_alloc()
                read = bytes_read(proc) if self.direct else None
                if read is not None:  # the last bit is setting up, not reading
                    self.progress = min(99, int(100 * read / size))
                with self.lock:
                    if self.proc is proc:
                        self.alloc = alloc
                        if ok:
                            self.status = "ready"
            if self.status == "loading" and self.used and self.proc is proc and re.search(
                    r"RPC handshake failed|[Ff]ailed to connect to", (ROOT / "engine.log").read_text(errors="replace")):
                unreachable = True
                end(proc)
            for p in list(self.used):
                gone = time.time() - self.net.peers.get(p["id"], p)["seen"] > 45
                if (gone or p["id"] not in self.net.links) and self.proc is proc:
                    lost = p["name"]  # the engine only notices at the next message, so stop it here
                    end(proc)
                    break
            time.sleep(1)
        with self.lock:
            if self.proc is proc:
                lines = (ROOT / "engine.log").read_text(errors="replace").splitlines()
                bad = [re.sub(r"^[\d.]+ [A-Z] ", "", l) for l in lines
                       if re.search(r"error|failed|unable|out of memory", l, re.I)]
                if self.status == "ready" and self.used:
                    lost = lost or self.used[0]["name"]
                self.proc, self.status, self.alloc = None, "failed", {}
                if unreachable:
                    self.error = f"Couldn't use {self.used[0]['name']}. Check that BigAI is open there and try again."
                elif lost:
                    self.error = f"The model stopped because {lost} disconnected or stopped answering."
                elif re.search(r"out of memory|(unable|failed) to allocate", "\n".join(bad), re.I):
                    self.error = ("Not enough free memory on the PCs you picked. Close some apps there, "
                                  "add a PC or pick a smaller model.")
                else:
                    self.error = (bad or lines or ["The engine stopped."])[-1][-300:]
                self.used = []

    def stop(self):
        with self.lock:
            proc, self.proc, self.status, self.model, self.used, self.alloc = self.proc, None, "idle", None, [], {}
        end(proc)

    def state(self):
        peers = self.net.view()
        lent = next((p["id"] for p in peers if p["run"] and p["run"].get("status") in ("loading", "ready")
                     and self.net.id in (p["run"].get("with") or [])), None)
        return {"me": {"id": self.net.id, "name": self.net.name, **self.monitor.now}, "peers": peers,
                "requests": [{"id": k, "name": r["name"], "ip": r["ip"]} for k, r in list(self.net.requests.items())],
                "models": self.models(), "run": self.run_info(), "error": self.error, "lent_to": lent}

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
                        "/api/add": lambda: app.net.add(d["ip"]),
                        "/api/connect": lambda: app.net.connect(d["id"]),
                        "/api/answer": lambda: app.net.answer(d["id"], d["allow"] is True),
                        "/api/disconnect": lambda: app.net.disconnect(d["id"]),
                        "/api/rename": lambda: app.net.rename(d["name"]),
                        "/api/download": lambda: app.download(d["file"]),
                        "/api/cancel": lambda: app.downloads.get(d["file"], {}).update(cancel=True),
                        "/api/start": lambda: app.start(d["file"], d.get("peers", [])),
                        "/api/stop": app.stop,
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
        self.net.serve()
        server = Server(("127.0.0.1", UI_PORT), App)
        url = f"http://localhost:{UI_PORT}"
        print(f"BigAI is running at {url}  (Ctrl+C to quit)", flush=True)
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
