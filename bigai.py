#!/usr/bin/env python3
"""BigAI: run one language model across the PCs on your network.

  python bigai.py

Run the same app on every PC. Press Connect on one and Allow on the other, then start a
model on one of them. It can use the memory of both.

Needs only Python 3.9+. The llama.cpp engine is downloaded on first run.
"""
import argparse, atexit, ctypes, hashlib, hmac, http.client, ipaddress, json, os, platform
import re, secrets, shutil, signal, socket, socketserver, struct, subprocess, sys, tarfile, threading, time
import urllib.error, urllib.parse, urllib.request, webbrowser, zipfile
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
CATALOG = [  # suggestions: (Hugging Face repo, file, GB in memory, GB that can stay on disk, note)
    ("unsloth/Qwen3.5-2B-GGUF", "Qwen3.5-2B-Q4_K_M.gguf", 1.3, 0, "Very small and quick. Good for trying BigAI out."),
    ("unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B-Q4_K_M.gguf", 2.7, 0, "Small and quick, for simple questions."),
    ("unsloth/gemma-4-E4B-it-GGUF", "gemma-4-E4B-it-Q4_K_M.gguf", 5.0, 0, "Google's small model for everyday chat."),
    ("unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q4_K_M.gguf", 5.7, 0, "A good all-rounder for a PC with little memory."),
    ("unsloth/gemma-4-12b-it-GGUF", "gemma-4-12b-it-Q4_K_M.gguf", 7.1, 0, "Google's medium model. Good at writing."),
    ("unsloth/gpt-oss-20b-GGUF", "gpt-oss-20b-Q4_K_M.gguf", 11.6, 0, "OpenAI's open model. Always thinks before it answers."),
    ("unsloth/gemma-4-26B-A4B-it-GGUF", "gemma-4-26B-A4B-it-UD-IQ4_XS.gguf", 13.6, 0, "Google's larger model. Quick for its size."),
    ("unsloth/Qwen3.6-35B-A3B-GGUF", "Qwen3.6-35B-A3B-UD-IQ3_S.gguf", 13.7, 0, "A large, quick model, compressed to fit on one PC."),
    ("unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf", 14.0, 11.5,
     "Newer than Qwen3.6, strongly compressed."),
    ("unsloth/Qwen3.8-27B-GGUF", "Qwen3.8-27B-UD-IQ4_XS.gguf", 14.4, 0, "Strong answers, but slow without a big graphics card."),
    ("unsloth/LFM2.5-24B-A2B-GGUF", "LFM2.5-24B-A2B-UD-Q4_K_XL.gguf", 14.9, 0, "Made to be quick on ordinary PCs."),
    ("unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF", "Qwen3-Coder-30B-A3B-Instruct-UD-Q4_K_XL.gguf", 17.7, 0, "For programming."),
    ("unsloth/Qwen3.6-35B-A3B-GGUF", "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf", 17.7, 0, "Better quality than the 13.7 GB version."),
    ("unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", 20.5, 11.5,
     "Better quality than the 14 GB version."),
    ("unsloth/Qwen3.6-35B-A3B-GGUF", "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf", 22.4, 0, "The best quality of Qwen3.6 here."),
]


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


# ---------------------------------------------------------------- models
HUB = "https://huggingface.co/"
PART = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")  # big models come in several files


CONTEXT = 8192  # tokens, unless the user picks something else
SETTINGS = {  # what can be changed per model: (type, lowest, highest)
    "context": (int, 1024, 1 << 20), "max_tokens": (int, 1, 1 << 20), "temperature": (float, 0, 2),
    "top_p": (float, 0, 1), "top_k": (int, 0, 1000), "repeat_penalty": (float, 0.5, 2),
}


def base(path):
    return path.rsplit("/", 1)[-1]


def model_facts(path):
    """From a model file: the longest context it was made for, and about how much memory each token of it takes."""
    sizes = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    try:
        with open(path, "rb") as f:
            def number(t):
                return struct.unpack("<" + sizes[t], f.read(struct.calcsize("<" + sizes[t])))[0]

            def text():
                n = number(10)
                if n > 1 << 24:
                    raise ValueError
                return f.read(n).decode("utf-8", "replace")

            def value(t):
                if t == 9:
                    kind, n = number(4), number(10)
                    if n > 1 << 16:
                        raise ValueError
                    return [value(kind) for _ in range(n)]
                return text() if t == 8 else number(t)

            if f.read(4) != b"GGUF":
                return {}
            number(4), number(10)
            facts = {}
            for _ in range(number(10)):
                name = text()
                if name.startswith("tokenizer."):
                    break  # long, and what we need comes before it
                facts[name.split(".", 1)[-1]] = value(number(4))
        layers, heads = facts["block_count"], facts["attention.head_count"]
        shared = facts.get("attention.head_count_kv", heads)
        first = heads[0] if isinstance(heads, list) else heads
        width = facts.get("attention.key_length") or facts["embedding_length"] // first
        per_layer = shared if isinstance(shared, list) else [shared] * layers
        if facts.get("full_attention_interval"):  # only some layers remember every token
            per_layer = per_layer[::facts["full_attention_interval"]]
        near = facts.get("attention.sliding_window_pattern")
        if isinstance(near, list) and len(near) == len(per_layer):
            per_layer = [n for n, windowed in zip(per_layer, near) if not windowed]
        return {"most": int(facts["context_length"]), "each": int(sum(per_layer) * width * 2 * 2)}  # keys + values, 16 bit
    except (OSError, ValueError, KeyError, IndexError, TypeError, ZeroDivisionError, struct.error):
        return {}


def hub(path):
    """Ask Hugging Face's public API."""
    try:
        with urllib.request.urlopen(HUB + "api/" + path, timeout=20) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise ValueError("Hugging Face has no public model there. Check the name or link." if e.code in (400, 401, 403, 404)
                         else f"Hugging Face answered with error {e.code}. Try again later.")
    except (OSError, ValueError):
        raise ValueError("Couldn't reach Hugging Face. Check your internet connection.")


class Library:
    """The models on this PC, and getting more from Hugging Face."""

    def __init__(self, engine_folder):
        MODELS.mkdir(exist_ok=True)
        self.folder, self.lock = engine_folder, threading.RLock()
        self.engine, self.tables, self.jobs = None, {}, {}
        self.index_file = MODELS / "index.json"  # where each downloaded model came from
        try:
            self.index = json.loads(self.index_file.read_text())
        except (OSError, ValueError):
            self.index = {}
        self.suggested = {base(c[1]): c for c in CATALOG}
        self.facts = {}
        self.settings_file = MODELS / "settings.json"
        try:
            self.settings = json.loads(self.settings_file.read_text())
        except (OSError, ValueError):
            self.settings = {}

    def save(self):
        for file, data in ((self.index_file, self.index), (self.settings_file, self.settings)):
            tmp = file.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=1))
            os.replace(tmp, file)

    def configure(self, name, wanted):
        """Save a model's settings. An empty one means: whatever the model prefers."""
        model = next((m for m in self.items() if m["file"] == name), None)
        if not model or not isinstance(wanted, dict):
            raise ValueError("Unknown model")
        new = {}
        for k, (kind, low, high) in SETTINGS.items():
            v = wanted.get(k)
            if v is None or v == "":
                continue
            try:
                v = kind(v)
            except (TypeError, ValueError, OverflowError):
                raise ValueError("Settings must be numbers.")
            if k == "context" and model["most"]:
                high = max(low, model["most"])
            if not low <= v <= high:
                raise ValueError(f"{k.replace('_', ' ').capitalize()} must be between {low} and {high}.")
            new[k] = v
        words = str(wanted.get("instructions") or "").strip()
        if len(words) > 8000:
            raise ValueError("The instructions are too long.")
        if words:
            new["instructions"] = words
        with self.lock:
            self.settings[name] = new
            self.save()

    def supports(self, kind):
        """Whether our engine knows this type of model. The names are in the engine file itself."""
        if self.engine is None:
            found = [self.folder / n for n in ("libllama.so", "llama.dll") if (self.folder / n).exists()]
            self.engine = found[0].read_bytes() if found else b""
        return not self.engine or bool(kind) and "embed" not in kind and b"\0" + kind.encode() + b"\0" in self.engine

    # --- what is here
    def items(self):
        out, seen = [], set()
        with self.lock:
            index, jobs = dict(self.index), dict(self.jobs)
        for name, c in self.suggested.items():  # downloaded before there was an index
            if name not in index and any((MODELS / n).exists() for n in (name, name + ".part")):
                index[name] = {"repo": c[0], "files": [{"path": c[1], "size": int(c[2] * GB), "sha": ""}]}
        for name, m in index.items():
            done = ram = total = 0
            ready = True
            for f in m["files"]:
                here, part = MODELS / base(f["path"]), MODELS / (base(f["path"]) + ".part")
                seen.add(here.name)
                size = f["size"]
                if here.exists():
                    size = here.stat().st_size
                    done += size
                else:
                    ready = False
                    done += part.stat().st_size if part.exists() else 0
                total += size
                ram += 0 if f.get("table") else size
            job = jobs.get(name, {})
            out.append({"file": name, "repo": m["repo"], "size": total, "ram": ram, "ready": ready and not job.get("active"),
                        "done": done, "downloading": bool(job.get("active")), "checking": bool(job.get("checking")),
                        "error": job.get("error", "")})
        for f in MODELS.glob("*.gguf"):  # put here by hand
            m = PART.search(f.name)
            if f.name in seen or (m and int(m[1]) > 1):
                continue
            files = [f]
            if m:
                files = [MODELS / f"{f.name[:m.start()]}-{i:05}-of-{m[2]}.gguf" for i in range(1, int(m[2]) + 1)]
            if all(x.exists() for x in files):
                size = sum(x.stat().st_size for x in files)
                out.append({"file": f.name, "repo": "", "size": size, "ram": size, "ready": True, "done": size,
                            "downloading": False, "checking": False, "error": ""})
        for m in out:
            if m["ready"] and m["file"] not in self.facts:
                self.facts[m["file"]] = model_facts(MODELS / m["file"])
            facts, mine = self.facts.get(m["file"], {}), self.settings.get(m["file"], {})
            m.update(settings=mine, most=facts.get("most", 0), each=facts.get("each", 0))
            m["context"] = min(mine.get("context", CONTEXT), m["most"] or 1 << 20)
            # The usual margin covers the standard context. A longer one comes on top.
            m["extra"] = max(0, m["context"] - CONTEXT) * m["each"]
        return sorted(out, key=lambda m: (not m["ready"], m["file"].lower()))

    # --- finding more
    def search(self, text):
        text = str(text).strip()[:300]
        link = re.search(r"(?:huggingface\.co|hf\.co)/([\w.-]+/[\w.-]+)(?:/(?:blob|resolve)/[^/]+/([^?#]+))?", text)
        if link or re.fullmatch(r"[\w.-]+/[\w.-]+", text):
            return self.files(link[1] if link else text, urllib.parse.unquote(link[2] or "") if link else "")
        if not text:
            raise ValueError("Type a model name or paste a link.")
        query = urllib.parse.urlencode([("search", text), ("filter", "gguf"), ("sort", "downloads"), ("direction", "-1"),
                                        ("limit", "30"), *(("expand[]", x) for x in ("gguf", "downloads", "gated"))])
        found = hub("models?" + query)
        good = [{"repo": m["id"], "downloads": m.get("downloads") or 0} for m in found
                if not m.get("gated") and self.supports((m.get("gguf") or {}).get("architecture") or "")]
        return {"repos": good, "hidden": len(found) - len(good)}

    def files(self, repo, only=""):
        """The versions of a model, smallest first."""
        if not re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*", str(repo)):
            raise ValueError("That doesn't look like a Hugging Face model.")
        info = hub(f"models/{repo}?expand[]=gguf&expand[]=gated")
        if info.get("gated"):
            raise ValueError("This model needs a Hugging Face account, so BigAI can't download it. "
                             "You can download it yourself and put the .gguf file in the models folder.")
        kind = (info.get("gguf") or {}).get("architecture") or ""
        if not kind:
            raise ValueError("There are no GGUF files there. Look for a version of the model with GGUF in its name.")
        if not self.supports(kind):
            raise ValueError(f"BigAI's engine can't run this type of model ({kind}).")
        groups = {}
        for f in hub(f"models/{repo}/tree/main?recursive=true"):
            path, name = f["path"], base(f["path"])
            # Skip add-ons that aren't a model by themselves, and names that aren't safe on every system.
            if (not re.fullmatch(r"\w[\w.+ -]*\.gguf", name) or re.match(r"(mmproj|mtp|dflash|dspark)\b", name, re.I)
                    or "imatrix" in name.lower()):
                continue
            m = PART.search(path)
            groups.setdefault(path[:m.start()] if m else path, []).append(
                {"path": path, "size": f["size"], "sha": (f.get("lfs") or {}).get("oid", "")})
        out = []
        for files in groups.values():
            files.sort(key=lambda f: f["path"])
            m = PART.search(files[0]["path"])
            if m and len(files) != int(m[2]):
                continue
            if m and kind == "qwen4exp" and self.is_table(repo, files[-1]):
                files[-1]["table"] = True
            out.append({"path": files[0]["path"], "file": base(files[0]["path"]), "files": files,
                        "size": sum(f["size"] for f in files), "ram": sum(f["size"] for f in files if not f.get("table"))})
        if only:
            out = [v for v in out if only in [f["path"] for f in v["files"]]]
        if not out:
            raise ValueError("BigAI found no model file it can use there.")
        return {"repo": repo, "versions": sorted(out, key=lambda v: v["size"])}

    def is_table(self, repo, f):
        """Qwen4 has a big lookup table in its own file, which the engine reads from disk when needed."""
        if f["size"] < 4 * 2**30:
            return False
        if f["sha"] not in self.tables:
            req = urllib.request.Request(self.url(repo, f["path"]), headers={"Range": "bytes=0-23"})
            try:
                with urllib.request.urlopen(req, timeout=20) as r:
                    self.tables[f["sha"]] = int.from_bytes(r.read(24)[8:16], "little") == 1  # number of tensors
            except OSError:
                return False
        return self.tables[f["sha"]]

    @staticmethod
    def url(repo, path):
        return f"{HUB}{repo}/resolve/main/{urllib.parse.quote(path)}"

    # --- getting and removing
    def download(self, repo, path):
        name = base(str(path))
        if self.jobs.get(name, {}).get("active"):
            return
        found = next((v for v in self.files(repo)["versions"] if v["path"] == path), None)
        if not found:
            raise ValueError("That file is no longer on Hugging Face.")
        with self.lock:
            if self.jobs.get(name, {}).get("active"):
                return
            old = self.index.get(name)
            if (old and old["repo"] != repo) or (not old and name not in self.suggested and (MODELS / name).exists()):
                raise ValueError("You already have a different model with this file name.")
            left = 0
            for i, f in enumerate(found["files"]):
                here, part = MODELS / base(f["path"]), MODELS / (base(f["path"]) + ".part")
                if old and i < len(old["files"]) and old["files"][i]["sha"] != f["sha"]:
                    part.unlink(missing_ok=True)  # the start of an older version
                if not here.exists() and not self.twin(f):
                    left += f["size"] - (part.stat().st_size if part.exists() else 0)
            if shutil.disk_usage(MODELS).free < left + 2 * GB:
                raise ValueError(f"Not enough free disk space. This needs {left / GB + 2:.0f} GB.")
            self.index[name] = {"repo": repo, "files": found["files"]}
            self.save()
            job = self.jobs[name] = {"active": True, "cancel": False}
        threading.Thread(target=self.fetch, args=(repo, found["files"], job), daemon=True).start()

    def twin(self, f):
        """The same file under another name. Versions of Qwen4 share their table, for example."""
        for m in self.index.values():
            for g in m["files"]:
                here = MODELS / base(g["path"])
                if f["sha"] and g["sha"] == f["sha"] and here.name != base(f["path"]) and here.exists():
                    return here
        return None

    def fetch(self, repo, files, job):
        try:
            for f in files:
                here, part = MODELS / base(f["path"]), MODELS / (base(f["path"]) + ".part")
                if here.exists():
                    continue
                with self.lock:
                    twin = self.twin(f)
                    if twin:
                        try:
                            os.link(twin, here)  # takes no extra space
                            continue
                        except OSError:
                            pass  # not every disk can do this
                have = part.stat().st_size if part.exists() else 0
                if have > f["size"]:
                    part.unlink()
                    have = 0
                if have < f["size"]:
                    req = urllib.request.Request(self.url(repo, f["path"]), headers={"Range": f"bytes={have}-"})
                    with urllib.request.urlopen(req, timeout=30) as r, open(part, "ab" if r.status == 206 else "wb") as out:
                        while chunk := r.read(1 << 20):
                            if job["cancel"]:
                                return
                            out.write(chunk)
                if part.stat().st_size != f["size"]:
                    raise OSError("connection dropped")
                if f["sha"]:
                    job["checking"], h = True, hashlib.sha256()
                    with open(part, "rb") as p:
                        while chunk := p.read(1 << 22):
                            if job["cancel"]:
                                return
                            h.update(chunk)
                    job["checking"] = False
                    if h.hexdigest() != f["sha"]:
                        part.unlink()
                        raise OSError("the file was damaged on the way")
                part.rename(here)
        except Exception as e:
            job["error"] = f"Download stopped ({e}). Press Resume to continue."
        finally:
            job["checking"] = job["active"] = False

    def resume(self, name):
        m = next((m for m in self.items() if m["file"] == name and m["repo"]), None)
        if not m:
            raise ValueError("Unknown model")
        self.download(m["repo"], self.index[name]["files"][0]["path"] if name in self.index else self.suggested[name][1])

    def cancel(self, name):
        self.jobs.get(name, {}).update(cancel=True)

    def remove(self, name):
        with self.lock:
            m = self.index.get(name)
            if not m and name not in self.suggested:
                raise ValueError("BigAI didn't download this model. Delete it from the models folder yourself.")
            if self.jobs.get(name, {}).get("active"):
                raise ValueError("Pause the download first.")
            for path in [f["path"] for f in m["files"]] if m else [self.suggested[name][1]]:
                for n in (base(path), base(path) + ".part"):
                    (MODELS / n).unlink(missing_ok=True)
            self.index.pop(name, None)
            self.jobs.pop(name, None)
            self.facts.pop(name, None)
            self.settings.pop(name, None)
            self.save()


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
        self.library = Library(self.folder)
        self.catalog = [{"repo": c[0], "path": c[1], "file": base(c[1]), "ram": c[2] * GB, "size": (c[2] + c[3]) * GB,
                         "note": c[4]} for c in CATALOG]
        self.proc, self.status, self.error, self.model = None, "idle", "", None
        self.started, self.progress, self.direct, self.size = 0, None, False, 1
        self.context = CONTEXT
        self.used, self.alloc = [], {}  # the other PCs in use, and who holds how much
        self.key = secrets.token_hex(16)  # keeps web pages and other programs out of the engine
        self.monitor = Monitor(bool(self.gpu))
        self.net = Network(self.folder, bool(self.gpu), self.monitor, self.run_info)

    def run_info(self):
        return {"status": self.status, "model": self.model, "with": [p["id"] for p in self.used], "alloc": self.alloc,
                "context": self.context, "progress": self.progress, "seconds": int(time.time() - self.started) if self.status == "loading" else 0}

    def remove(self, name):
        with self.lock:
            if self.status in ("loading", "ready") and self.model == name:
                raise ValueError("Stop the model first.")
            self.library.remove(name)

    # --- running
    def start(self, name, peer_ids):
        with self.lock:
            if self.status in ("loading", "ready"):
                raise ValueError("A model is already running.")
            if self.net.in_use:
                raise ValueError("Another PC is running a model with this PC's memory. Use that one, or stop it there.")
            model = next((m for m in self.library.items() if m["file"] == name and m["ready"]), None)
            if not model:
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
            args = ["-m", MODELS / name, "--host", "127.0.0.1", "--port", LLAMA_PORT, "-c", model["context"], "-np", 1,
                    "--fit", "on", "--jinja", "--no-webui", "-lv", 4]
            here = self.monitor.now
            need = model["ram"] * 1.05 + 0.6 * GB + model["extra"]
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
            self.started, self.progress, self.size = time.time(), None, model["ram"]
            self.context = model["context"]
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
        lost, unreachable, size = None, False, self.size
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
                elif re.search(r"unknown model architecture", "\n".join(bad)):
                    self.error = "BigAI's engine can't run this type of model. Pick another one."
                elif re.search(r"model loading error|failed to load model", "\n".join(bad)):
                    self.error = "This model couldn't be loaded. Its file may be damaged. engine.log has the details."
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
                "models": self.library.items(), "catalog": self.catalog, "run": self.run_info(), "error": self.error, "lent_to": lent}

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
                    if self.path == "/api/search":
                        return self.reply(app.library.search(d.get("text", "")))
                    actions = {
                        "/api/add": lambda: app.net.add(d["ip"]),
                        "/api/connect": lambda: app.net.connect(d["id"]),
                        "/api/answer": lambda: app.net.answer(d["id"], d["allow"] is True),
                        "/api/disconnect": lambda: app.net.disconnect(d["id"]),
                        "/api/rename": lambda: app.net.rename(d["name"]),
                        "/api/download": lambda: app.library.download(str(d.get("repo")), str(d.get("path"))),
                        "/api/resume": lambda: app.library.resume(d.get("file")),
                        "/api/cancel": lambda: app.library.cancel(d.get("file")),
                        "/api/settings": lambda: app.library.configure(d.get("file"), d.get("settings")),
                        "/api/remove": lambda: app.remove(d.get("file")),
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
                mine = dict(app.library.settings.get(app.model, {}))
                mine.pop("context", None)  # that one is used when the model starts
                words, messages = mine.pop("instructions", ""), d["messages"]
                if words:
                    messages = [{"role": "system", "content": words}, *messages]
                payload = json.dumps({"messages": messages, "stream": True, **mine,
                                      "chat_template_kwargs": {"enable_thinking": bool(d.get("think"))}})
                c = http.client.HTTPConnection("127.0.0.1", LLAMA_PORT, timeout=900)
                try:
                    c.request("POST", "/v1/chat/completions", payload,
                              {"Content-Type": "application/json", "Authorization": f"Bearer {app.key}"})
                    r = c.getresponse()
                    if r.status != 200:
                        err = json.loads(r.read() or b"{}").get("error", {})
                        if err.get("type") == "exceed_context_size_error":
                            err = {"message": "This chat is longer than the model can remember. Start a new chat, or "
                                              "stop the model and raise Context in its settings."}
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
