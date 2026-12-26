"""Local web app for the helmet electrode pusher.

    python -m pusher.server [--port 8765] [--no-browser]

A threaded standard-library HTTP server bound to 127.0.0.1 that serves the page in pusher/web/ and a small
JSON API.  Design evaluation (fast) runs in the request thread; auto-sizing runs in a job thread; anything
that touches the CAD kernel (slow, and able to crash) runs in a separate worker process
(`python -m pusher.server --cad-worker`, started on first use), so
the design endpoint stays responsive while slider drags are being served.

Endpoints
    GET  /api/bootstrap          config, defaults, filaments, site order, context manifest, first design
    GET  /api/context.bin        helmet context meshes (float32 xyz + uint32 triangles; offsets in the manifest)
    GET  /api/config             saved config
    GET  /api/job/<id>           job status (+ result when done)
    GET  /download/<path>        a file from the exports folder
    POST /api/design             {config, with_parts?, client?, seq?} -> sites, view, warnings, hub, head, filaments[, parts]
    POST /api/autosize           {config, sites?: [names]} -> {job}; result {config, notes, changed}
    POST /api/meshes             {config} -> {job}; result {meshes: [...], errors: [...]}
    POST /api/calibrate          {filament, mass_g, deflection_mm, free_length_mm, t, b, config?} -> E, factor, ...
    POST /api/config             {config} saves user_config.json; {reset: true} deletes it
    POST /api/export             {config, also_stl} -> {job}; writes exports/<timestamp>/ (assembly STEP, parts/*.step,
                                 stl/*.stl when asked, config.json, summary.txt) and a zip; result has the download link
    POST /api/job/<id>/cancel
Errors are always JSON: {"error": "..."} with a 4xx/5xx status.
"""
from __future__ import annotations

import argparse
import copy
import importlib
import importlib.util
import json
import math
import mimetypes
import os
import platform
import sys
import threading
import time
import traceback
import uuid
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(PKG_DIR)
WEB_DIR = os.path.join(PKG_DIR, "web")
DATA_DIR = os.path.join(PROJECT_ROOT, "helmet_data")
MAX_BODY = 8 * 1024 * 1024
APP_VERSION = "1.0"

_MIME = {
    ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8", ".json": "application/json; charset=utf-8", ".svg": "image/svg+xml",
    ".png": "image/png", ".ico": "image/x-icon", ".txt": "text/plain; charset=utf-8", ".bin": "application/octet-stream",
    ".step": "application/step", ".stl": "model/stl", ".zip": "application/zip",
}


class ApiError(Exception):
    """An error the client caused (or should be told about plainly)."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


class JobCancelled(Exception):
    pass


# ----------------------------------------------------------------------------------------------------------
# JSON helpers
# ----------------------------------------------------------------------------------------------------------
def _json_default(o):
    try:
        import numpy as np
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
    except Exception:
        pass
    if isinstance(o, (set, tuple)):
        return list(o)
    if hasattr(o, "__dataclass_fields__"):
        from dataclasses import asdict
        return asdict(o)
    return str(o)


def _finite(o):
    """Copy of a JSON-able structure with NaN / inf replaced by None (browsers reject them)."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {str(k): _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_finite(v) for v in o]
    if isinstance(o, (str, int, bool)) or o is None:
        return o
    return _finite(_json_default(o))


def dumps(obj) -> bytes:
    try:
        return json.dumps(obj, allow_nan=False, default=_json_default, separators=(",", ":")).encode("utf-8")
    except ValueError:
        return json.dumps(_finite(obj), allow_nan=False, separators=(",", ":")).encode("utf-8")


def _num(body: dict, key: str, lo: float | None = None, hi: float | None = None) -> float:
    v = body.get(key)
    if isinstance(v, bool) or v is None:
        raise ApiError(f"'{key}' must be a number")
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise ApiError(f"'{key}' must be a number")
    if not math.isfinite(v):
        raise ApiError(f"'{key}' must be a finite number")
    if lo is not None and v < lo:
        raise ApiError(f"'{key}' must be at least {lo:g}")
    if hi is not None and v > hi:
        raise ApiError(f"'{key}' must be at most {hi:g}")
    return v


def _os_name() -> str:
    return {"darwin": "macOS", "win32": "Windows", "linux": "Linux"}.get(sys.platform, platform.system() or sys.platform)


# ----------------------------------------------------------------------------------------------------------
# CAD tasks -- run inside the worker process (or inline as a fallback)
# ----------------------------------------------------------------------------------------------------------
def _cad_module():
    try:
        return importlib.import_module("pusher.cad.build")
    except Exception as e:
        raise RuntimeError(f"The CAD module could not be loaded ({type(e).__name__}: {e}). "
                           "Check that cadquery is installed: pip install cadquery") from e


def _task_meshes(payload: dict, progress) -> dict:
    cad = _cad_module()
    parts = payload["parts"]
    meshes, errors = [], []
    for i, spec in enumerate(parts):
        progress(i / max(1, len(parts)), f"Meshing {spec.get('name')} ({i + 1}/{len(parts)})")
        try:
            meshes.extend(cad.mesh_payload([spec]))
        except Exception as e:
            errors.append({"name": spec.get("name"), "error": f"{type(e).__name__}: {e}"})
    progress(1.0, "Meshes ready")
    return {"meshes": meshes, "errors": errors}


def _walk_files(root: str, skip=()) -> list:
    out = []
    for base, _dirs, files in os.walk(root):
        for f in sorted(files):
            full = os.path.join(base, f)
            if full in skip:
                continue
            out.append(os.path.relpath(full, root).replace(os.sep, "/"))
    return sorted(out)


def _f(v, fmt: str) -> str:
    try:
        return format(float(v), fmt)
    except (TypeError, ValueError):
        return format(str(v), ">" + fmt.split(".")[0])


def _summary_text(payload: dict, result: dict) -> str:
    d = payload.get("summary") or {}
    lines = ["Helmet electrode pusher - export " + str(payload.get("stamp", "")), "",
             "Lengths in mm, forces in N. World frame: X = wearer's right, Y = front, Z = up.", ""]
    sites = d.get("sites") or {}
    if sites:
        lines.append(f"{'Electrode':10s}{'Cyton':9s}{'Arm':12s}{'Filament':16s}{'t':>6s}{'depth':>7s}{'click':>6s}{'gap':>6s}{'force':>8s}{'stop':>6s}")
        for n, s in sites.items():
            lines.append(f"{n:10s}{str(s.get('cyton', '')):9s}{str(s.get('arm', '')):12s}{str(s.get('filament_name', s.get('filament', ''))):16s}"
                         f"{_f(s.get('t'), '6.1f')}{_f(s.get('depth_base'), '7.1f')}{_f(s.get('click'), '6.0f')}{_f(s.get('gap'), '6.1f')}"
                         f"{_f(s.get('force'), '8.2f')}{_f(s.get('hard_stop_click'), '6.0f')}")
        lines.append("")
    g = (payload.get("config") or {}).get("global") or {}
    if g:
        lines.append(f"Target force {g.get('f_target')} N, limit {g.get('f_max')} N, click range {g.get('click_range')} mm, "
                     f"arm width {g.get('arm_w')} mm, print lines {g.get('lines')}, rigid parts in {g.get('rigid_filament')}.")
        lines.append("")
    if d.get("warnings"):
        lines.append("Warnings at export time:")
        lines += [f"  [{w.get('site')}] {w.get('msg')}" for w in d["warnings"]]
        lines.append("")
    lines.append("Print notes:")
    for p in payload.get("parts_summary") or []:
        lines.append(f"  {str(p.get('name')):12s} {str(p.get('filament_name') or p.get('role') or ''):14s} {p.get('notes', '')}")
    lines.append("")
    if result.get("failed_parts"):
        lines.append("Parts that could NOT be built and are missing from this export:")
        lines += [f"  {f['name']}: {f['error']}" for f in result["failed_parts"]]
        lines.append("")
    lines.append("config.json in this folder is the exact design; to load it, copy it over user_config.json in the project root.")
    return "\n".join(lines) + "\n"


def _task_export(payload: dict, progress) -> dict:
    """Write the STEP assembly, one STEP per part and (optionally) STL files into payload['out_dir'], then zip the folder."""
    out_dir = payload["out_dir"]
    parts = list(payload["parts"])
    os.makedirs(out_dir, exist_ok=True)
    result = {"format": "step", "out_dir": out_dir, "failed_parts": [], "notes": [], "also_stl": bool(payload.get("also_stl"))}
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf8") as f:
        json.dump(payload.get("config") or {}, f, indent=1)

    cad = _cad_module()
    good = []
    n = max(1, len(parts))
    for i, spec in enumerate(parts):
        progress(0.02 + 0.60 * i / n, f"Building {spec.get('name')} ({i + 1}/{len(parts)})")
        try:
            cad.get_shape(spec)
            good.append(spec)
        except Exception as e:
            result["failed_parts"].append({"name": spec.get("name"), "error": f"{type(e).__name__}: {e}"})
    if not good:
        raise RuntimeError("No part could be built: " + "; ".join(f"{f['name']}: {f['error']}" for f in result["failed_parts"][:3]))
    if result["failed_parts"]:
        result["notes"].append(f"{len(result['failed_parts'])} part(s) could not be built and were left out: "
                               + ", ".join(str(f["name"]) for f in result["failed_parts"]))

    progress(0.64, "Writing the STEP assembly")
    cad.export_step_assembly(good, os.path.join(out_dir, "HelmetPusher.step"))
    progress(0.74, "Writing one STEP file per part")
    cad.export_step_parts(good, os.path.join(out_dir, "parts"))
    if payload.get("also_stl"):
        progress(0.82, "Writing STL files for printing")
        try:
            cad.export_stl_parts(good, os.path.join(out_dir, "stl"))
        except Exception as e:
            result["notes"].append(f"STL export failed: {type(e).__name__}: {e}")

    progress(0.94, "Zipping")
    with open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf8") as f:
        f.write(_summary_text(payload, result))
    zip_name = f"helmet_pusher_{payload.get('stamp', 'export')}.zip"
    zip_path = os.path.join(out_dir, zip_name)
    files = _walk_files(out_dir, skip=(zip_path,))
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for rel in files:
            z.write(os.path.join(out_dir, rel), rel)
    result["files"] = [{"path": rel, "size": os.path.getsize(os.path.join(out_dir, rel))} for rel in files]
    result["zip"] = zip_name
    result["zip_size"] = os.path.getsize(zip_path)
    progress(1.0, "Export finished")
    return result


_CAD_TASKS = {"meshes": _task_meshes, "export": _task_export}


def _cad_worker_stdio() -> int:
    """Worker process (`python -m pusher.server --cad-worker`): one JSON message per line on stdin
    ({"kind", "payload"}), JSON lines back on stdout ({"tag": "progress"|"done"|"error", "data"})."""
    try:
        import signal
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except Exception:
        pass
    out = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    try:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())      # stray prints from libraries must not corrupt the channel
    except Exception:
        pass
    sys.stdout = sys.stderr
    # Windows: loading numpy / the CAD kernel can hang while another thread is blocked reading the stdin pipe.
    # So read the requests through a private copy of the pipe and point the standard input at the null device.
    pipe = os.fdopen(os.dup(0), "rb")
    nul = os.open(os.devnull, os.O_RDONLY)
    os.dup2(nul, 0)
    os.close(nul)
    lock = threading.Lock()

    def send(tag, data):
        with lock:
            out.write(dumps({"tag": tag, "data": data}) + b"\n")
            out.flush()
    import queue
    inbox = queue.Queue()
    busy = threading.Event()

    def read_stdin():                       # end of input = the server is gone: stop even in the middle of a task
        try:
            for raw in pipe:
                inbox.put(raw)
        except Exception:
            pass
        if busy.is_set():
            os._exit(0)
        inbox.put(None)
    threading.Thread(target=read_stdin, name="stdin", daemon=True).start()
    while True:
        line = inbox.get()
        if line is None:
            break
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if msg is None:
            break
        busy.set()

        def progress(frac, text=""):
            try:
                send("progress", {"progress": frac, "message": text})
            except Exception:
                pass
        try:
            send("done", _CAD_TASKS[msg["kind"]](msg["payload"], progress))
        except Exception as e:
            send("error", {"error": f"{e}" if isinstance(e, RuntimeError) else f"{type(e).__name__}: {e}",
                           "trace": traceback.format_exc(limit=6)})
        busy.clear()
    return 0


class CadWorker:
    """Runs CAD tasks one at a time in a separate Python process (restarted if it dies), so the CAD kernel can
    neither block nor crash the server.  Falls back to running in the calling thread if no process can start."""

    def __init__(self, inline: bool = False):
        self.inline = inline or os.environ.get("PUSHER_CAD_INLINE") == "1"
        self._run_lock = threading.Lock()
        self._proc = None
        self._queue = None

    def _ensure(self):
        if self._proc is not None and self._proc.poll() is None:
            return
        self._close_proc()
        import queue
        import subprocess
        env = dict(os.environ)
        env["PYTHONPATH"] = PROJECT_ROOT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["PYTHONUNBUFFERED"] = "1"
        kw = {}
        if sys.platform == "win32":
            kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen([sys.executable, "-m", "pusher.server", "--cad-worker"], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, cwd=PROJECT_ROOT, env=env, **kw)
        q = queue.Queue()

        def reader():
            try:
                for line in proc.stdout:
                    try:
                        q.put(json.loads(line))
                    except ValueError:
                        pass
            except Exception:
                pass
            q.put(None)                                        # end of stream: the process is gone
        threading.Thread(target=reader, name="cad-reader", daemon=True).start()
        self._proc, self._queue = proc, q

    def _close_proc(self):
        proc = self._proc
        self._proc = self._queue = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                try:
                    proc.stdin.close()                         # the worker exits at end of input
                    proc.wait(timeout=0.5)
                except Exception:
                    proc.kill()
            proc.wait(timeout=3)
        except Exception:
            pass
        for f in (proc.stdin, proc.stdout):
            try:
                f.close()
            except Exception:
                pass

    def close(self):
        self._close_proc()

    def _died(self, proc):
        code = proc.poll()
        self._close_proc()
        return RuntimeError(f"The CAD worker stopped unexpectedly (exit code {code}). Try again; it restarts automatically.")

    def run(self, job: "Job", kind: str, payload: dict):
        import queue
        with self._run_lock:
            if job.cancel:
                raise JobCancelled()

            def progress(frac, text=""):
                job.update(progress=frac, message=text)
            if not self.inline:
                try:
                    self._ensure()
                except Exception as e:                     # cannot start processes here: do the work in this thread
                    self.inline = True
                    job.update(message=f"CAD worker process unavailable ({e}); running in the server process")
            if self.inline:
                return _CAD_TASKS[kind](payload, progress)
            proc, q = self._proc, self._queue
            try:
                proc.stdin.write(dumps({"kind": kind, "payload": payload}) + b"\n")
                proc.stdin.flush()
            except Exception as e:
                self._close_proc()
                raise RuntimeError(f"Could not reach the CAD worker: {e}")
            while True:
                try:
                    msg = q.get(timeout=0.2)
                except queue.Empty:
                    if job.cancel:
                        try:
                            proc.kill()
                        except Exception:
                            pass
                        self._close_proc()
                        raise JobCancelled()
                    continue
                if msg is None:
                    raise self._died(proc)
                tag, data = msg.get("tag"), msg.get("data") or {}
                if tag == "progress":
                    job.update(progress=data.get("progress"), message=data.get("message"))
                elif tag == "done":
                    return data
                else:
                    raise RuntimeError(data.get("error") or "CAD task failed")


# ----------------------------------------------------------------------------------------------------------
# jobs
# ----------------------------------------------------------------------------------------------------------
class Job:
    def __init__(self, kind: str):
        self.id = uuid.uuid4().hex[:12]
        self.kind = kind
        self.status = "running"
        self.progress = 0.0
        self.message = ""
        self.result = None
        self.error = None
        self.cancel = False
        self.created = time.time()
        self.finished = None
        self._lock = threading.Lock()

    def update(self, progress=None, message=None):
        with self._lock:
            if progress is not None:
                try:
                    self.progress = max(0.0, min(1.0, float(progress)))
                except (TypeError, ValueError):
                    pass
            if message is not None:
                self.message = str(message)

    def finish(self, status: str, result=None, error=None):
        with self._lock:
            self.status, self.result, self.error = status, result, error
            self.finished = time.time()
            if status == "done":
                self.progress = 1.0

    def to_dict(self, with_result: bool = True) -> dict:
        with self._lock:
            d = {"id": self.id, "kind": self.kind, "status": self.status, "progress": round(self.progress, 3),
                 "message": self.message, "error": self.error,
                 "elapsed": round((self.finished or time.time()) - self.created, 2)}
            if with_result and self.status == "done":
                d["result"] = self.result
            return d


class _LockedDesigner:
    """Stand-in for `self` inside Designer.autosize: every designer call takes the design lock for that one call,
    so slider requests interleave with a running auto-size instead of waiting for all of it."""

    def __init__(self, designer, lock, job: Job, expected_calls: int):
        object.__setattr__(self, "_d", designer)
        object.__setattr__(self, "_lock", lock)
        object.__setattr__(self, "_job", job)
        object.__setattr__(self, "_n", [0, max(1, expected_calls)])

    def __getattr__(self, name):
        attr = getattr(self._d, name)
        if not callable(attr):
            return attr
        lock, job, n = self._lock, self._job, self._n

        def call(*a, **k):
            if job.cancel:
                raise JobCancelled()
            with lock:
                out = attr(*a, **k)
            n[0] += 1
            job.update(progress=min(0.95, n[0] / n[1]))
            return out
        return call

    def __setattr__(self, name, value):
        setattr(self._d, name, value)


# ----------------------------------------------------------------------------------------------------------
# application state
# ----------------------------------------------------------------------------------------------------------
class App:
    def __init__(self, root: str | None = None, config_path: str | None = None, exports_dir: str | None = None,
                 web_dir: str | None = None, data_dir: str | None = None, cad_inline: bool = False):
        self.root = os.path.abspath(root or PROJECT_ROOT)
        self.config_path = os.path.abspath(config_path or os.path.join(self.root, "user_config.json"))
        self.exports_dir = os.path.abspath(exports_dir or os.path.join(self.root, "exports"))
        self.web_dir = os.path.abspath(web_dir or WEB_DIR)
        self.data_dir = os.path.abspath(data_dir or DATA_DIR)
        self.design_lock = threading.RLock()
        self._designer = None
        self._designer_lock = threading.Lock()
        self._latest_seq = {}
        self._seq_lock = threading.Lock()
        self.jobs = {}
        self._jobs_lock = threading.Lock()
        self.cad = CadWorker(inline=cad_inline)
        self._context = None

    # ---- lazies -------------------------------------------------------------------------------------
    @property
    def C(self):
        from . import config as C
        return C

    @property
    def M(self):
        from .mech import materials as M
        return M

    def designer(self):
        with self._designer_lock:
            if self._designer is None:
                from .design import get_designer
                self._designer = get_designer()
            return self._designer

    def cad_status(self) -> dict:
        try:
            ok = importlib.util.find_spec("cadquery") is not None and os.path.exists(os.path.join(PKG_DIR, "cad", "build.py"))
        except Exception:
            ok = False
        return {"available": bool(ok), "reason": "" if ok else "cadquery (the CAD kernel) is not installed: pip install cadquery"}

    def context_manifest(self) -> list:
        if self._context is None:
            try:
                with open(os.path.join(self.data_dir, "context_meshes.json"), encoding="utf8") as f:
                    self._context = json.load(f)
            except Exception:
                self._context = []
        return self._context

    # ---- config ---------------------------------------------------------------------------------------
    def normalize(self, cfg) -> dict:
        if cfg is not None and not isinstance(cfg, dict):
            raise ApiError("'config' must be an object")
        try:
            return self.C.normalize(cfg)
        except Exception as e:
            raise ApiError(f"invalid config: {type(e).__name__}: {e}")

    def saved_config(self) -> dict:
        return self.C.load(self.config_path)

    def filament_table(self, cfg: dict) -> list:
        M = self.M
        lines = cfg["global"].get("lines", "along")
        cal = cfg.get("calibration") or {}
        out = []

        def row(f, custom):
            try:
                c = float(cal.get(f.key, 1.0))
            except (TypeError, ValueError):
                c = 1.0
            d = f.to_dict() if hasattr(f, "to_dict") else dict(f.__dict__)
            d.update(custom=custom, calibration=c, calibrated=f.key in cal,
                     E_nominal=round(M.effective_modulus(f, lines=lines, calibration=1.0), 2),
                     E_eff=round(M.effective_modulus(f, lines=lines, calibration=c), 2))
            return d
        for f in M.all_filaments():
            out.append(row(f, False))
        seen = {r["key"] for r in out}
        for cf in cfg.get("custom_filaments") or []:
            try:
                f = M.filament_from_dict(cf)
            except Exception:
                continue
            if f.key in seen:
                continue
            seen.add(f.key)
            out.append(row(f, True))
        return out

    def parts_summary(self, d: dict) -> list:
        cfg, out = d["config"], []
        names = {r["key"]: r["name"] for r in self.filament_table(cfg)}
        rigid = cfg["global"].get("rigid_filament", "petg")
        fl = [s.get("filament") for s in d["sites"].values()]
        common = max(set(fl), key=fl.count) if fl else rigid
        for p in d.get("parts") or []:
            meta = p.get("meta") or {}
            site = meta.get("site")
            if site is None and p.get("kind") in ("cup", "puck"):
                site = str(p.get("name", "")).split("_", 1)[-1]
            if p.get("kind") == "arm":
                fk = meta.get("filament") or (d["sites"].get(site) or {}).get("filament")
            elif p.get("kind") == "coupon":
                fk = None                                  # print one per arm filament
            else:
                fk = rigid
            out.append({"name": p.get("name"), "kind": p.get("kind"), "role": p.get("role"), "site": site,
                        "filament": fk, "filament_name": names.get(fk, fk) if fk else "each arm filament",
                        "notes": (p.get("print") or {}).get("notes", ""), "up": (p.get("print") or {}).get("up"),
                        "meta": {k: v for k, v in meta.items() if isinstance(v, (int, float, str, bool))}})
        return out

    # ---- design ---------------------------------------------------------------------------------------
    def design(self, cfg, with_parts: bool = False, client=None, seq=None) -> dict:
        cfg = self.normalize(cfg)
        key = str(client) if client is not None else None
        track = key is not None and isinstance(seq, (int, float)) and not isinstance(seq, bool)
        if track:
            with self._seq_lock:
                if len(self._latest_seq) > 64:
                    self._latest_seq.clear()
                self._latest_seq[key] = max(seq, self._latest_seq.get(key, seq))
        D = self.designer()
        t0 = time.perf_counter()
        with self.design_lock:
            if track:
                with self._seq_lock:
                    if self._latest_seq.get(key, seq) > seq:           # a newer request from this page is already waiting
                        return {"stale": True, "seq": seq}
            d = D.build(cfg, with_parts=with_parts)
        out = {k: v for k, v in d.items() if k != "parts"}
        out.update(seq=seq, ms=round((time.perf_counter() - t0) * 1000.0, 1),
                   filaments=self.filament_table(d.get("config", cfg)))
        if with_parts:
            out["parts"] = self.parts_summary(d)
        return out

    def build_parts(self, cfg) -> dict:
        D = self.designer()
        with self.design_lock:
            return D.build(cfg, with_parts=True)

    # ---- jobs -----------------------------------------------------------------------------------------
    def start_job(self, kind: str, fn) -> Job:
        job = Job(kind)
        with self._jobs_lock:
            if len(self.jobs) > 40:
                done = sorted((j for j in self.jobs.values() if j.status != "running"), key=lambda j: j.created)
                for j in done[: len(self.jobs) - 30]:
                    self.jobs.pop(j.id, None)
            self.jobs[job.id] = job

        def run():
            try:
                job.finish("done", result=fn(job))
            except JobCancelled:
                job.finish("cancelled", error="Cancelled")
            except ApiError as e:
                job.finish("error", error=str(e))
            except Exception as e:
                job.finish("error", error=str(e) if isinstance(e, RuntimeError) else f"{type(e).__name__}: {e}")
        threading.Thread(target=run, name=f"job-{kind}", daemon=True).start()
        return job

    def get_job(self, job_id: str) -> Job:
        with self._jobs_lock:
            job = self.jobs.get(job_id)
        if job is None:
            raise ApiError("no such job", 404)
        return job

    # ---- autosize -------------------------------------------------------------------------------------
    def autosize(self, job: Job, cfg: dict, only) -> dict:
        C = self.C
        D = self.designer()
        before = copy.deepcopy(cfg)
        work = copy.deepcopy(cfg)
        if only:
            for n in C.SITE_ORDER:
                if n not in only:
                    work["sites"][n]["enabled"] = False
        n_sites = sum(1 for n in C.SITE_ORDER if work["sites"][n].get("enabled"))
        job.update(progress=0.02, message="Sizing arm thickness")
        proxy = _LockedDesigner(D, self.design_lock, job, expected_calls=n_sites * 13 + 1)
        try:
            out = type(D).autosize(proxy, work)
        except JobCancelled:
            raise
        except Exception:
            with self.design_lock:                      # the stand-in did not suit this designer: plain call
                out = D.autosize(work)
        notes = [dict(site=str(x.get("site", "")), msg=str(x.get("msg", "")))
                 for x in (out.get("autosize_notes") or []) if isinstance(x, dict)]
        new = C.normalize(out)
        result_cfg = copy.deepcopy(before)
        result_cfg.pop("autosize_notes", None)
        changed = {}
        for n in C.SITE_ORDER:
            if (only and n not in only) or not before["sites"][n].get("enabled"):
                continue
            ch = {}
            for k in ("t", "filament"):
                a, b = before["sites"][n].get(k), new["sites"][n].get(k)
                if a != b:
                    ch[k] = [a, b]
                    result_cfg["sites"][n][k] = b
            if ch:
                changed[n] = ch
        job.update(progress=1.0, message="Auto-size finished")
        return {"config": result_cfg, "notes": notes, "changed": changed}

    # ---- export ---------------------------------------------------------------------------------------
    def new_export_dir(self):
        os.makedirs(self.exports_dir, exist_ok=True)
        base = time.strftime("%Y%m%d_%H%M%S")
        stamp, k = base, 1
        while True:
            path = os.path.join(self.exports_dir, stamp)
            try:
                os.makedirs(path)
                return stamp, path
            except FileExistsError:
                k += 1
                stamp = f"{base}_{k}"

    def export(self, job: Job, cfg: dict, also_stl: bool) -> dict:
        job.update(progress=0.01, message="Building the design")
        d = self.build_parts(cfg)
        if not d.get("parts"):
            raise RuntimeError("The design has no parts to export.")
        stamp, out_dir = self.new_export_dir()
        save_cfg = {k: v for k, v in d["config"].items() if k != "autosize_notes"}
        payload = {"parts": d["parts"], "out_dir": out_dir, "also_stl": bool(also_stl), "stamp": stamp,
                   "config": save_cfg, "parts_summary": self.parts_summary(d),
                   "summary": {"sites": {n: {k: v for k, v in s.items() if k != "curve"} for n, s in d["sites"].items()},
                               "warnings": d.get("warnings", [])}}
        payload = json.loads(dumps(payload).decode("utf-8"))            # plain JSON types only across the process boundary
        res = self.cad.run(job, "export", payload)
        base = "/download/" + stamp + "/"
        res["stamp"] = stamp
        res["download"] = base + res["zip"]
        for f in res.get("files", []):
            f["url"] = base + f["path"]
        res["warnings"] = d.get("warnings", [])
        return res

    def meshes(self, job: Job, cfg: dict) -> dict:
        job.update(progress=0.01, message="Building the design")
        d = self.build_parts(cfg)
        payload = json.loads(dumps({"parts": d.get("parts") or []}).decode("utf-8"))
        res = self.cad.run(job, "meshes", payload)
        res["parts"] = self.parts_summary(d)
        return res

    # ---- calibrate ------------------------------------------------------------------------------------
    def calibrate(self, body: dict) -> dict:
        mass = _num(body, "mass_g", 0.01, 100000)
        defl = _num(body, "deflection_mm", 0.01, 1000)
        L = _num(body, "free_length_mm", 5, 1000)
        t = _num(body, "t", 0.2, 30)
        b = _num(body, "b", 1, 100)
        if defl >= L:
            raise ApiError("the measured drop must be smaller than the free length")
        cfg = self.normalize(body.get("config"))
        key = body.get("filament") or "petg"
        if not isinstance(key, str):
            raise ApiError("'filament' must be a filament key")
        lines = body.get("lines") or cfg["global"]["lines"]
        if lines not in ("along", "across", "stacked"):
            raise ApiError("'lines' must be along, across or stacked")
        table = {r["key"]: r for r in self.filament_table(cfg)}
        if key not in table:
            raise ApiError(f"unknown filament '{key}'")
        M = self.M
        try:
            r = M.calibrate_from_coupon(mass, defl, L, t, b)
        except Exception as e:
            raise ApiError(f"could not solve the coupon: {type(e).__name__}: {e}")
        E = float(r["E"])
        if not math.isfinite(E) or E <= 0:
            raise ApiError("the coupon numbers do not give a usable modulus; check the units (g, mm)")
        nominal = float(table[key]["E_nominal"])
        factor = E / nominal if nominal > 0 else 1.0
        note = ""
        if defl > 0.3 * L:
            note = "The drop is more than 30% of the free length; a lighter weight gives a more reliable number."
        elif defl < 0.02 * L:
            note = "The drop is very small compared with the free length; a heavier weight gives a more reliable number."
        if factor > 4 or factor < 0.25:
            note = (note + " " if note else "") + "The result is far from the datasheet value; double-check the coupon thickness and the units."
        return {"filament": key, "filament_name": table[key]["name"], "lines": lines, "E": round(E, 2),
                "E_small_deflection": round(float(r.get("E_small_deflection", E)), 2), "force_N": round(float(r.get("force_N", 0.0)), 4),
                "E_nominal": round(nominal, 2), "factor": round(factor, 4), "E_corrected": round(nominal * factor, 2), "note": note}


# ----------------------------------------------------------------------------------------------------------
# HTTP
# ----------------------------------------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "HelmetPusher/" + APP_VERSION
    app: App = None                      # set by create_server
    verbose = False

    # ---- plumbing -------------------------------------------------------------------------------------
    def log_message(self, fmt, *args):
        if self.verbose:
            sys.stderr.write("%s %s\n" % (self.log_date_time_string(), fmt % args))

    def _send(self, status: int, body: bytes, ctype: str, extra: dict | None = None):
        try:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True

    def _json(self, obj, status: int = 200):
        self._send(status, dumps(obj), "application/json; charset=utf-8", {"Cache-Control": "no-store"})

    def _error(self, status: int, message: str):
        self._json({"error": message, "status": status}, status)

    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").strip().lower()
        name = host.split("]")[0] + "]" if host.startswith("[") else host.rsplit(":", 1)[0]
        return name in ("127.0.0.1", "localhost", "[::1]", "")

    def _body(self) -> dict:
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self.close_connection = True
            raise ApiError("bad Content-Length")
        if n > MAX_BODY or n < 0:
            self.close_connection = True
            raise ApiError("request body too large", 413)
        raw = self.rfile.read(n) if n > 0 else b""
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype not in ("application/json", "text/json"):
            raise ApiError("send JSON with Content-Type: application/json", 415)
        if not raw.strip():
            return {}
        try:
            body = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as e:
            raise ApiError(f"request body is not valid JSON: {e}")
        if not isinstance(body, dict):
            raise ApiError("request body must be a JSON object")
        return body

    def _file(self, path: str, download: bool = False, cache: str = "no-cache"):
        try:
            with open(path, "rb") as f:
                data = f.read()
        except OSError:
            return self._error(404, "file not found")
        ext = os.path.splitext(path)[1].lower()
        ctype = _MIME.get(ext) or mimetypes.guess_type(path)[0] or "application/octet-stream"
        extra = {"Cache-Control": cache}
        if download:
            extra["Content-Disposition"] = 'attachment; filename="%s"' % os.path.basename(path).replace('"', "")
        self._send(200, data, ctype, extra)

    @staticmethod
    def _inside(base: str, rel: str):
        rel = rel.replace("\\", "/")
        if "\x00" in rel:
            return None
        full = os.path.realpath(os.path.join(base, *[p for p in rel.split("/") if p not in ("", ".")]))
        base_r = os.path.realpath(base)
        try:
            if os.path.commonpath([full, base_r]) != base_r:
                return None
        except ValueError:
            return None
        return full

    def _dispatch(self, method: str):
        try:
            if not self._host_ok():
                self.close_connection = True
                return self._error(403, "this server only answers on 127.0.0.1 / localhost")
            path = unquote(urlsplit(self.path).path)
            if method in ("GET", "HEAD"):
                return self._get(path)
            return self._post(path)
        except ApiError as e:
            self._error(e.status, str(e))
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True
        except Exception as e:                                         # never let a request take the server down
            if self.verbose:
                traceback.print_exc()
            self._error(500, f"{type(e).__name__}: {e}")

    def do_GET(self):
        self._dispatch("GET")

    def do_HEAD(self):
        self._dispatch("HEAD")

    def do_POST(self):
        self._dispatch("POST")

    def _not_allowed(self):
        self.close_connection = True                      # the body (if any) is not read
        self._error(405, "method not allowed")

    do_PUT = do_DELETE = do_PATCH = do_OPTIONS = _not_allowed

    # ---- GET ------------------------------------------------------------------------------------------
    def _get(self, path: str):
        app = self.app
        if path == "/api/bootstrap":
            return self._json(self._bootstrap())
        if path == "/api/context.bin":
            return self._file(os.path.join(app.data_dir, "context_meshes.bin"), cache="max-age=3600")
        if path == "/api/context.json":
            return self._json(app.context_manifest())
        if path == "/api/config":
            return self._json({"config": app.saved_config(), "saved": os.path.exists(app.config_path), "path": app.config_path})
        if path == "/api/health":
            return self._json({"ok": True, "version": APP_VERSION})
        if path.startswith("/api/job/"):
            return self._json(app.get_job(path[len("/api/job/"):].strip("/")).to_dict())
        if path.startswith("/api/"):
            return self._error(404, f"no such endpoint: GET {path}")
        if path.startswith("/download/"):
            full = self._inside(app.exports_dir, path[len("/download/"):])
            if full is None or not os.path.isfile(full):
                return self._error(404, "no such export file")
            return self._file(full, download=True, cache="no-store")
        rel = "index.html" if path in ("/", "") else path.lstrip("/")
        full = self._inside(app.web_dir, rel)
        if full is None or not os.path.isfile(full):
            return self._error(404, f"not found: {path}")
        self._file(full, cache="max-age=86400" if "/vendor/" in path else "no-cache")

    def _bootstrap(self) -> dict:
        app = self.app
        C = app.C
        cfg = app.saved_config()
        try:
            design = app.design(cfg)
        except Exception as e:
            design = {"error": f"{type(e).__name__}: {e}"}
        return {
            "version": APP_VERSION, "project_root": app.root, "config_path": app.config_path, "exports_dir": app.exports_dir,
            "saved": os.path.exists(app.config_path), "config": cfg, "defaults": C.default_config(),
            "site_order": list(C.SITE_ORDER), "bow_sites": list(getattr(C, "BOW_SITES", ())),
            "filaments": app.filament_table(cfg), "context": app.context_manifest(),
            "cad": app.cad_status(), "platform": _os_name(), "design": design,
        }

    # ---- POST -----------------------------------------------------------------------------------------
    def _post(self, path: str):
        app = self.app
        body = self._body()
        if path == "/api/design":
            return self._json(app.design(body.get("config"), with_parts=bool(body.get("with_parts")),
                                         client=body.get("client"), seq=body.get("seq")))
        if path == "/api/autosize":
            cfg = app.normalize(body.get("config"))
            only = body.get("sites")
            if only is not None:
                if not isinstance(only, list) or not all(isinstance(s, str) for s in only):
                    raise ApiError("'sites' must be a list of electrode names")
                bad = [s for s in only if s not in app.C.SITE_ORDER]
                if bad:
                    raise ApiError(f"unknown electrode(s): {', '.join(bad)}")
            job = app.start_job("autosize", lambda j: app.autosize(j, cfg, only or None))
            return self._json({"job": job.id})
        if path == "/api/meshes":
            cfg = app.normalize(body.get("config"))
            job = app.start_job("meshes", lambda j: app.meshes(j, cfg))
            return self._json({"job": job.id})
        if path == "/api/export":
            if body.get("format", "step") != "step":
                raise ApiError("this app exports STEP only ('format' may be omitted or \"step\")")
            if "also_stl" in body and not isinstance(body["also_stl"], bool):
                raise ApiError("'also_stl' must be true or false")
            cfg = app.normalize(body.get("config"))
            also_stl = bool(body.get("also_stl", True))
            job = app.start_job("export", lambda j: app.export(j, cfg, also_stl))
            return self._json({"job": job.id})
        if path == "/api/calibrate":
            return self._json(app.calibrate(body))
        if path == "/api/config":
            if body.get("reset") is True:
                try:
                    if os.path.exists(app.config_path):
                        os.remove(app.config_path)
                except OSError as e:
                    raise ApiError(f"could not remove {app.config_path}: {e}", 500)
                return self._json({"ok": True, "saved": False, "path": app.config_path, "config": app.C.default_config()})
            if not isinstance(body.get("config"), dict):
                raise ApiError("'config' must be an object")
            cfg = app.normalize(body["config"])
            cfg.pop("autosize_notes", None)
            try:
                app.C.save(cfg, app.config_path)
            except OSError as e:
                raise ApiError(f"could not write {app.config_path}: {e}", 500)
            return self._json({"ok": True, "saved": True, "path": app.config_path, "config": cfg})
        if path.startswith("/api/job/") and path.endswith("/cancel"):
            job = app.get_job(path[len("/api/job/"):-len("/cancel")].strip("/"))
            job.cancel = True
            return self._json(job.to_dict(with_result=False))
        self._error(404, f"no such endpoint: POST {path}")


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows address reuse lets two programs share one port, so a busy port must fail and the next be tried.
    allow_reuse_address = sys.platform != "win32"
    request_queue_size = 64

    def handle_error(self, request, client_address):          # dropped connections are routine; stay quiet
        pass

    def server_close(self):
        super().server_close()
        app = getattr(self, "app", None)
        if app is not None:
            app.cad.close()


def create_server(port: int = 8765, root: str | None = None, config_path: str | None = None, exports_dir: str | None = None,
                  verbose: bool = False, cad_inline: bool = False, host: str = "127.0.0.1"):
    """Build (httpd, app). Call httpd.serve_forever() (or run it in a thread); httpd.server_close() stops the CAD worker."""
    app = App(root=root, config_path=config_path, exports_dir=exports_dir, cad_inline=cad_inline)
    handler = type("PusherHandler", (Handler,), {"app": app, "verbose": verbose})
    httpd = _Server((host, port), handler)
    httpd.app = app
    return httpd, app


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pusher.server", description="Helmet electrode pusher - local design app")
    ap.add_argument("--port", type=int, default=8765, help="port on 127.0.0.1 (default 8765; the next free one is used if busy)")
    ap.add_argument("--no-browser", action="store_true", help="do not open the default browser")
    ap.add_argument("--verbose", action="store_true", help="log every request")
    ap.add_argument("--cad-worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.cad_worker:
        return _cad_worker_stdio()

    httpd = app = None
    last = None
    for port in ([0] if args.port == 0 else range(args.port, args.port + 20)):
        try:
            httpd, app = create_server(port, verbose=args.verbose)
            break
        except OSError as e:
            last = e
    if httpd is None:
        print(f"Could not open a port near {args.port}: {last}", file=sys.stderr)
        return 1
    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    if httpd.server_address[1] != args.port and args.port != 0:
        print(f"Port {args.port} is busy; using {httpd.server_address[1]}.")
    print(f"Helmet Pusher is running at {url}   (Ctrl+C to stop)", flush=True)
    print(f"Project folder: {app.root}", flush=True)

    def warm():
        try:
            app.design(app.saved_config())                # loads the helmet data and fills the arm cache
        except Exception as e:
            print(f"warning: first design evaluation failed: {type(e).__name__}: {e}", file=sys.stderr)
    threading.Thread(target=warm, name="warm-up", daemon=True).start()
    if not args.no_browser:
        def open_browser():
            try:
                import webbrowser
                webbrowser.open(url)
            except Exception:
                pass
        threading.Timer(0.6, open_browser).start()
    try:
        import signal

        def _term(*_a):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, _term)            # a plain `kill` shuts down as cleanly as Ctrl+C
    except Exception:
        pass
    try:
        httpd.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
