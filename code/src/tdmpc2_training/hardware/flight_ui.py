"""Flight deck: a browser interface for fly_tdmpc2.py (pick settings, check the drone, fly, stop).

Run it on the flight laptop, then open http://127.0.0.1:8050 in the browser:

    .venv/bin/python code/src/tdmpc2_training/hardware/flight_ui.py

It only starts the same scripts you would type by hand (fly_tdmpc2.py, show_pose.py,
check_battery.py), so every safety stop in fly_tdmpc2.py still applies. STOP in the page
(or the space bar) sends Ctrl+C to the flight script, which cuts the motors at once.
Ctrl+C in this terminal does the same and closes the interface.
It listens on this laptop only (127.0.0.1): nobody else on the Wi-Fi can reach it.
"""
import csv
import json
import logging
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_from_directory

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
FLIGHTS = REPO / "outputs/flights"
PAGE_DIR = HERE / "flight_ui"
PY = sys.executable
PORT = 8050

app = Flask(__name__)


# ------------------------------------------------------------------------------------------------
# Events to the page (server-sent events): every subscriber gets its own queue
# ------------------------------------------------------------------------------------------------
_subscribers: list[queue.Queue] = []
_sub_lock = threading.Lock()


def publish(kind, **data):
    event = {"kind": kind, **data}
    with _sub_lock:
        for q in list(_subscribers):
            try:
                q.put_nowait(event)
            except queue.Full:
                pass


@app.get("/api/events")
def events():
    q: queue.Queue = queue.Queue(maxsize=2000)
    with _sub_lock:
        _subscribers.append(q)
    q.put({"kind": "hello", "job": job.snapshot(), "preview": preview.running()})

    def stream():
        try:
            while True:
                try:
                    event = q.get(timeout=10)
                    yield f"data: {json.dumps(event)}\n\n"
                except queue.Empty:
                    yield ": keep-alive\n\n"
        finally:
            with _sub_lock:
                if q in _subscribers:
                    _subscribers.remove(q)

    return Response(stream(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ------------------------------------------------------------------------------------------------
# Child processes
# ------------------------------------------------------------------------------------------------
def spawn(args):
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    return subprocess.Popen([PY, "-u", *args], cwd=REPO, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, env=env)


def read_lines(proc, on_line):
    """Call on_line for every output line (split on newlines and carriage returns)."""
    buf = b""
    fd = proc.stdout.fileno()
    while True:
        chunk = os.read(fd, 4096)
        if not chunk:
            break
        buf += chunk
        while True:
            cut = min((i for i in (buf.find(b"\n"), buf.find(b"\r")) if i >= 0), default=-1)
            if cut < 0:
                break
            line, buf = buf[:cut], buf[cut + 1:]
            if line.strip():
                on_line(line.decode(errors="replace"))
    if buf.strip():
        on_line(buf.decode(errors="replace"))


def interrupt(proc, wait=3.0):
    """Ctrl+C the process (the flight script stops the motors in its finally block)."""
    if proc is None or proc.poll() is not None:
        return
    proc.send_signal(signal.SIGINT)
    try:
        proc.wait(timeout=wait)
    except subprocess.TimeoutExpired:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()   # the drone's own watchdog cuts the motors when setpoints stop


class Preview:
    """show_pose.py --json: live yaw / tilt / tracking while the drone sits on the table."""

    def __init__(self):
        self.proc = None
        self.lock = threading.Lock()

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self, s):
        with self.lock:
            if self.running():
                return
            args = [str(HERE / "show_pose.py"), "--json", "--mocap-rb-id", str(int(s["rb_id"])),
                    "--mocap-server", s["server"], "--mocap-client", s["client"]]
            if s.get("nose_flip"):
                args.append("--nose-flip")
            self.proc = spawn(args)
            proc = self.proc
        publish("preview_state", running=True)

        def pump():
            def on_line(line):
                try:
                    publish("pose", **json.loads(line))
                except (json.JSONDecodeError, TypeError):
                    publish("log", source="check", line=line)
            read_lines(proc, on_line)
            proc.wait()
            publish("preview_state", running=False)
        threading.Thread(target=pump, daemon=True).start()

    def stop(self):
        with self.lock:
            proc, self.proc = self.proc, None
        interrupt(proc)


preview = Preview()


class Job:
    """One run of fly_tdmpc2.py (real flight, dry run or simulation)."""

    def __init__(self):
        self.proc = None
        self.kind = None          # flight | sim | dry
        self.state = "idle"       # idle | loading | ready | flying | ended
        self.info = {}
        self.lock = threading.Lock()

    def snapshot(self):
        return {"run_kind": self.kind, "state": self.state, "info": self.info,
                "alive": self.proc is not None and self.proc.poll() is None}

    def set_state(self, state, **info):
        self.state = state
        self.info.update(info)
        publish("job", **self.snapshot())

    def start(self, s, kind):
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                raise RuntimeError("a run is already going")
            preview.stop()            # one OptiTrack client at a time
            self.kind, self.info = kind, {"settings": s}
            self.proc = spawn(build_args(s, kind))
            proc = self.proc
        self.set_state("loading")
        threading.Thread(target=self._pump, args=(proc,), daemon=True).start()

    def _pump(self, proc):
        def on_line(line):
            if line.startswith("@UI "):
                try:
                    msg = json.loads(line[4:])
                except json.JSONDecodeError:
                    return
                if "tel" in msg:
                    publish("tel", **msg["tel"])
                elif "pose" in msg:
                    self.info["pose"] = msg["pose"]
                    publish("job", **self.snapshot())
                elif "checks" in msg:
                    self.info["checks"] = msg["checks"]
                    publish("job", **self.snapshot())
                elif "ask" in msg:
                    self.set_state("ready")
                elif "started" in msg:
                    self.set_state("flying", started=msg["started"])
                elif "end" in msg:
                    self.set_state("ended", end=msg["end"])
                return
            if line.startswith("STOPPED BEFORE TAKE-OFF:"):
                self.info["refused"] = line.split(":", 1)[1].strip()
                publish("job", **self.snapshot())
            publish("log", source="run", line=line)

        read_lines(proc, on_line)
        code = proc.wait()
        if self.state != "ended":
            self.info.setdefault("end", {"reason": self.info.get("refused") or "the script ended early "
                                         "(see the console)", "flew": False})
            self.state = "ended"
        self.info["exit_code"] = code
        publish("job", **self.snapshot())
        publish("history_changed")

    def confirm(self):
        if self.state == "ready" and self.proc is not None and self.proc.poll() is None:
            self.proc.stdin.write(b"fly\n")
            self.proc.stdin.flush()
            self.set_state("loading", confirming=True)
            return True
        return False

    def stop(self):
        proc = self.proc
        if proc is None or proc.poll() is not None:
            return False
        if self.state == "ready":   # still at the "type fly" question: answer no
            try:
                proc.stdin.write(b"no\n")
                proc.stdin.flush()
                return True
            except OSError:
                pass
        threading.Thread(target=interrupt, args=(proc,), daemon=True).start()
        return True


job = Job()


def build_args(s, kind):
    table = float(s.get("table_height", 0.72))
    hold = float(s["hold_height"])
    climb = float(s.get("climb_speed", 0.3))
    # The script's --duration starts at lift-off and includes the climb to full height.
    duration = float(s["hover_time"]) + max(0.0, hold - (table + 0.08)) / max(climb, 0.05)
    args = [str(HERE / "fly_tdmpc2.py"), "--ui",
            "--model", s["model"], "--mode", s["mode"], "--command", s.get("command", "averaged"),
            "--hover-pct", str(float(s["hover_pct"])), "--max-pct", str(float(s["max_pct"])),
            "--hold-height", str(hold), "--duration", f"{duration:.2f}", "--climb-speed", str(climb),
            "--land-speed", str(float(s.get("land_speed", 0.25))), "--table-height", str(table),
            "--max-tilt", str(float(s.get("max_tilt", 50))), "--bound", str(float(s.get("bound", 0))), "--fence", str(float(s.get("fence", 2.0))),
            "--max-height", str(float(s.get("max_height", 1.8)))]
    if s.get("follow"):
        args += ["--follow-rb-id", str(int(s.get("follow_id", 90))),
                 "--follow-offset", "0", "0", str(float(s.get("follow_dz", 0.5))),
                 "--follow-speed", str(float(s.get("follow_speed", 0.8))),
                 "--follow-radius", str(float(s.get("follow_radius", 1.0))),
                 "--follow-lead", str(float(s.get("follow_lead_ms", 0)) / 1000.0)]
        if kind == "sim":
            args += ["--sim-follow", s.get("sim_follow", "circle"),
                     "--sim-follow-speed", str(float(s.get("sim_follow_speed", 0.5)))]
    elif s.get("path") and str(s.get("waypoints", "")).strip():
        args += ["--waypoints", str(s["waypoints"]), "--waypoint-speed", str(float(s.get("waypoint_speed", 0.3))),
                 "--waypoint-hold", str(float(s.get("waypoint_hold", 3.0))),
                 "--follow-radius", str(float(s.get("follow_radius", 1.0)))]
    if kind == "sim":
        args += ["--sim-test", "--yes", "--allow-battery"]
    else:
        args += ["--mocap-rb-id", str(int(s["rb_id"])), "--mocap-server", s["server"],
                 "--mocap-client", s["client"], "--uri", s["uri"]]
        if s.get("nose_flip"):
            args.append("--nose-flip")
        if kind == "dry":
            args.append("--dry-run")
    return args


# ------------------------------------------------------------------------------------------------
# API
# ------------------------------------------------------------------------------------------------
@app.get("/")
def page():
    return send_from_directory(PAGE_DIR, "index.html")


@app.post("/api/run")
def run():
    body = request.get_json(force=True)
    try:
        job.start(body["settings"], body.get("kind", "flight"))
    except RuntimeError as error:
        return jsonify(ok=False, error=str(error)), 409
    return jsonify(ok=True)


@app.post("/api/confirm")
def confirm():
    return jsonify(ok=job.confirm())


@app.post("/api/stop")
def stop():
    return jsonify(ok=job.stop())


@app.post("/api/preview")
def preview_toggle():
    body = request.get_json(force=True)
    if body.get("on"):
        if job.proc is not None and job.proc.poll() is None:
            return jsonify(ok=False, error="a run is going"), 409
        preview.start(body["settings"])
    else:
        threading.Thread(target=preview.stop, daemon=True).start()
    return jsonify(ok=True)


@app.post("/api/battery")
def battery():
    if job.proc is not None and job.proc.poll() is None:
        return jsonify(ok=False, text="A run is using the radio."), 409
    uri = request.get_json(force=True).get("uri", "radio://0/80/2M/E7E7E7E703")
    try:
        out = subprocess.run([PY, str(HERE / "check_battery.py"), "--uri", uri], cwd=HERE,
                             capture_output=True, text=True, timeout=20)
        text = (out.stdout + out.stderr).strip()
    except subprocess.TimeoutExpired:
        text = "No answer from the drone in 20 s. Is it on, with the Crazyradio plugged in?"
    volts = None
    for word in text.replace("V", " ").split():
        try:
            v = float(word)
            if 2.0 < v < 4.5:
                volts = v
                break
        except ValueError:
            pass
    return jsonify(ok=True, text=text.splitlines()[0] if text else "", volts=volts)


def laptop_status():
    on_ac = [Path(f).read_text().strip() for f in Path("/sys/class/power_supply").glob("A*/online")]
    plugged = (not on_ac) or ("1" in on_ac)
    try:
        profile = subprocess.run(["powerprofilesctl", "get"], capture_output=True, text=True,
                                 timeout=3).stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        profile = None
    return {"plugged": plugged, "profile": profile}


@app.get("/api/laptop")
def laptop():
    return jsonify(laptop_status())


@app.post("/api/laptop/performance")
def performance():
    try:
        subprocess.run(["powerprofilesctl", "set", "performance"], timeout=5, check=True)
    except (OSError, subprocess.SubprocessError) as error:
        return jsonify(ok=False, error=str(error), **laptop_status())
    return jsonify(ok=True, **laptop_status())


# ------------------------------------------------------------------------------------------------
# Flight history (outputs/flights)
# ------------------------------------------------------------------------------------------------
_summary_cache: dict[str, dict] = {}


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def num(row, key):
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return float("nan")


def median(values):
    values = sorted(v for v in values if v == v)
    return values[len(values) // 2] if values else None


def summarise(stamp, tag):
    csv_files = sorted(FLIGHTS.glob(f"{stamp}_{tag}_*.csv"))
    if not csv_files:
        return None
    path = csv_files[0]
    key = f"{path}:{path.stat().st_mtime}"
    if key in _summary_cache:
        return _summary_cache[key]
    rows = read_rows(path)
    settings, result = {}, {}
    try:
        settings = json.loads((FLIGHTS / f"{stamp}_{tag}_settings.json").read_text())
    except (OSError, json.JSONDecodeError):
        pass
    try:
        result = json.loads((FLIGHTS / f"{stamp}_{tag}_result.json").read_text())
    except (OSError, json.JSONDecodeError):
        pass
    air = [r for r in rows if r.get("phase") in ("hover", "land")]
    rest_z = num(rows[0], "z") if rows else float("nan")
    hover = [r for r in rows if r.get("phase") == "hover"]
    summary = {
        "stamp": stamp, "kind": tag,
        "when": f"{stamp[9:11]}:{stamp[11:13]}:{stamp[13:15]}", "date": f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}",
        "model": settings.get("model"), "mode": settings.get("mode"),
        "hover_pct": settings.get("hover_pct"), "hold_height": settings.get("hold_height"),
        "duration": settings.get("duration"),
        "air_s": round(num(air[-1], "t") - num(air[0], "t"), 1) if len(air) > 1 else 0.0,
        "max_z": round(max((num(r, "z") for r in rows), default=float("nan")), 2) if rows else None,
        "err_cm": round(100 * median(num(r, "err_m") for r in hover), 1) if hover else None,
        "ms": round(median(num(r, "decide_ms") for r in hover), 1) if hover else None,
        "vbat_rest": round(num(rows[0], "vbat"), 2) if rows else None,
        "vbat_air": median(num(r, "vbat") for r in air),
        "landed": bool(rows) and any(r.get("phase") == "land" for r in rows) and num(rows[-1], "z") < rest_z + 0.06,
        "reason": result.get("stop_reason"),
        "steps": len(rows),
    }
    _summary_cache[key] = summary
    return summary


@app.get("/api/history")
def history():
    out = []
    for settings in sorted(FLIGHTS.glob("*_settings.json"), reverse=True)[:60]:
        stamp, tag = settings.name[:15], settings.name[16:].split("_")[0]
        if tag not in ("flight", "sim", "dry"):
            continue
        s = summarise(stamp, tag)
        if s and s["steps"] > 5:
            out.append(s)
    return jsonify(out)


@app.get("/api/trace/<stamp>/<tag>")
def trace(stamp, tag):
    if not (stamp.replace("_", "").isdigit() and tag in ("flight", "sim", "dry")):
        return jsonify(error="bad name"), 400
    files = sorted(FLIGHTS.glob(f"{stamp}_{tag}_*.csv"))
    if not files:
        return jsonify(error="not found"), 404
    rows = read_rows(files[0])
    step = max(1, len(rows) // 1500)
    keys = ["t", "x", "y", "z", "target_z", "err_m", "tilt_deg", "pct", "decide_ms", "vbat"]
    data = {k: [num(r, k) if num(r, k) == num(r, k) else None for r in rows[::step]] for k in keys}
    data["phase"] = [r.get("phase") for r in rows[::step]]
    return jsonify(data)


if __name__ == "__main__":
    def shutdown(*_):
        # Ctrl+C the scripts directly (they stop the motors themselves), then leave.
        for proc in (job.proc, preview.proc):
            if proc is not None and proc.poll() is None:
                proc.send_signal(signal.SIGINT)
        os._exit(0)
    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    logging.getLogger("werkzeug").setLevel(logging.ERROR)   # no line per request in the terminal
    print(f"Flight deck: open http://127.0.0.1:{PORT} in your browser (Ctrl+C here stops everything).")
    app.run(host="127.0.0.1", port=PORT, threaded=True, debug=False, use_reloader=False)
