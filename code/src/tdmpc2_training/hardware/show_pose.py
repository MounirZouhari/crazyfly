"""Live OptiTrack readout of the drone: yaw, tilt, position and tracking quality. No radio, no motors.

Use it to turn the drone until yaw reads near 0 before flying, and to check that Motive
tracks it without dropouts (tracked should stay near 100%). Ctrl+C to quit.

  .venv/bin/python code/src/tdmpc2_training/hardware/show_pose.py --mocap-rb-id 86 \
      --mocap-server 192.168.50.160 --mocap-client 192.168.50.192 [--nose-flip]
"""
import argparse
import json
import os
import time
from pathlib import Path

from fly_tdmpc2 import Mocap, R, tilt_deg, yaw_deg

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--mocap-rb-id", type=int, required=True)
p.add_argument("--mocap-server", default="192.168.50.160")
p.add_argument("--mocap-client", default="192.168.50.192")
p.add_argument("--mocap-sdk-dir", default=str(Path.home() / "NatNetSDK/Samples/PythonClient"))
p.add_argument("--nose-flip", action="store_true", help="same meaning as in fly_tdmpc2.py")
p.add_argument("--json", action="store_true", help="one JSON line per update (for flight_ui.py)")
a = p.parse_args()

from mocap_stream import NatNetPoseStream  # noqa: E402

import socket, subprocess, sys  # noqa: E402
try:  # NatNet exits silently if the client IP is not one of this laptop's addresses
    socket.socket(socket.AF_INET, socket.SOCK_DGRAM).bind((a.mocap_client, 0))
except OSError:
    ips = subprocess.run(["hostname", "-I"], capture_output=True, text=True).stdout.split()
    msg = {"missing": True, "rb_id": a.mocap_rb_id, "bad_client": True, "client": a.mocap_client,
           "server": a.mocap_server, "laptop_ips": [i for i in ips if ":" not in i]}
    print(json.dumps(msg) if a.json else
          f"This laptop is not at {a.mocap_client}; its addresses: {msg['laptop_ips']}. On TP-Link?", flush=True)
    sys.exit(1)

stream = NatNetPoseStream(a.mocap_server, a.mocap_client, sdk_dir=a.mocap_sdk_dir)
stream.start()
mocap = Mocap(stream, a.mocap_rb_id)
if a.nose_flip:
    mocap.body_fix = R.from_euler("z", 180, degrees=True)

if not a.json:
    print("Turn the drone until yaw reads between -15 and +15 (fly_tdmpc2.py refuses otherwise).")
    print("yaw > 0: turn the drone clockwise (seen from above); yaw < 0: turn it counter-clockwise.\n")
fresh, total, last_print = 0, 0, 0.0
try:
    while True:
        pose = mocap.read()
        if pose is not None:
            pos, q, _vel, frozen = pose
            total += 1
            fresh += frozen < 0.02
            now = time.time()
            if now - last_print > 0.25:
                yaw = yaw_deg(q)
                ok = "OK to fly" if abs(yaw) <= 15 and tilt_deg(q) <= 20 else "turn it"
                if a.json:
                    print(json.dumps({"yaw": round(yaw, 2), "tilt": round(tilt_deg(q), 2),
                                      "x": round(float(pos[0]), 4), "y": round(float(pos[1]), 4),
                                      "z": round(float(pos[2]), 4),
                                      "tracked": round(100 * fresh / max(total, 1), 1)}), flush=True)
                else:
                    print(f"\ryaw {yaw:7.1f} deg  tilt {tilt_deg(q):5.1f} deg  "
                          f"x {pos[0]:6.3f}  y {pos[1]:6.3f}  z {pos[2]:6.3f} m  "
                          f"tracked {100 * fresh / max(total, 1):5.1f}%   {ok}      ", end="", flush=True)
                fresh, total, last_print = 0, 0, now
        elif a.json and time.time() - last_print > 1.0:
            last_print = time.time()
            seen = sorted({i & 0xFFFF for i in stream.seen_ids()})
            print(json.dumps({"missing": True, "rb_id": a.mocap_rb_id, "seen": seen,
                              "server": a.mocap_server, "client": a.mocap_client}), flush=True)
        time.sleep(0.005)
except KeyboardInterrupt:
    print()
finally:
    stream.shutdown()
    os._exit(0)
