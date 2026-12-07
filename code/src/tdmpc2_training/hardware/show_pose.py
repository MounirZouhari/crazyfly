"""Live OptiTrack readout of the drone: yaw, tilt, position and tracking quality. No radio, no motors.

Use it to turn the drone until yaw reads near 0 before flying, and to check that Motive
tracks it without dropouts (tracked should stay near 100%). Ctrl+C to quit.

  .venv/bin/python code/src/tdmpc2_training/hardware/show_pose.py --mocap-rb-id 86 \
      --mocap-server 192.168.50.160 --mocap-client 192.168.50.192 [--nose-flip]
"""
import argparse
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
a = p.parse_args()

from mocap_stream import NatNetPoseStream  # noqa: E402

stream = NatNetPoseStream(a.mocap_server, a.mocap_client, sdk_dir=a.mocap_sdk_dir)
stream.start()
mocap = Mocap(stream, a.mocap_rb_id)
if a.nose_flip:
    mocap.body_fix = R.from_euler("z", 180, degrees=True)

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
                print(f"\ryaw {yaw:7.1f} deg  tilt {tilt_deg(q):5.1f} deg  "
                      f"x {pos[0]:6.3f}  y {pos[1]:6.3f}  z {pos[2]:6.3f} m  "
                      f"tracked {100 * fresh / max(total, 1):5.1f}%   {ok}      ", end="", flush=True)
                fresh, total, last_print = 0, 0, now
        time.sleep(0.005)
except KeyboardInterrupt:
    print()
finally:
    stream.shutdown()
    os._exit(0)
