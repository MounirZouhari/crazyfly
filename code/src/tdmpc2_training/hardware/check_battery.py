"""Print the Crazyflie's battery voltage over the radio (motors stay off).

    .venv/bin/python code/src/tdmpc2_training/hardware/check_battery.py [--uri radio://0/80/2M/E7E7E7E703]
"""
import argparse
import sys
import time

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.log import LogConfig
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie

p = argparse.ArgumentParser()
p.add_argument("--uri", default="radio://0/80/2M/E7E7E7E703")
uri = p.parse_args().uri

cflib.crtp.init_drivers()
readings = []
try:
    with SyncCrazyflie(uri, cf=Crazyflie(rw_cache="./cache")) as scf:
        conf = LogConfig(name="battery", period_in_ms=100)
        conf.add_variable("pm.vbat", "float")
        scf.cf.log.add_config(conf)
        conf.data_received_cb.add_callback(lambda _t, data, _c: readings.append(data["pm.vbat"]))
        conf.start()
        time.sleep(1.5)
        conf.stop()
except Exception as error:
    sys.exit(f"Could not reach the drone at {uri}: {error}\nIs it switched on, with the Crazyradio plugged in?")

if not readings:
    sys.exit("Connected, but no battery reading came back.")
v = sorted(readings)[len(readings) // 2]
if v >= 4.0:
    verdict = "full: good to fly"
elif v >= 3.85:
    verdict = "OK for a few short flights"
elif v >= 3.75:
    verdict = "low: one short flight at most, then charge"
else:
    verdict = "too low: charge or swap it (the flight script refuses below 3.75 V)"
print(f"Battery: {v:.2f} V  ->  {verdict}")
print("(Full = 4.2 V, empty = about 3.0 V. Read it with the motors off; it drops while flying.)")
