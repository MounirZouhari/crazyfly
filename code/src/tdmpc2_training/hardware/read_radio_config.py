"""Read a Crazyflie's radio channel, speed and address over its USB cable (no cfclient needed).

Plug the drone into the laptop with the micro-USB cable, switch it on, then:
    .venv/bin/python code/src/tdmpc2_training/hardware/read_radio_config.py
Prints the radio URI to pass to fly_tdmpc2.py --uri. Reads only; changes nothing on the drone.
"""
import sys
import threading

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.mem import MemoryElement
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie

SPEEDS = {0: "250K", 1: "1M", 2: "2M"}

cflib.crtp.init_drivers()
usb = [uri for uri, _ in cflib.crtp.scan_interfaces() if uri.startswith("usb://")]
if not usb:
    sys.exit("No Crazyflie on USB. Plug in the micro-USB cable and switch the drone on.")
print(f"Found {usb[0]}, reading its radio settings ...")

with SyncCrazyflie(usb[0], cf=Crazyflie(rw_cache="./cache")) as scf:
    mems = scf.cf.mem.get_mems(MemoryElement.TYPE_I2C)
    if not mems:
        sys.exit("This drone has no configuration memory (EEPROM).")
    done = threading.Event()
    mems[0].update(lambda _mem: done.set())
    if not done.wait(5.0):
        sys.exit("Timed out reading the configuration memory.")
    e = mems[0].elements
    channel, speed, address = e["radio_channel"], SPEEDS.get(e["radio_speed"], "?"), e["radio_address"]
    print(f"Radio channel: {channel}")
    print(f"Radio speed:   {speed}")
    print(f"Address:       0x{address:010X}")
    print(f"\nURI for fly_tdmpc2.py:  --uri radio://0/{channel}/{speed}/{address:010X}")
