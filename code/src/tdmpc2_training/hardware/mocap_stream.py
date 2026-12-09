# Copied from github.com/shazia-dewan/multi-agentCrazyflieLift (commit 7f948d6, Dec 5 2026),
# code/src/hardware_model_testing/mocap_stream.py, written by the lab's MAPPO team (Shazia Dewan et al.).
# Changes: start() also works with NatNet SDK 4.3 (run() needs the 'd' thread option);
# shutdown() gives up after 2 s instead of hanging; shutdown() first sends NAT_DISCONNECT so Motive drops
# this client (the SDK only closes its sockets, leaving a stale unicast client in Motive) (Dec 8 2026).

"""NatNet listener thread that stores the latest rigid-body pose."""

from __future__ import annotations

import contextlib
import io
import os
import sys
import threading
import time
from typing import Any, Callable, Optional

import numpy as np


def _load_natnet_client(sdk_dir: Optional[str]):
    # Import NatNetClient from --mocap-sdk-dir, else from this folder.
    search = []
    if sdk_dir:
        search.append(os.path.abspath(sdk_dir))
    search.append(os.path.dirname(os.path.abspath(__file__)))
    for path in search:
        if path not in sys.path:
            sys.path.insert(0, path)
        try:
            from NatNetClient import NatNetClient  # type: ignore

            return NatNetClient
        except ImportError:
            continue
    raise ImportError(
        "Could not import NatNetClient. Copy NatNetClient.py next to run_hardware.py "
        "or pass --mocap-sdk-dir pointing at NatNet SDK/Samples (or PythonClient)."
    )


def _silence_natnet_prints(NatNetClient) -> None:
    """Drop SDK 4.x 'MoCap Frame: N' prints so the flight terminal stays readable.

    set_print_level(0) is not enough; the SDK still prints every packet.
    We wrap its private __process_message and swallow stdout.
    """
    orig = getattr(NatNetClient, "_NatNetClient__process_message", None)
    if orig is None or getattr(orig, "_mocap_quiet", False):
        return

    def quiet(self, data, print_level=0):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            return orig(self, data, 0)

    quiet._mocap_quiet = True  # type: ignore[attr-defined]
    NatNetClient._NatNetClient__process_message = quiet


class NatNetPoseStream:
    """Background NatNet client. get_raw_pose() is Motive Y-up, not policy Z-up."""

    def __init__(
        self,
        server_ip: str,
        client_ip: str,
        sdk_dir: Optional[str] = None,
    ):
        self.server_ip = server_ip
        self.client_ip = client_ip
        self.sdk_dir = sdk_dir
        # NatNet thread writes, control loop reads.
        self._lock = threading.Lock()
        # id -> (xyz metres, quat xyzw, valid, laptop time.time())
        self._poses: dict[int, tuple[np.ndarray, np.ndarray, bool, float]] = {}
        self._client: Any = None
        self._running = False

    def _on_rigid_body(self, *args):
        # SDK 3.x: (id, pos, rot, tracking_valid)
        # SDK 4.x: (id, pos, rot)  rot is (qx, qy, qz, qw)
        rb_id = int(args[0])
        pos = np.array(args[1], dtype=np.float64).reshape(3)
        rot = np.array(args[2], dtype=np.float64).reshape(4)
        valid = True if len(args) < 4 else bool(args[3])
        now = time.time()
        packed = (pos, rot, valid, now)
        with self._lock:
            self._poses[rb_id] = packed
            # Motive sometimes packs extra bits in the ID; --mocap-rb-id 86
            # should still match.
            self._poses[rb_id & 0xFFFF] = packed

    def start(self) -> None:
        """Connect to Motive and start the listener thread."""
        NatNetClient = _load_natnet_client(self.sdk_dir)
        _silence_natnet_prints(NatNetClient)
        client = NatNetClient()
        listener: Callable = self._on_rigid_body

        if hasattr(client, "set_server_address"):
            client.set_server_address(self.server_ip)
            client.set_client_address(self.client_ip)
            if hasattr(client, "set_use_multicast"):
                client.set_use_multicast(False)  # lab is always unicast
            if hasattr(client, "set_print_level"):
                client.set_print_level(0)
            if hasattr(client, "rigid_body_listener"):
                client.rigid_body_listener = listener
            else:
                client.rigidBodyListener = listener
            if hasattr(client, "run"):
                import inspect
                # SDK 4.3's run(thread_option) needs 'd' (data + command threads); SDK 4.5's run() takes none.
                ok = client.run("d") if inspect.signature(client.run).parameters else client.run()
            else:
                ok = True
            if ok is False:
                raise RuntimeError(
                    "NatNetClient.run() failed. Check Motive streaming, IPs, and unicast."
                )
        else:
            client.serverIPAddress = self.server_ip
            client.localIPAddress = self.client_ip
            client.rigidBodyListener = listener
            if hasattr(client, "run"):
                client.run()
            else:
                raise RuntimeError("This NatNetClient.py has no run(); use the SDK 4.x PythonClient.")

        self._client = client
        self._running = True
        print(f"NatNet started (server={self.server_ip}, client={self.client_ip}, unicast)")

    def seen_ids(self) -> list[int]:
        """IDs that have sent at least one packet. Used in the wait timeout error."""
        with self._lock:
            return sorted(self._poses.keys())

    def get_raw_pose(self, rigid_body_id: int) -> Optional[tuple[np.ndarray, np.ndarray, bool, float]]:
        """Last packet for this Streaming ID, or None. Does not convert axes."""
        want = int(rigid_body_id)
        with self._lock:
            pose = self._poses.get(want)
            if pose is not None:
                return pose
            return self._poses.get(want & 0xFFFF)

    def wait_for_pose(self, rigid_body_id: int, timeout_s: float = 8.0):
        """Block until this ID appears. Startup uses this so we do not arm with no stream."""
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            pose = self.get_raw_pose(rigid_body_id)
            if pose is not None:
                return pose
            time.sleep(0.05)
        seen = self.seen_ids()
        raise TimeoutError(
            f"No NatNet rigid body id={rigid_body_id} after {timeout_s:.1f}s "
            f"(seen ids={seen}). Use Motive Streaming ID, e.g. --mocap-rb-id 86."
        )

    def shutdown(self) -> None:
        """Stop the SDK client; swallow its shutdown prints."""
        self._running = False
        client = self._client
        if client is None:
            return
        # The SDK's shutdown() only closes its sockets: Motive is never told this client left and keeps it
        # on its unicast list. Say goodbye first (NAT_DISCONNECT), as OptiTrack's C++ clients do.
        try:
            if getattr(client, "command_socket", None) is not None and hasattr(client, "NAT_DISCONNECT"):
                client.send_request(client.command_socket, client.NAT_DISCONNECT, "",
                                    (self.server_ip, getattr(client, "command_port", 1510)))
        except Exception:
            pass

        def stop():
            try:   # no stdout redirect here: it is process-wide and would outlive a stuck thread
                if hasattr(client, "shutdown"):
                    client.shutdown()
                elif hasattr(client, "stop"):
                    client.stop()
            except Exception:
                pass

        # The SDK's shutdown can block forever joining its socket threads; never let it hang the caller.
        stopper = threading.Thread(target=stop, daemon=True)
        stopper.start()
        stopper.join(timeout=2.0)
