"""Console side of the RH56DFTP hand: connection, state polling, ownership, movements.

* Connect only reads. Commands need "Enable hand control" from one browser, which then renews a
  lease; if the lease lapses (tab closed, focus lost, network gone) playback stops and the hand
  holds its current position.
* Every value is checked against the manual's ranges before it is sent (protocol.GROUPS).
* Stop holds the hand where it is (ANGLE_SET = ANGLE_ACT). It is not an emergency stop: the
  hand's own power switch is.
* Real hands (anything but 127.0.0.1) need the console's --enable-robot flag, like the G1.
* Camera streaming (WiLoR tracker, tracking/wilor_service.py) writes ANGLE_SET only while the
  browser keeps a short stream lease alive (renewed every 0.1 s while control is on), the tracker's
  data is fresh and confident, and the hand lease holds. Otherwise it writes nothing and the hand
  stays put. Start control begins after a countdown; showing peace signs with both hands for a
  second ends it (tracking/gestures.py), as do End control, Esc and losing the browser.
"""
import ipaddress
import json
import re
import urllib.request
import threading
import time
import uuid
from collections import deque
from pathlib import Path

from . import protocol as H
from .modbus import ModbusError, ModbusTCP
from .presets import ARRIVED, BUILTIN, BY_ID, KEEP, check_movement
from ..tracking.gestures import EndGesture, both_hands_peace

LEASE_SECONDS = 1.5
POLL_SECONDS = 0.1
TRACKER_URL = "http://127.0.0.1:8769"
STREAM_LEASE = 0.4           # the hold-to-stream button renews this every 0.1 s
STREAM_PERIOD = 0.04         # at most 25 writes per second
STREAM_MAX_AGE = 0.3         # tracker data older than this is not used
STREAM_MIN_CONFIDENCE = 0.5
STREAM_DEADBAND = 6          # write only when a DOF changed by more than this, or every STREAM_REFRESH
STREAM_REFRESH = 0.5
_LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def fetch_tracker(url=TRACKER_URL):
    with _LOCAL.open(url + "/status", timeout=0.25) as response:
        return json.load(response)
TACTILE_EVERY = 5            # read the tactile pads every 5th poll
STORE = Path(__file__).resolve().parent / "user_movements.json"
TARGETS = {
    "sim": ("Simulator", "127.0.0.1"),
    "g1_left": ("G1 left hand", H.G1_IPS["left"]),
    "g1_right": ("G1 right hand", H.G1_IPS["right"]),
    "factory": ("Factory default", H.FACTORY_IP),
    "custom": ("Custom address", None),
}


class HandError(Exception):
    pass


def _batches(regions, limit=125):
    """Group contiguous tactile pads into reads of at most `limit` registers."""
    batches, current = [], []
    for name, address, rows, cols in regions:
        registers = rows * cols
        start = current[0][1] if current else address
        end = address + 2 * registers
        if current and (address != current[-1][1] + 2 * current[-1][2] * current[-1][3]
                        or (end - start) // 2 > limit):
            batches.append(current)
            current = []
        current.append((name, address, rows, cols))
    if current:
        batches.append(current)
    return batches


TACTILE_BATCHES = _batches(H.TACTILE)


class HandController:
    def __init__(self, allow_robot=False, store=STORE, clock=time.monotonic, link_factory=ModbusTCP, tracker=fetch_tracker):
        self.allow_robot, self.store, self.clock, self.link_factory = allow_robot, Path(store), clock, link_factory
        self.tracker = tracker
        self.stream = None             # camera streaming state, see start_stream
        self.stream_last = None        # how the last stream ended, for the page
        self.lock = threading.RLock()
        self.link = None
        self.target = self.address = None
        self.port = H.PORT
        self.connected = False
        self.owner = self.generation = None
        self.deadline = 0.0
        self.state = {}
        self.tactile = {}
        self.tactile_ok = None
        self.speed, self.force = [1000] * 6, [1000] * 6
        self.player = None             # {"label", "steps", "index", "loop", "stop": Event}
        self.events = deque(maxlen=60)
        self.polls = 0
        self.poller = None
        self.event("Hand console ready. Choose the simulator or a hand and connect.")

    def event(self, message, level="info"):
        self.events.appendleft({"time": time.strftime("%H:%M:%S"), "message": message, "level": level})

    # ------------------------------------------------------------------ connection
    def connect(self, target, address=None, port=H.PORT):
        with self.lock:
            if self.connected:
                raise HandError("Disconnect first.")
            if target not in TARGETS:
                raise HandError("Unknown hand target.")
            label, default = TARGETS[target]
            address = (address or default or "").strip()
            try:
                ip = ipaddress.IPv4Address(address)
            except ValueError:
                raise HandError("Enter the hand's IPv4 address.") from None
            if type(port) is not int or not 1 <= port <= 65535:
                raise HandError("Port must be 1..65535.")
            if not ip.is_loopback:
                if not self.allow_robot:
                    raise HandError("Live hand connections are disabled. Restart with .\\start-control.ps1 -Robot.")
                if not (ip.is_private or ip.is_link_local):
                    raise HandError("The hand must be on a local network address.")
            link = self.link_factory(address, port)
            try:
                link.connect()
                angles = link.read_holding(H.ANGLE_ACT, 6)
            except (OSError, ConnectionError, ModbusError) as exc:
                link.close()
                raise HandError(f"No RH56 hand answered at {address}:{port} ({exc}).") from None
            self.link, self.target, self.address, self.port = link, target, address, port
            self.connected = True
            self.state = {"angle_act": angles}
            self.tactile_ok = None
            self.event(f"Connected to {label} at {address}:{port}. Reading only; enable control to move the hand.")
            self.poller = threading.Thread(target=self._poll_loop, name="hand-poll", daemon=True)
            self.poller.start()
            return self.snapshot()

    def disconnect(self, reason="Disconnected"):
        with self.lock:
            self._stop_player()
            self._end_stream(None)
            link, self.link = self.link, None
            was = self.connected
            self.connected = False
            self.owner = self.generation = None
            self.state, self.tactile = {}, {}
        if link is not None:
            link.close()
        if was:
            self.event(f"{reason}.")

    def _poll_loop(self):
        link = self.link
        while True:
            with self.lock:
                if self.link is not link or not self.connected:
                    return
                if self.owner and self.clock() > self.deadline:
                    self._release("Browser lease expired: playback stopped, hand holds its position")
            try:
                state = self._read_state(link)
                tactile = self._read_tactile(link) if self.polls % TACTILE_EVERY == 0 and self.tactile_ok is not False else None
            except (OSError, ConnectionError) as exc:
                with self.lock:
                    if self.link is link:
                        self._stop_player()
                self.disconnect(f"Hand connection lost ({exc})")
                return
            with self.lock:
                if self.link is not link:
                    return
                self.state = state
                if tactile is not None:
                    self.tactile = tactile
                self.polls += 1
            time.sleep(POLL_SECONDS)

    @staticmethod
    def _read_state(link):
        angles = link.read_holding(H.ANGLE_ACT, 6)
        targets = H.to_signed(link.read_holding(H.ANGLE_SET, 6))
        try:  # FORCE_ACT, CURRENT, ERROR, STATUS, TEMP are contiguous (1582..1623)
            block = link.read_holding(H.FORCE_ACT, 21)
            force, current = H.to_signed(block[0:6]), block[6:12]
            error, status, temp = (H.unpack_bytes(block[i:i + 3], 6) for i in (12, 15, 18))
        except ModbusError:
            force = H.to_signed(link.read_holding(H.FORCE_ACT, 6))
            current = link.read_holding(H.CURRENT, 6)
            error, status, temp = (H.unpack_bytes(link.read_holding(a, 3), 6) for a in (H.ERROR, H.STATUS, H.TEMP))
        return {"angle_act": angles, "angle_set": targets, "force_act": force, "current": current,
                "error": error, "status": status, "temp": temp, "time": time.time()}

    def _read_tactile(self, link):
        pads = {}
        try:
            for batch in TACTILE_BATCHES:
                start = batch[0][1]
                count = sum(rows * cols for _, _, rows, cols in batch)
                words = link.read_holding(start, count)
                offset = 0
                for name, _, rows, cols in batch:
                    pads[name] = words[offset:offset + rows * cols]
                    offset += rows * cols
        except ModbusError:
            self.tactile_ok = False  # e.g. a hand without tactile sensors
            return None
        self.tactile_ok = True
        return pads

    # ------------------------------------------------------------------ ownership
    def enable(self, owner):
        with self.lock:
            if not self.connected:
                raise HandError("Connect to a hand first.")
            if not isinstance(owner, str) or not 8 <= len(owner) <= 100:
                raise HandError("Missing browser session.")
            if self.owner and self.owner != owner and self.clock() <= self.deadline:
                raise HandError("Another browser controls the hand.")
            self.owner, self.generation = owner, uuid.uuid4().hex
            self.deadline = self.clock() + LEASE_SECONDS
            self.event("Hand control enabled for this browser.")
            return {"generation": self.generation}

    def _authorize(self, owner, generation):
        if not self.connected:
            raise HandError("The hand is not connected.")
        if not self.owner or owner != self.owner or generation != self.generation:
            raise HandError("Hand control is not enabled for this browser.")
        if self.clock() > self.deadline:
            self._release("Browser lease expired")
            raise HandError("Hand control lease expired. Enable it again.")
        self.deadline = self.clock() + LEASE_SECONDS

    def heartbeat(self, owner, generation):
        with self.lock:
            self._authorize(owner, generation)
            return {"ok": True}

    def disable(self, owner=None, reason="Hand control disabled"):
        with self.lock:
            if owner is not None and owner != self.owner:
                return {"ok": True}
            self._release(reason)
            return {"ok": True}

    def _release(self, reason):
        self._end_stream(None)
        if self.player:
            self._stop_player()
            self._hold("hold after release")
        if self.owner:
            self.owner = self.generation = None
            self.event(reason + ".")

    # ------------------------------------------------------------------ commands
    def _write(self, group, values):
        checked = H.GROUPS[group].check(values)
        try:
            self.link.write_registers(H.GROUPS[group].address, H.to_unsigned(checked))
        except ModbusError as exc:
            self.event(f"{group} refused by the hand: {exc}", "error")
            raise HandError(f"The hand refused {group}: {exc}") from None
        except (OSError, ConnectionError) as exc:
            raise HandError(f"Hand connection lost ({exc}).") from None
        return checked

    def command(self, owner, generation, angles=None, speed=None, force=None):
        """One immediate pose: speed and force limits first, then angles."""
        with self.lock:
            self._authorize(owner, generation)
            for name, values in (("SPEED_SET", speed), ("FORCE_SET", force), ("ANGLE_SET", angles)):
                if values is not None:
                    H.GROUPS[name].check(values)
            self._stop_player()
            if speed is not None:
                self.speed = self._write("SPEED_SET", speed)
            if force is not None:
                self.force = self._write("FORCE_SET", force)
            if angles is not None:
                self._write("ANGLE_SET", angles)
            return {"ok": True}

    def hold(self, reason="Stop: holding the current position"):
        with self.lock:
            self._stop_player()
            self._end_stream(None)
            if self.connected:
                self._hold(reason)
            return {"ok": True}

    def _hold(self, reason):
        try:
            current = self.link.read_holding(H.ANGLE_ACT, 6)
            self.link.write_registers(H.ANGLE_SET, [min(1000, max(0, v)) for v in current])
            self.event(f"{reason}.")
        except (OSError, ConnectionError, ModbusError) as exc:
            self.event(f"Stop could not be confirmed: {exc}. Use the hand's power switch if it keeps moving.", "error")

    def clear_errors(self, owner, generation):
        with self.lock:
            self._authorize(owner, generation)
            try:
                self.link.write_register(H.CLEAR_ERROR, 1)
            except (OSError, ConnectionError, ModbusError) as exc:
                raise HandError(f"Clear errors failed: {exc}") from None
            self.event("Clear errors sent (over-temperature clears itself when the actuator cools).")
            return {"ok": True}

    # ------------------------------------------------------------------ movements
    def movements(self):
        return [dict(m) for m in BUILTIN] + self._load()

    def _load(self):
        try:
            data = json.loads(self.store.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        good = []
        for item in data if isinstance(data, list) else []:
            try:
                good.append({"id": item["id"], "label": item["label"], "group": "Custom",
                             "steps": check_movement(item["steps"]), "note": item.get("note", ""), "builtin": False})
            except (KeyError, TypeError, ValueError):
                continue
        return good

    def save_movement(self, label, steps, note=""):
        if not isinstance(label, str) or not 1 <= len(label.strip()) <= 60:
            raise HandError("Name the movement (1 to 60 characters).")
        try:
            steps = check_movement(steps)
        except ValueError as exc:
            raise HandError(str(exc)) from None
        label = label.strip()
        slug = "custom_" + (re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_") or "movement")
        with self.lock:
            custom = [m for m in self._load() if m["id"] != slug]
            if len(custom) >= 200:
                raise HandError("Too many saved movements (200).")
            custom.append({"id": slug, "label": label, "steps": steps, "note": str(note)[:200]})
            self.store.write_text(json.dumps([{k: m[k] for k in ("id", "label", "steps", "note")} for m in custom], indent=1),
                                  encoding="utf-8")
            self.event(f"Saved movement \"{label}\" ({len(steps)} steps).")
            return {"id": slug}

    def delete_movement(self, movement_id):
        with self.lock:
            custom = self._load()
            kept = [m for m in custom if m["id"] != movement_id]
            if len(kept) == len(custom):
                raise HandError("No such custom movement.")
            self.store.write_text(json.dumps([{k: m[k] for k in ("id", "label", "steps", "note")} for m in kept], indent=1),
                                  encoding="utf-8")
            self.event("Deleted a custom movement.")
            return {"ok": True}

    def play(self, owner, generation, movement_id=None, steps=None, loop=False, label=None):
        with self.lock:
            self._authorize(owner, generation)
            if movement_id is not None:
                found = BY_ID.get(movement_id) or next((m for m in self._load() if m["id"] == movement_id), None)
                if found is None:
                    raise HandError("Unknown movement.")
                steps, label = found["steps"], found["label"]
            try:
                steps = check_movement(steps)
            except ValueError as exc:
                raise HandError(str(exc)) from None
            self._stop_player()
            stop = threading.Event()
            self.player = {"label": label or "Custom movement", "steps": steps, "index": 0, "loop": bool(loop), "stop": stop}
            threading.Thread(target=self._play, args=(self.player,), name="hand-player", daemon=True).start()
            self.event(f"Playing \"{self.player['label']}\" ({len(steps)} steps{', looping' if loop else ''}).")
            return {"ok": True}

    def _stop_player(self):
        if self.player:
            self.player["stop"].set()
            self.event(f"Stopped \"{self.player['label']}\" at step {self.player['index'] + 1}.")
            self.player = None

    def _play(self, player):
        stop = player["stop"]
        speed, force = list(self.speed), list(self.force)  # steps without values keep the previous step's
        try:
            while not stop.is_set():
                for index, item in enumerate(player["steps"]):
                    if stop.is_set():
                        return
                    with self.lock:
                        if self.player is not player:
                            return
                        player["index"] = index
                        speed, force = item["speed"] or speed, item["force"] or force
                        self._write("SPEED_SET", speed)
                        self._write("FORCE_SET", force)
                        self._write("ANGLE_SET", item["angles"])
                    self._wait_arrival(item, stop)
                    if stop.wait(item["hold"]):
                        return
                if not player["loop"]:
                    break
        except HandError as exc:
            self.event(f"Movement stopped: {exc}", "error")
        with self.lock:
            if self.player is player:
                self.player = None
                self.event(f"Finished \"{player['label']}\".")

    def _wait_arrival(self, item, stop):
        moving = [d for d, v in enumerate(item["angles"]) if v != KEEP]
        end = time.monotonic() + item["timeout"]
        stop.wait(0.15)  # let the hand start moving and the poll catch up
        while not stop.is_set() and time.monotonic() < end:
            state = self.state
            angles, status = state.get("angle_act"), state.get("status")
            if angles and status and all(abs(angles[d] - item["angles"][d]) <= ARRIVED or status[d] == 3 for d in moving):
                return
            stop.wait(0.05)

    # ------------------------------------------------------------------ camera streaming
    def start_stream(self, owner, generation, live_ok=False, source=None, countdown=0.0, end_gesture=False,
                     freeze_on_gesture=False, deadband=STREAM_DEADBAND):
        """Begin following the camera tracker. Lasts while stream_beat() keeps being called.

        source None follows the tracker's chosen hand (the Dexterous hand page); "left" / "right"
        follows that hand of the person (the Robot + hands page drives both robot hands at once).
        countdown: seconds before the first write. end_gesture: both hands in a peace sign for a
        second ends streaming; while it is being held nothing is written. freeze_on_gesture: never
        write while both hands show the end gesture (the Robot + hands page ends control itself)."""
        if source not in (None, "left", "right"):
            raise HandError("The tracked hand must be left or right.")
        if type(countdown) not in (int, float) or not 0 <= countdown <= 10:
            raise HandError("The countdown must be 0 to 10 seconds.")
        if type(deadband) not in (int, float) or not 0 <= deadband <= 200:
            raise HandError("The hand interval must be 0 to 200.")
        with self.lock:
            self._authorize(owner, generation)
            if self.target != "sim" and live_ok is not True:
                raise HandError("Streaming the camera to a live hand needs your confirmation.")
            self._stop_player()
            if self.stream is None:
                now = self.clock()
                self.stream = {"deadline": now + STREAM_LEASE + countdown, "writes": 0, "last": None, "last_write": 0.0,
                               "state": "starting", "started": now, "stop": threading.Event(), "source": source,
                               "starts_at": now + countdown, "gesture": EndGesture(self.clock) if end_gesture else None,
                               "paused": False, "freeze": bool(freeze_on_gesture), "deadband": float(deadband)}
                self.stream_last = None
                threading.Thread(target=self._stream_loop, args=(self.stream,), name="hand-stream", daemon=True).start()
                self.event("Camera streaming started" + (" to the LIVE hand." if self.target != "sim" else " to the simulator."))
            else:
                self.stream["deadline"] = self.clock() + STREAM_LEASE
            return {"ok": True}

    def stream_beat(self, owner, generation):
        with self.lock:
            self._authorize(owner, generation)
            if self.stream is None:
                raise HandError("Streaming is not running.")
            self.stream["deadline"] = self.clock() + STREAM_LEASE
            return self._stream_view()

    def stop_stream(self, owner=None, generation=None, reason="Camera streaming stopped; the hand holds its last target"):
        with self.lock:
            self._end_stream(reason)
            return {"ok": True}

    def set_stream_deadband(self, deadband):
        """Change the running stream's interval: a DOF must change by more than this (0..1000 units) to be written."""
        with self.lock:
            if self.stream is not None:
                self.stream["deadband"] = float(min(max(deadband, 0), 200))

    def pause_stream(self, paused):
        """Hold the hand where it is without ending the stream (the Robot + hands page, during the end gesture)."""
        with self.lock:
            if self.stream is not None:
                self.stream["paused"] = bool(paused)

    def _end_stream(self, reason):
        if self.stream is not None:
            self.stream["stop"].set()
            writes = self.stream["writes"]
            self.stream_last = {"reason": reason, "writes": writes, "seconds": round(self.clock() - self.stream["started"], 1)}
            self.stream = None
            if reason:
                self.event(f"{reason} ({writes} poses sent).")

    def _stream_view(self):
        s = self.stream
        if s is None:
            return None
        now, gesture = self.clock(), s.get("gesture")
        return {"state": s["state"], "writes": s["writes"], "values": s["last"], "seconds": round(now - s["started"], 1),
                "countdown": round(max(0.0, s["starts_at"] - now), 1),
                "ending": round(gesture.held, 1) if gesture and gesture.holding else 0.0}

    def _stream_loop(self, stream):
        stop = stream["stop"]
        while not stop.wait(STREAM_PERIOD):
            with self.lock:
                if self.stream is not stream:
                    return
                if self.clock() > stream["deadline"]:
                    self._end_stream("Camera control lost the browser")
                    return
            if self.clock() < stream["starts_at"]:
                stream["state"] = "countdown"
                continue
            try:
                status = self.tracker()
            except (OSError, ValueError):
                stream["state"] = "tracker not running"
                continue
            gesture = stream.get("gesture")
            if gesture is not None:
                gesture.update(status)
                if gesture.done:
                    with self.lock:
                        if self.stream is stream:
                            self._end_stream("End gesture: camera control ended, the hand holds its last target")
                    return
                if gesture.holding:
                    stream["state"] = "ending: keep both peace signs"
                    continue
            if stream.get("paused") or (stream.get("freeze") and both_hands_peace(status)):
                stream["state"] = "paused"
                continue
            source = stream.get("source")
            tracking = ((status.get("hands") or {}).get(source) if source else status.get("tracking")) or {}
            values = tracking.get("values")
            age = time.time() - float(tracking.get("time", 0))
            if not tracking.get("detected"):
                stream["state"] = "no hand in view: holding"
                continue
            if values is None:
                stream["state"] = "no keypoints (MANO missing?)"
                continue
            if age > STREAM_MAX_AGE or tracking.get("confidence", 0) < STREAM_MIN_CONFIDENCE:
                stream["state"] = "tracking stale or unsure: holding"
                continue
            stream["state"] = "streaming"
            now = self.clock()
            last = stream["last"]
            if last is not None and max(abs(a - b) for a, b in zip(values, last)) <= stream.get("deadband", STREAM_DEADBAND):
                # Within the interval: the hand stays where it is (re-sent now and then, never nudged).
                if now - stream["last_write"] < STREAM_REFRESH:
                    continue
                values = last
            with self.lock:
                if self.stream is not stream:
                    return
                try:
                    self._write("ANGLE_SET", [int(v) for v in values])
                except (HandError, ValueError) as exc:
                    self._end_stream(f"Camera streaming stopped: {exc}")
                    return
                stream["last"], stream["last_write"], stream["writes"] = list(values), now, stream["writes"] + 1

    # ------------------------------------------------------------------ status
    def snapshot(self):
        with self.lock:
            state = dict(self.state)
            if state.get("error"):
                state["error_text"] = [H.errors_text(code) for code in state["error"]]
            if state.get("status"):
                state["status_text"] = [H.STATUS_TEXT.get(code, str(code)) for code in state["status"]]
            tactile = {name: {"max": max(values) if values else 0, "values": values} for name, values in self.tactile.items()}
            player = None if not self.player else {"label": self.player["label"], "index": self.player["index"],
                                                   "steps": len(self.player["steps"]), "loop": self.player["loop"]}
            return {"connected": self.connected, "target": self.target, "address": self.address, "port": self.port,
                    "owner": self.owner, "state": state, "tactile": tactile, "tactile_ok": self.tactile_ok,
                    "speed": self.speed, "force": self.force, "player": player, "allow_robot": self.allow_robot,
                    "stream": self._stream_view(), "stream_last": self.stream_last,
                    "events": list(self.events)[:20]}

    @staticmethod
    def config():
        return {"dofs": list(H.DOF_LABELS), "angle_degrees": [list(r) for r in H.ANGLE_DEGREES],
                "ranges": {name: [g.low, g.high] for name, g in H.GROUPS.items()},
                "targets": {key: {"label": label, "address": address} for key, (label, address) in TARGETS.items()},
                "port": H.PORT, "tactile": [[n, r, c] for n, _, r, c in H.TACTILE], "error_bits": list(H.ERROR_BITS),
                "arrived": ARRIVED}
