"""Minimal Modbus TCP client for the RH56DFTP (function codes 03, 06, 16), standard library only.

Two firmware quirks reported from real hardware (inspire_rh56dftp driver) are handled:
* the hand echoes a wrong transaction id, so responses are matched by order, not by id;
* every write is answered with an acknowledgement that must be read, or the hand's send buffer
  fills and it stops responding. Requests are therefore strictly one at a time.
A reconnect waits 300 ms after closing, which the same notes found necessary.
"""
import socket
import struct
import threading
import time

EXCEPTIONS = {1: "illegal function", 2: "illegal data address", 3: "illegal data value",
              4: "server device failure", 6: "server device busy"}
MAX_READ, MAX_WRITE = 125, 123


class ModbusError(Exception):
    """The device answered with a Modbus exception: the link itself is fine."""


class ModbusTCP:
    def __init__(self, host, port=6000, unit=1, timeout=0.5):
        self.host, self.port, self.unit, self.timeout = host, port, unit, timeout
        self.sock = None
        self.tid = 0
        self.lock = threading.Lock()
        self.closed_at = 0.0
        self.requests = 0

    def connect(self):
        with self.lock:
            self._connect()

    def _connect(self):
        if self.sock is not None:
            return
        wait = 0.3 - (time.monotonic() - self.closed_at)
        if wait > 0:
            time.sleep(wait)
        self.sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def close(self):
        with self.lock:
            self._close()

    def _close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            finally:
                self.sock = None
                self.closed_at = time.monotonic()

    def _recv(self, size):
        chunks = b""
        while len(chunks) < size:
            chunk = self.sock.recv(size - len(chunks))
            if not chunk:
                raise ConnectionError("The hand closed the connection.")
            chunks += chunk
        return chunks

    def request(self, pdu):
        with self.lock:
            try:
                self._connect()
                self.tid = (self.tid + 1) & 0xFFFF
                self.sock.sendall(struct.pack(">HHHB", self.tid, 0, len(pdu) + 1, self.unit) + pdu)
                _tid, protocol, length, _unit = struct.unpack(">HHHB", self._recv(7))  # tid not checked
                if protocol != 0 or not 2 <= length <= 260:
                    raise ConnectionError(f"Malformed Modbus header (protocol {protocol}, length {length}).")
                response = self._recv(length - 1)
                self.requests += 1
            except (OSError, ConnectionError):
                self._close()
                raise
        if response[0] == pdu[0] | 0x80:
            code = response[1]
            raise ModbusError(f"Modbus exception {code}: {EXCEPTIONS.get(code, 'unknown')}")
        if response[0] != pdu[0]:
            raise ConnectionError(f"Unexpected function code {response[0]} in reply to {pdu[0]}.")
        return response

    def read_holding(self, address, count):
        if not 1 <= count <= MAX_READ:
            raise ValueError(f"Read 1..{MAX_READ} registers at a time.")
        response = self.request(struct.pack(">BHH", 3, address, count))
        if response[1] != 2 * count or len(response) != 2 + 2 * count:
            raise ConnectionError("Short read from the hand.")
        return list(struct.unpack(f">{count}H", response[2:]))

    def write_register(self, address, value):
        self.request(struct.pack(">BHH", 6, address, value & 0xFFFF))

    def write_registers(self, address, values):
        if not 1 <= len(values) <= MAX_WRITE:
            raise ValueError(f"Write 1..{MAX_WRITE} registers at a time.")
        words = [v & 0xFFFF for v in values]
        self.request(struct.pack(f">BHHB{len(words)}H", 16, address, len(words), 2 * len(words), *words))
