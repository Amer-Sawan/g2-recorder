"""FIFO control transport — zero-dependency local/dev fallback.

Reads newline-delimited JSON ControlCommands from a named pipe. It is single-host
only and has no return channel (status is logged, not published) — the HTTP
transport is the main interface. Kept for local driving and as
a dependency-free fallback.
"""

from __future__ import annotations

import errno
import os
import time

from recorder.control import ControlCommand
from recorder.models import RecordingStatus


class FifoControlTransport:
    """Polls a named pipe for commands; status is printed, not published."""

    def __init__(self, path: str) -> None:
        self._path = path
        self._fd = -1
        self._buffer = bytearray()

    def start(self) -> None:
        if not os.path.exists(self._path):
            os.mkfifo(self._path, 0o660)
        self._fd = os.open(self._path, os.O_RDONLY | os.O_NONBLOCK)
        print(f"[control] FIFO transport listening on {self._path}", flush=True)

    def poll_commands(self) -> list[ControlCommand]:
        commands = []
        for line in self._read_lines():
            try:
                cmd = ControlCommand.model_validate_json(line.decode())
                if cmd.received_ns is None:  # stamp at transport receipt, like HTTP
                    cmd = cmd.model_copy(update={"received_ns": time.time_ns()})
                commands.append(cmd)
            except Exception as error:  # noqa: BLE001 - a bad command must not kill the node
                print(f"[control] bad command {line!r}: {error}", flush=True)
        return commands

    def publish_status(self, status: RecordingStatus) -> None:
        print(f"[control] status: {status.model_dump_json()}", flush=True)

    def close(self) -> None:
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    def _read_lines(self) -> list[bytes]:
        try:
            data = os.read(self._fd, 65536)
        except OSError as error:
            if error.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                return []
            raise
        if not data:
            return []
        self._buffer.extend(data)
        *complete, remainder = self._buffer.split(b"\n")
        self._buffer.clear()
        self._buffer.extend(remainder)
        return [bytes(line) for line in complete if line.strip()]
