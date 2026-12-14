"""The ControlTransport protocol shared by every external control transport."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from recorder.control import ControlCommand
from recorder.models import RecordingStatus


@runtime_checkable
class ControlTransport(Protocol):
    """Decouples the control/api node from the wire.

    The node calls `start` once, then on each tick drains `poll_commands` and
    forwards them onto the dora bus, and calls `publish_status` whenever the writer
    reports new status. `close` releases resources on shutdown. Implementations must
    be safe to call `poll_commands`/`publish_status` from the dora event-loop thread.
    """

    def start(self) -> None:
        """Begin accepting external traffic (e.g. bind the HTTP server)."""
        ...

    def poll_commands(self) -> list[ControlCommand]:
        """Return any commands received since the last poll (non-blocking)."""
        ...

    def publish_status(self, status: RecordingStatus) -> None:
        """Publish the latest recorder status to external consumers."""
        ...

    def close(self) -> None:
        """Release resources and stop accepting traffic."""
        ...
