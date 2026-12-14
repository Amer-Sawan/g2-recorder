"""External control-plane transports.

A ControlTransport is the seam between the recorder's control/api dora node and
whatever drives it from outside the dataflow. The node polls inbound commands and
publishes outbound status; the transport owns the wire (HTTP+WebSocket, or a FIFO).
"""

from __future__ import annotations

from recorder.config import load_config
from recorder.models import RecordingConfig
from recorder.transport.base import ControlTransport


def make_control_transport(cfg: RecordingConfig | None = None) -> ControlTransport:
    """Build the configured control transport (default HTTP; FIFO as a fallback)."""
    cfg = cfg or load_config()
    if cfg.control_transport == "fifo":
        from recorder.transport.fifo import FifoControlTransport

        return FifoControlTransport(cfg.control_fifo)

    from recorder.transport.http import HttpControlTransport

    return HttpControlTransport(host=cfg.api_host, port=cfg.api_port, storage_root=cfg.storage_root)


__all__ = ["ControlTransport", "make_control_transport"]
