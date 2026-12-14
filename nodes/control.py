"""dora node: bridge the external control transport to the dora bus.

Owns a ControlTransport (HTTP+WebSocket by default, FIFO as a fallback). On each
tick it drains inbound commands and forwards them as `control` outputs to the
writer; status received back from the writer is published to the transport (the
WebSocket stream / request responses).

    G2_REC__CONTROL_TRANSPORT=http  G2_REC__API_PORT=8077     # default
    G2_REC__CONTROL_TRANSPORT=fifo  G2_REC__CONTROL_FIFO=...  # local fallback
"""

from __future__ import annotations

from dora import Node

from recorder.config import load_config
from recorder.control import encode_command
from recorder.models import RecordingStatus
from recorder.transport import make_control_transport


def main() -> None:
    cfg = load_config()
    transport = make_control_transport(cfg)
    transport.start()
    node = Node()

    try:
        for event in node:
            if event["type"] != "INPUT":
                continue
            if event["id"] == "status":
                transport.publish_status(
                    RecordingStatus.model_validate_json(event["value"][0].as_py())
                )
            elif event["id"] == "tick":
                for cmd in transport.poll_commands():
                    node.send_output("control", encode_command(cmd))
                    print(f"[control] -> {cmd.type}", flush=True)
    finally:
        transport.close()


if __name__ == "__main__":
    main()
