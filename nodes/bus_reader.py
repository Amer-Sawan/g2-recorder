"""dora node: publish joint state and action onto the bus.

Driven by a `tick` timer input. On each tick it reads the latest state and action
from the joint reader and emits them as Arrow (struct<ts_ns, joints>).
"""

from __future__ import annotations

from dora import Node

from recorder.arrow_codec import encode_joint, encode_wrench
from recorder.factory import make_joint_reader, use_mock
from recorder.readers.gdk_bus import WRENCH_TOPIC


def main() -> None:
    reader = make_joint_reader()
    node = Node()
    print(f"[bus_reader] started (mock={use_mock()})", flush=True)

    self_checked = False
    # Announced once, on the first wrench: a topic that never publishes is
    # indistinguishable in the data from a still arm without this line, and the
    # operator is the only one who can go check the bus.
    wrench_reported = False
    for event in node:
        if event["type"] != "INPUT" or event["id"] != "tick":
            continue

        state = reader.read_state()
        action = reader.read_action()
        if state is not None:
            node.send_output("state", encode_joint(state))
        if action is not None:
            node.send_output("action", encode_joint(action))
        wrench = reader.read_wrench()
        if wrench is not None:
            node.send_output("wrench", encode_wrench(wrench))
            if not wrench_reported:
                wrench_reported = True
                print(
                    f"[bus_reader] {WRENCH_TOPIC} live: mode={wrench.mode} "
                    f"left_valid={wrench.left_valid} right_valid={wrench.right_valid}",
                    flush=True,
                )

        if not self_checked and hasattr(reader, "self_check") and state and action:
            print(f"[bus_reader] state/action agree: {reader.self_check()}", flush=True)
            self_checked = True

    reader.close()


if __name__ == "__main__":
    main()
