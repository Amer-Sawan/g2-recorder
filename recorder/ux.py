"""The recording-control UX: states, colours, keys, messages.

Single source of truth for the operator console (`scripts/teleop_record.py`).

Accessibility: a colour never carries a state on its own — every state pairs
the colour with an icon and a label (≈8 % of male operators have impaired
red/green discrimination, and green/red is exactly our success/failure pair).
"""

from __future__ import annotations

from dataclasses import dataclass

RESET = "\033[0m"


@dataclass(frozen=True)
class StateSpec:
    """One operator-visible state: colour (both encodings), icon, key policy."""

    label: str
    color_hex: str  # for the web frontend
    color_ansi: str  # the exact escape the TUI prints
    icon: str
    keys_locked: bool = False  # a locked state drops every keypress (none today)
    spinner: bool = False  # show liveness animation (no % from the server)


# ── states ─────────────────────────────────────────────────────────────────────
# recording/saving/ready/error/idle drive the episode loop.
#
# SAVING is an overlay: the episode encodes on a background thread
# and the recorder accepts the next start meanwhile (`recording` and `saving`
# can both be true — derive the UI state from `recording` FIRST). Only keys that
# act on the episode being recorded stay out of it (stop/discard/set_phase).

STATES: dict[str, StateSpec] = {
    "recording": StateSpec(
        label="RECORDING", color_hex="#af5fff", color_ansi="\033[1;38;5;135m", icon="●"
    ),
    "saving": StateSpec(
        label="SAVING",
        color_hex="#ff8700",
        color_ansi="\033[1;38;5;208m",
        icon="💾",
        spinner=True,
    ),
    "ready": StateSpec(label="READY", color_hex="#5fff00", color_ansi="\033[1;38;5;82m", icon="✔"),
    "error": StateSpec(label="ERROR", color_hex="#ff5f5f", color_ansi="\033[1;38;5;203m", icon="!"),
    "idle": StateSpec(label="idle", color_hex="#6b7280", color_ansi="\033[2m", icon="○"),
}

# Convenience ANSI aliases (the TUI's historical names). Same escapes as STATES.
PURPLE = STATES["recording"].color_ansi
ORANGE = STATES["saving"].color_ansi
GREEN = STATES["ready"].color_ansi
RED = STATES["error"].color_ansi
DIM = STATES["idle"].color_ansi


# ── keys ───────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class KeySpec:
    """One keyboard shortcut: what it does, where it's allowed, what it says."""

    key: str  # single character; " " = space
    action: str
    label: str
    allowed_in: tuple[str, ...]  # UX states in which the key acts
    endpoint: str | None = None  # control-API endpoint it drives (None = local)
    on_success: str | None = None  # banner on success (may contain {placeholders})
    on_wrong_state: str | None = None  # banner when pressed in a disallowed state
    prompt: bool = False  # opens a text prompt (frontends must suspend shortcuts)


KEYS: tuple[KeySpec, ...] = (
    KeySpec(
        key="s",
        action="start",
        label="start a new episode",
        allowed_in=("idle", "saving"),
        endpoint="POST /api/v1/recordings/start",
        on_success="● RECORDING — teleop now   ([space] = save, [d] = discard)",
        on_wrong_state="! already recording — press [space] to save first",
    ),
    KeySpec(
        key=" ",
        action="stop_save",
        label="stop & SAVE the current episode",
        allowed_in=("recording",),
        endpoint="POST /api/v1/recordings/stop",
        on_success="💾 saving episode in the background — [s] starts the next one",
        on_wrong_state="! not recording — press [s] to start",
    ),
    KeySpec(
        key="d",
        action="discard",
        label="discard the current episode (no save)",
        allowed_in=("recording",),
        endpoint="POST /api/v1/recordings/discard",
        on_success="✗ discarded current episode",
        on_wrong_state="! not recording — nothing to discard",
    ),
    KeySpec(
        key="p",
        action="set_phase",
        label="set/annotate the current phase",
        allowed_in=("recording",),
        endpoint="POST /api/v1/recordings/set-phase",
        on_success="phase set: {phase}",
        on_wrong_state="! set a phase while recording an episode",
        prompt=True,
    ),
    KeySpec(
        key="f",
        action="finalize",
        label="finalize the whole dataset",
        allowed_in=("idle", "recording", "saving"),
        endpoint="POST /api/v1/recordings/finalize",
        on_success="✔ dataset finalized",
        prompt=True,  # confirmation prompt (and save/discard first when recording)
    ),
    KeySpec(
        key="i",
        action="status",
        label="full status snapshot",
        allowed_in=("idle", "recording", "saving"),
        endpoint="GET /api/v1/status",
    ),
    KeySpec(
        key="t",
        action="set_task",
        label="change task id / description",
        allowed_in=("idle", "saving"),
        on_wrong_state="! change the task while idle (save/discard first)",
        prompt=True,
    ),
    KeySpec(
        key="o",
        action="set_operator",
        label="change the operator name",
        allowed_in=("idle", "saving"),
        endpoint="POST /api/v1/operator",
        on_wrong_state="! change the operator while idle (save/discard first)",
        prompt=True,
    ),
    KeySpec(
        key="c",
        action="capture_pose",
        label="capture the current joint state as the training pose",
        allowed_in=("idle", "saving"),
        endpoint="POST /api/v1/training-pose/capture",
        on_wrong_state="! capture the pose while idle (save/discard first)",
        prompt=True,
    ),
    KeySpec(
        key="h",
        action="help",
        label="show help",
        allowed_in=("idle", "recording", "saving"),
    ),
    KeySpec(
        key="?",
        action="help",
        label="show help",
        allowed_in=("idle", "recording", "saving"),
    ),
    KeySpec(
        key="q",
        action="quit",
        label="quit — asks before finalizing an open dataset",
        allowed_in=("idle", "recording", "saving"),
        endpoint="POST /api/v1/recordings/finalize",
        on_success="✔ dataset finalized — bye",
        prompt=True,
    ),
)


# ── messages & prompts (verbatim strings both frontends must show) ────────────

MESSAGES: dict[str, str] = {
    "saving_live": "💾 SAVING {pending} episode(s) in background… {spinner}  "
    "{elapsed:4.0f}s  — [s] starts the next one meanwhile",
    "saved_ready": "✔ episode {episode} saved in {seconds:.0f}s — READY   "
    "(press [s] for the next one)",
    # The save of a previous episode landed while another one records/idles.
    "saved_background": "✔ episode {episode} saved in background ({seconds:.0f}s)",
    "recording_live": "● REC  ep {episode}  frames {frames:>6}  {seconds:>6.1f}s  "
    "dropped {dropped}",
    # Shown INSTEAD of recording_live (in red) when recording but no frame has
    # been written yet and the sampler names a blocker — a dead camera records
    # nothing while looking exactly like a normal take otherwise (2026-08-18).
    "recording_stalled_live": "● REC  ep {episode}  ⚠ 0 frames recorded — "
    "{reason}  ({warmup} ticks dropped)",
    # Shown after a stop that saved nothing (status.last_error): the episode the
    # operator just performed is GONE — say so loudly, with the recorded reason.
    "stop_nothing_saved": "✗ NOTHING SAVED — {reason}",
    "lost_connection": "! lost connection to recorder",
    "external_stop": "episode ended elsewhere (e.g. recorder_ctl) — now IDLE",
    "still_recording_prompt": "an episode is STILL RECORDING. "
    "[s]ave it, [d]iscard it, or [c]ancel ({then})? ",
}

PROMPTS: dict[str, str] = {
    "phase": "phase> ",
    "confirm_finalize": "finalize & close the whole dataset? [y/N] ",
    "operator": "operator name (stamped into every episode)> ",
    "task_id": "task id [{current}]> ",
    "task_description": "task description [{current}]> ",
    "pose_id": "pose id [training_pose]> ",
    "pose_note": "note (optional)> ",
}


def key_for(action: str) -> KeySpec:
    """Lookup by action name (raises loudly on a typo — used by the TUI)."""
    for spec in KEYS:
        if spec.action == action:
            return spec
    raise KeyError(f"no key bound to action {action!r}")
