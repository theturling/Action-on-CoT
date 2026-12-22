"""Causal G1 language targets. Never append a target to its own decision input."""

import json
import re
from functools import lru_cache
from operator import index
from pathlib import Path

import numpy as np

from .v3_tasks import REVIEWED, Focus, target_clause

VERSION = "g1-phases-1"
INDEX = np.dtype(
    [
        ("hash", "S64"),
        ("offset", "<u4"),
        ("count", "<u4"),
        ("frames", "<u4"),
        ("fps", "u1"),
    ]
)
LABEL = np.dtype([("tick", "<u4"), ("base", "u1"), ("arm", "u1"), ("hand", "u1")])


def lexicon():
    directions = ("forward", "backward", "left", "right")
    base = (
        [""]
        + [
            f"{verb} {d}"
            for verb in ("shift", "step", "start moving")
            for d in directions
        ]
        + [
            "rise",
            "lower my body",
            "turn left",
            "turn right",
            "slow down",
            "twist my waist left",
            "twist my waist right",
            "lean forward",
            "tilt my torso back",
            "adjust my legs",
        ]
    )
    arm = [""]
    for w in ("my left wrist", "my right wrist", "both wrists"):
        arm.extend(
            [
                f"move {w} forward",
                f"draw {w} back",
                f"move {w} to my left",
                f"move {w} to my right",
                f"raise {w}",
                f"lower {w}",
                f"rotate {w}",
            ]
        )
    arm.extend(["bring my wrists together", "move my wrists apart"])
    hand = [""]
    for h in ("my left fingers", "my right fingers", "both hands"):
        hand.extend([f"open {h}", f"close {h}"])
    hand.extend(
        ["open my left hand and close my right", "close my left hand and open my right"]
    )
    return {
        "targets": REVIEWED,
        "base": base,
        "arm": arm,
        "hand": hand,
        "go": [
            "I intend to begin the movement.",
            "I'll proceed as requested.",
            "My goal is to move now.",
        ],
        "wait": [
            "I intend to hold position.",
            "I'll wait here.",
            "My goal is to stay still.",
        ],
        "go_ongoing": [
            "I intend to keep moving.",
            "My aim is to continue the movement.",
            "I'll keep going.",
        ],
        "wait_ongoing": [
            "I intend to keep waiting.",
            "I'll continue to hold position.",
            "My aim is to remain still.",
        ],
        "quiet": [
            "My base and wrists are nearly still.",
            "I have little base or wrist motion.",
            "My wrists and base are moving very little.",
        ],
        "early": [
            "I need more motion history.",
            "I have only a short motion history.",
            "It is too early to tell how I am moving.",
        ],
    }


# These are possible subgoals from the original instruction, never object
# detections, contact labels, or an estimate of which element of a list is next.
_TASKS = (
    ("laundry", "laundry washing washer clothes clothing garment garments"),
    ("dishwashing", "dishwasher dishes dishwashing"),
    ("bed", "bed bedsheet sheets pillows pillow quilt bedding"),
    ("cleanup", "trash waste garbage bin rubbish litter"),
    ("cleaning", "wipe wipes wiping clean cleaning"),
    ("footwear", "slippers shoes footwear"),
    ("produce", "vegetable vegetables fruit fruits apple apples produce"),
    ("cushion", "cushions cushion"),
    ("filing", "folder folders documents"),
    ("toy", "toy toys"),
    ("packing", "parcel parcels package packages packing pack"),
    ("drink", "drink drinks beverage beverages"),
    ("towel", "towel towels"),
    ("snack", "snack snacks"),
    ("conveyor", "conveyor"),
    ("tissue", "tissue tissues"),
    ("restocking", "restock restocking"),
    ("kitchen", "cups cup plates plate bowls bowl kitchen"),
    ("office", "computer desk workstation office"),
    ("storage", "shelf shelves cabinet rack"),
)


@lru_cache(maxsize=16384)
def _prompt(task):
    words = frozenset(re.findall("[a-z]+", task.lower()))
    topic = next(
        (name for name, tokens in _TASKS if words.intersection(tokens.split())), ""
    )
    topic = {
        "social greeting sequence": "greeting",
        "extended social sequence": "greeting",
        "perform a dance sequence": "dance",
        "perform an extended dance sequence": "dance",
        "patrol the area": "patrol",
        "extended patrol route": "patrol",
        "combat drill": "combat",
        "extended combat drill": "combat",
        "warmup routine": "warmup",
        "full warmup routine": "warmup",
    }.get(task.partition(":")[0], topic)
    return words, topic


def possible_goal(task, base, arm, hand):
    """Return a tentative purpose only when the motion and prompt both support it."""
    words, topic = _prompt(task)
    if hand in (2, 4, 6) and words.intersection(
        (
            "grab",
            "hold",
            "grasp",
            "pickup",
            "pick",
            "fetch",
            "take",
            "collect",
            "gather",
        )
    ):
        return "grasp", "hand"
    if hand in (1, 3, 5) and words.intersection(
        ("put", "place", "discard", "drop", "release", "arrange", "set")
    ):
        return "release", "hand"
    if arm == 22 and "clap" in words:
        return "clap", "arm"
    if arm == 23 and words.intersection(("tpose", "stretch")):
        return "stretch", "arm"
    if arm in (1, 8, 15):
        if "push" in words:
            return "push", "arm"
        if words.intersection(
            (
                "reach",
                "place",
                "pick",
                "take",
                "fetch",
                "grab",
                "put",
                "pickup",
                "collect",
            )
        ):
            return "reach", "arm"
    if arm in (2, 9, 16) and "pull" in words:
        return "pull", "arm"
    if arm in (5, 12, 19) and words.intersection(
        ("raise", "lift", "pickup", "pick", "hang")
    ):
        return "lift", "arm"
    if arm in (3, 4, 10, 11, 17, 18):
        if words.intersection(("wipe", "wiping")):
            return "wipe", "arm"
        if "wave" in words:
            return "wave", "arm"
    if base in (14, 20):
        if "bow" in words and base == 20:
            return "bow", "base"
        if words.intersection(("crouch", "squats")) and base == 14:
            return "crouch", "base"
        if words.intersection(("pick", "pickup", "take", "lift", "bend")):
            return "reach low", "base"
    if base in (7, 8, 11, 12) and "sidestep" in words:
        return "sidestep", "base"
    if base in (15, 16, 18, 19) and words.intersection(("turn", "twist")):
        return "turn", "base"
    if (
        base in (1, 5, 9)
        and topic
        and words.intersection(("walk", "approach", "move", "carry", "go"))
    ):
        return "reposition", "base"
    return ("", "")


def render(words, task, base, arm, hand, variant=0):
    """Uncertain purposes require a matching prompt word and physical evidence."""
    if not (base or arm or hand):
        return words["quiet"][variant], "", "kinematic"
    actions = {
        k: words[k][v] for k, v in (("base", base), ("arm", arm), ("hand", hand)) if v
    }
    if variant == 0 and (spec := words.get("targets", {}).get(task)):
        specific = target_clause(Focus(*spec), base, arm, hand)
        if specific is not None:
            return specific
    goal, signal = possible_goal(task, base, arm, hand)
    if goal:
        modal = ("possibly", "perhaps", "maybe")[variant]
        return f"I {actions[signal]}, {modal} to {goal}.", goal, "tentative_goal"
    phrase = list(actions.values())[-1]
    _, topic = _prompt(task)
    if topic and hand not in (7, 8):
        return (
            (
                f"For the {topic} task I {phrase}.",
                f"I {phrase} during the {topic} task.",
                f"In the {topic} task I {phrase}.",
            )[variant],
            topic,
            "task_context",
        )
    if not hand and len(actions) == 2:
        phrase = " and ".join(actions.values())
    return (
        (f"I {phrase}.", f"I now {phrase}.", f"Now I {phrase}.")[variant],
        "",
        "kinematic",
    )


class PhaseBook:
    """Load sparse change events with a zero-order hold at the decision frame.

    Frames are local to a v2 span, never original episode frame numbers.
    Counterfactual labels use just the requested intent, with no lookup at all.
    """

    def __init__(self, root):
        root = Path(root)
        self.manifest = json.loads((root / "manifest.json").read_text())
        if self.manifest["version"] != VERSION:
            raise ValueError("unsupported phase format")
        self.words = json.loads((root / "phrases.json").read_text())
        offsets = np.load(root / "offsets.npy", allow_pickle=False)
        self.labels_array = np.load(
            root / "labels.npy", mmap_mode="r", allow_pickle=False
        )
        if offsets.dtype != INDEX or self.labels_array.dtype != LABEL:
            raise ValueError("bad phase tables")
        self.spans = {
            r["hash"].decode(): tuple(
                int(r[k]) for k in ("offset", "count", "frames", "fps")
            )
            for r in offsets
        }
        if (
            len(self.spans) != len(offsets)
            or len(offsets) != self.manifest["spans"]
            or len(self.labels_array) != self.manifest["events"]
        ):
            raise ValueError("missing or duplicated phase data")

    def _span(self, row):
        off, n, frames, hz = self.spans[row["hash"]]
        if (frames, hz) != (row["frames"], row["fps"]):
            raise ValueError("phase/pose clock mismatch")
        return self.labels_array[off : off + n], hz // 10

    def describe(self, row, t, variant=0, kind="natural", *, decision=0):
        variant = index(variant) % 3
        t = index(t)
        if not 0 <= t < row["frames"]:
            raise IndexError("decision outside pose span")
        if kind in ("go", "wait"):
            return {
                "text": self.words[kind if decision == 0 else kind + "_ongoing"][
                    (variant + decision) % 3
                ],
                "stage": kind,
                "goal": kind,
                "evidence": "command",
                "confidence": "intent_only",
                "start_frame": None,
                "observed_frame": None,
            }
        if kind != "natural":
            raise ValueError("unknown decision kind")
        events, stride = self._span(row)
        tick = t // stride
        if tick < 2:
            return {
                "text": self.words["early"][variant],
                "stage": "initial",
                "goal": "",
                "evidence": "short_history",
                "confidence": "insufficient",
                "start_frame": 0,
                "observed_frame": None,
            }
        # Look up the last change on or before t. Future labels, including the
        # end of the current interval, are intentionally not exposed.
        e = events[events["tick"].searchsorted(tick, side="right") - 1]
        b, a, h = (int(e[k]) for k in ("base", "arm", "hand"))
        text, goal, confidence = render(self.words, row["task"], b, a, h, variant)
        stage = (
            "+".join(
                self.words[k][v] for k, v in (("base", b), ("arm", a), ("hand", h)) if v
            )
            or "quiet"
        )
        return {
            "text": text,
            "stage": stage,
            "goal": goal,
            "evidence": "pose+hand" if h else "pose",
            "confidence": confidence,
            "start_frame": int(e["tick"]) * stride,
            "observed_frame": tick * stride,
            "base": b,
            "arm": a,
            "hand": h,
        }

    def text(self, row, t, variant=0, kind="natural", *, decision=0):
        return self.describe(row, t, variant, kind, decision=decision)["text"]

    def labels(self, row, frames, variant=0, kind="natural"):
        return [
            self.text(row, t, variant, kind, decision=i) for i, t in enumerate(frames)
        ]
