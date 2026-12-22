"""Within-episode paired early command changes on captured sensor histories."""

import json

import numpy as np

from scripts.startup.cases import PLAN, episodes
from scripts.startup.score import OUT, interval


def main():
    rows = json.loads((OUT / "trigger.json").read_text())
    ops = sorted({x["op"] for x in rows})
    ix = {(x["ep"], x["time_ms"], x["op"]): x for x in rows}
    assert len(ix) == len(rows) == 16 * 3 * 8
    result = {}
    for task in ["all", "wbt", "box"]:
        ids = [
            e for e in episodes("test") if task == "all" or PLAN[e]["source"] == task
        ]
        for ms in (200, 400, 600):

            def get(op, field="forward_cm", ids=ids, ms=ms):
                return np.array([ix[e, ms, op][field] for e in ids])

            ref = get("rerun")
            label = get("rerun", "label_cm")
            res = {
                "n": len(ids),
                "max_abs_repeat_cm": float(
                    np.max(np.abs(ref - get("rerun", "original_cm")))
                ),
                "label": interval(label),
                "interventions": {},
            }
            for op in ops:
                x = get(op)
                np.testing.assert_array_equal(label, get(op, "label_cm"))
                res["interventions"][op] = {
                    "forward_cm": interval(x),
                    "delta_cm": interval(x - ref),
                    "above5": int(sum(x >= 5)),
                    "min_gate": float(get(op, "gate").min()),
                }
            result[f"{task}_{ms}"] = res
            print(
                task,
                ms,
                "demo",
                round(res["label"][0], 3),
                "repeat",
                round(res["max_abs_repeat_cm"], 4),
                {
                    op: round(v["forward_cm"][0], 2)
                    for op, v in res["interventions"].items()
                },
            )
    (OUT / "triggers_summary.json").write_text(
        json.dumps(result, allow_nan=False, indent=1)
    )


if __name__ == "__main__":
    main()
