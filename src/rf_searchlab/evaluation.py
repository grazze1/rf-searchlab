"""Independent timing audit and read-only replay: never calls a policy or world."""

from math import hypot, isclose, isfinite

from rf_searchlab.core.domain import ProtocolError
from rf_searchlab.core.protocol import loads
from rf_searchlab.storage import read_json, run_path


class _Ledger:
    """Advance only after validation, so a bad line cannot change the valid prefix."""

    def __init__(self):
        self.pos = (0.0, 0.0)
        self.channel = 1
        self.seen = set()
        self.costs = dict(movement_s=0.0, measurement_s=0.0, switch_s=0.0, optical_s=0.0, clear_s=0.0)

    def apply(self, event):
        i = len(self.seen)
        if type(event["sequence"]) is not int or event["sequence"] != i:
            raise ValueError("Non-contiguous event sequence")
        rid = event["request_id"]
        if not isinstance(rid, str) or not rid or rid in self.seen:
            raise ValueError("Invalid or repeated applied request")
        action, response = event["action"], event["response"]
        if type(response["accepted"]) is not bool:
            raise ValueError("Invalid acceptance flag")
        if not response["accepted"]:
            self.seen.add(rid)
            return
        costs = self.costs.copy()
        pos, channel = self.pos, self.channel
        path = action["path"]
        if path in ("/measure", "/clear"):
            point = action["position"]
            pos = (point["x_m"], point["y_m"])
            costs["movement_s"] += hypot(pos[0] - self.pos[0], pos[1] - self.pos[1]) / 5
            if path == "/measure":
                costs["measurement_s"] += 5
                costs["switch_s"] += action["channel"] != channel
                channel = action["channel"]
            else:
                costs["optical_s"] += 3
                costs["clear_s"] += 2 * (response["result"] == "success")
        elif path not in ("/enter", "/exit"):
            raise ValueError("Unknown action")
        total = sum(costs.values())
        reported = response["virtual_time_s"]
        if (
            type(reported) not in (int, float)
            or not isfinite(total)
            or not isclose(total, reported, rel_tol=0, abs_tol=(i + 1) * 0.5001e-6 + 1e-8)
        ):
            raise ValueError(f"Timing mismatch at event {i}")
        self.costs, self.pos, self.channel = costs, pos, channel
        self.seen.add(rid)

    def summary(self):
        return dict(
            **self.costs,
            total_s=sum(self.costs.values()),
            movement_m=self.costs["movement_s"] * 5,
            actions=len(self.seen),
        )


def ledger(events):
    audit = _Ledger()
    for event in events:
        audit.apply(event)
    return audit.summary()


def replay(run_id, *, include_events=True):
    p = run_path(run_id)
    events = []
    errors = []
    audit = _Ledger()
    last_path = None
    with (p / "events.jsonl").open("rb") as file:
        for line in iter(lambda: file.readline(4_000_001), b""):
            try:
                if len(line) > 4_000_000 or not line.endswith(b"\n"):
                    raise ValueError("Oversized or incomplete event")
                event = loads(line)
                if last_path == "/exit":
                    raise ValueError("Unexpected event after exit")
                audit.apply(event)
                if event["response"]["accepted"]:
                    last_path = event["action"]["path"]
                if include_events:
                    events.append(event)
            except (ProtocolError, ValueError, KeyError, TypeError, OverflowError, RecursionError) as exc:
                errors.append(str(exc))
                break
    manifest = read_json(p / "manifest.json")
    status = manifest["status"]
    if status == "completed" and last_path != "/exit" and not errors:
        errors.append("Completed run lacks an accepted exit")
    if errors or status not in ("completed", "failed", "cancelled"):
        status = "partial"
    return {
        "schema_version": 1,
        "run_id": run_id,
        "status": status,
        "events": events,
        "ledger": audit.summary(),
        "errors": errors,
    }
