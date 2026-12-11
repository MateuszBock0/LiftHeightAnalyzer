"""Direction-neutral review; explicit candidate acceptance only."""
from ReviewFront_v2 import review


def integrate(rows, decisions=None, reference=60):
    decisions = decisions or {}
    out = review(rows)
    for row in out:
        frame = row["frame"]
        original_y = row["original_y"]
        flagged = row["review_status"] == "REVIEW_JUMP"
        row["final_y"] = None if flagged else original_y
        row["final_status"] = ("HOLD_REVIEW" if flagged else
                               "HOLD" if original_y is None else "CANDIDATE")
        if frame in decisions:
            if frame == 0:
                if decisions[frame] is not None:
                    raise ValueError("Frame 0 cannot be assigned a physical zero")
                row["final_y"] = None
                row["final_status"] = "HOLD_USER"
            else:
                if not flagged:
                    raise ValueError(f"Frame {frame} is not flagged for review")
                chosen = decisions[frame]
                if chosen is None:
                    row["final_y"] = None
                    row["final_status"] = "HOLD_USER"
                else:
                    if not any(float(value) == float(chosen)
                               for value, score in row.get("candidates", [])):
                        raise ValueError(f"Not an image candidate at frame {frame}")
                    row["final_y"] = float(chosen)
                    row["final_status"] = "REVIEW_ACCEPTED"
        row["final_image_y"] = (None if row["final_y"] is None else
                                row["final_y"] + float(row.get("dy") or 0.0))
    ref_y = next((row["final_y"] for row in out
                  if row["frame"] == reference), None)
    for row in out:
        row["relative_px"] = (None if ref_y is None or row["final_y"] is None
                              else ref_y - row["final_y"])
    return out
