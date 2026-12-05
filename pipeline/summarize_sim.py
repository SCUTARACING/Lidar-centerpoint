#!/usr/bin/env python3
"""汇总每个赛道/变体的采集结果 -> dataset_fsds_at128/summary.json."""
import glob
import json
import os


def main():
    rows = []
    for p in sorted(glob.glob("dataset_fsds_at128/*.summary.json")):
        d = json.load(open(p))
        frames = d.get("frames", [])
        boxes = sum(len(f["boxes"]) for f in frames)
        far35 = sum(1 for f in frames for b in f["boxes"] if b["range"] >= 35)
        far50 = sum(1 for f in frames for b in f["boxes"] if b["range"] >= 50)
        rows.append({"map": d["map"], "poses": d.get("poses"),
                     "frames": len(frames), "boxes": boxes,
                     "boxes_ge35": far35, "boxes_ge50": far50,
                     "avg_boxes": round(boxes / max(len(frames), 1), 1)})
    out = {"maps": len(rows), "frames": sum(r["frames"] for r in rows),
           "boxes": sum(r["boxes"] for r in rows),
           "boxes_ge35": sum(r["boxes_ge35"] for r in rows),
           "boxes_ge50": sum(r["boxes_ge50"] for r in rows),
           "per_map": rows}
    json.dump(out, open("dataset_fsds_at128/summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "per_map"}, indent=1))


if __name__ == "__main__":
    main()
