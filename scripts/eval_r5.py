"""R5: can a phone photo become a polymer? (PREREGISTRATION.md)

Usage: GEMINI_API_KEY=... python scripts/eval_r5.py <r5-resin-markings.zip>
Input is the Sozo Field export: photos/ plus labels.csv written by the Science Lead before inference.
Writes eval/r5_results.json and eval/r5_predictions.csv.

Fixed before any photo was collected (committed with this file):
  model  gemini-3.8-flash, temperature 0, JSON schema below
  prompt eval/r5_prompt.txt
  mapping lattice/sozograph_bridge.family_for_marking over data/resin_codes.csv
Claim: the exact resin family on at least 85% of photos the labeller flagged legible.
"""
from __future__ import annotations

import csv
import io
import json
import os
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lattice.sozograph_bridge import family_for_marking, load_resins  # noqa: E402

MODEL = "gemini-3.8-flash"
SCHEMA = {"type": "OBJECT", "properties": {"marking_found": {"type": "BOOLEAN"}, "marking_text": {"type": "STRING"}},
          "required": ["marking_found", "marking_text"]}


def read_export(path: str):
    z = zipfile.ZipFile(path)
    rows = list(csv.DictReader(io.StringIO(z.read("labels.csv").decode("utf-8"))))
    return z, rows


def main(path: str) -> None:
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    prompt = (ROOT / "eval" / "r5_prompt.txt").read_text(encoding="utf-8")
    resins = load_resins()
    z, rows = read_export(path)
    rows = [r for r in rows if r["status"] != "rejected"]
    preds = []
    for r in rows:
        photo = z.read(f"photos/{r['photo_file']}")
        for attempt in range(3):
            try:
                resp = client.models.generate_content(
                    model=MODEL, contents=[prompt, types.Part.from_bytes(data=photo, mime_type="image/jpeg")],
                    config=types.GenerateContentConfig(temperature=0, response_mime_type="application/json",
                                                       response_schema=SCHEMA))
                out = json.loads(resp.text)
                break
            except Exception as exc:  # noqa: BLE001
                if attempt == 2:
                    out = {"marking_found": False, "marking_text": f"ERROR: {type(exc).__name__}"}
                time.sleep(4 * (attempt + 1))
        text = out.get("marking_text", "") if out.get("marking_found") else ""
        fam = family_for_marking(text, resins) or "None"
        preds.append({"submission_id": r["submission_id"], "photo_file": r["photo_file"], "label_family": r["resin_family"],
                      "label_legible": r["legible"], "model_marking_text": out.get("marking_text", ""),
                      "model_found": out.get("marking_found"), "predicted_family": fam})

    legible = [p for p in preds if str(p["label_legible"]).lower() in ("true", "yes")]
    correct = [p for p in legible if p["predicted_family"] == p["label_family"]]
    majority = Counter(p["label_family"] for p in legible).most_common(1)[0] if legible else ("", 0)
    acc = len(correct) / len(legible) if legible else 0.0
    result = {
        "model": MODEL, "photos": len(preds), "legible_by_label": len(legible),
        "share_not_legible": round(1 - len(legible) / len(preds), 4) if preds else None,
        "accuracy_on_legible": round(acc, 4), "claim_met": acc >= 0.85,
        "majority_baseline": {"family": majority[0], "accuracy": round(majority[1] / len(legible), 4) if legible else None},
        "accuracy_all_photos": round(sum(p["predicted_family"] == p["label_family"] for p in preds) / len(preds), 4) if preds else None,
        "confusions": Counter(f"{p['label_family']}->{p['predicted_family']}" for p in legible
                              if p["predicted_family"] != p["label_family"]).most_common(),
        "label_families": Counter(p["label_family"] for p in preds).most_common(),
    }
    (ROOT / "eval" / "r5_results.json").write_text(json.dumps(result, indent=2))
    with open(ROOT / "eval" / "r5_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(preds[0])); w.writeheader(); w.writerows(preds)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
