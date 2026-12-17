"""AnyDoor worker; run with the isolated AnyDoor Python environment."""
import argparse
import json
import os
from pathlib import Path
import random
import sys

import cv2
import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--anydoor-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--batch-file", type=Path, help="JSON file with prepared run directories and seeds")
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    root = args.anydoor_dir.resolve()
    if bool(args.run_dir) == bool(args.batch_file):
        parser.error("provide exactly one of --run-dir or --batch-file")
    jobs = (json.loads(args.batch_file.read_text(encoding="utf-8")) if args.batch_file else
            [{"run_dir": str(args.run_dir.resolve()), "seed": args.seed + index, "index": index}
             for index in range(args.count)])
    os.chdir(root)
    os.environ.setdefault("HF_HOME", str(root / ".cache" / "huggingface"))
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    sys.path.insert(0, str(root))
    from run_inference import inference_single_image

    def image(run_dir, name):
        value = cv2.imread(str(run_dir / name), cv2.IMREAD_COLOR)
        if value is None:
            raise ValueError(f"Cannot read {run_dir / name}")
        return cv2.cvtColor(value, cv2.COLOR_BGR2RGB)

    for job in jobs:
        run_dir = Path(job["run_dir"])
        seed = job["seed"]
        index = job.get("index", 0)
        try:
            reference, background = image(run_dir, "reference.png"), image(run_dir, "background.png")
            ref_mask = cv2.imread(str(run_dir / "reference_mask.png"), cv2.IMREAD_GRAYSCALE)
            target_mask = cv2.imread(str(run_dir / "placement_mask.png"), cv2.IMREAD_GRAYSCALE)
            if ref_mask is None or target_mask is None:
                raise ValueError("Could not read the reference or placement mask")
        except Exception as exc:
            if not args.batch_file:
                raise
            print(f"Skipping {run_dir}: {exc}", flush=True)
            continue
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        try:
            with torch.inference_mode():
                result = inference_single_image(reference, (ref_mask > 127).astype(np.uint8),
                                                background.copy(), (target_mask > 127).astype(np.uint8))
        except Exception as exc:
            if not args.batch_file:
                raise
            (run_dir / "generation_error.txt").write_text(str(exc), encoding="utf-8")
            print(f"Failed {run_dir}: {exc}", flush=True)
            continue
        output = run_dir / f"generated_{index:04d}.png"
        if not cv2.imwrite(str(output), cv2.cvtColor(np.clip(result, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)):
            raise OSError(f"Could not write {output}")
        outputs_path = run_dir / "outputs.json"
        outputs = json.loads(outputs_path.read_text(encoding="utf-8")) if outputs_path.exists() else []
        outputs.append({"file": output.name, "seed": seed})
        outputs_path.write_text(json.dumps(outputs, indent=2), encoding="utf-8")
        print(f"Saved {output}", flush=True)
        if args.batch_file:
            batch_dir = args.batch_file.resolve().parent
            status_path = batch_dir / "status.json"
            status = json.loads(status_path.read_text(encoding="utf-8"))
            status["completed"] = sum(1 for p in batch_dir.glob("attempt-*/outputs.json")
                                      if (p.parent / "generated_0000.png").is_file())
            status["state"] = "generating" if status["completed"] < status["requested"] else "complete"
            temp = status_path.with_suffix(".tmp")
            temp.write_text(json.dumps(status, indent=2), encoding="utf-8")
            temp.replace(status_path)


if __name__ == "__main__":
    main()
