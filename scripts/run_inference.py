"""
I describe the clothing of everyone in one image and print the JSON my frontend will receive.

Run from the repo root, in the senior-project env:
    python scripts/run_inference.py --image data/raw/ron_arsenal.jpg
    python scripts/run_inference.py --image photo.jpg --checkpoint models/checkpoints/resnet50_cnn_full_5.pt
    python scripts/run_inference.py --image photo.jpg --save     # also writes outputs/classifications/<name>.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # so I can import "src" when running scripts/...
from src.inference.pipeline import DEFAULT_CHECKPOINT, Pipeline  # noqa: E402  # pylint: disable=wrong-import-position


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    ap.add_argument("--save", action="store_true", help="also write the JSON to outputs/classifications/")
    args = ap.parse_args()
    if not args.image.is_file():
        sys.exit(f"No image at {args.image}")
    if not args.checkpoint.is_file():
        sys.exit(f"No checkpoint at {args.checkpoint}. Train one first (scripts/train_cnn.py).")

    pipeline = Pipeline(checkpoint=args.checkpoint)
    t0 = time.perf_counter()
    result = pipeline.describe_path(args.image)
    ms = (time.perf_counter() - t0) * 1000

    print(json.dumps(result, indent=2))
    print(f"\n{result['summary']}\n({ms:.0f} ms, first call includes warm-up)", file=sys.stderr)
    if args.save:
        out = ROOT / "outputs" / "classifications" / f"{args.image.stem}.json"
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Saved {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
