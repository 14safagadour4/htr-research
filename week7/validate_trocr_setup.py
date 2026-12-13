import argparse
import glob
import os
from pathlib import Path

from transformers import RobertaTokenizer

from scripts.trocr_labels import verify_labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="./trocr_chinese_5090_model")
    parser.add_argument("--dataset", default="../iahcc_rendered")
    args = parser.parse_args()

    dataset = Path(args.dataset)
    if not dataset.is_absolute():
        cwd_candidate = (Path.cwd() / args.dataset).resolve()
        script_candidate = (Path(__file__).resolve().parent / args.dataset).resolve()
        parent_candidate = (Path(__file__).resolve().parent.parent / args.dataset).resolve()
        for candidate in (cwd_candidate, script_candidate, parent_candidate):
            if candidate.exists():
                dataset = candidate
                break

    classes = sorted(path.name for path in dataset.iterdir() if path.is_dir())
    if not classes:
        raise SystemExit(f"No character folders found in {dataset}")

    model_dir = args.model
    if not os.path.isabs(model_dir):
        candidate = Path(model_dir)
        if not candidate.exists():
            candidate = (Path(__file__).resolve().parent / model_dir).resolve()
        if candidate.exists():
            model_dir = str(candidate)
        else:
            model_dir = str((Path(__file__).resolve().parent / model_dir).resolve())

    processor = RobertaTokenizer.from_pretrained(model_dir, use_fast=False)
    failures = verify_labels(processor, classes)

    print(f"Model: {args.model}")
    print(f"Dataset classes: {len(classes)}")
    print(f"Pass: {len(classes) - len(failures)}/{len(classes)}")
    if failures:
        print("Failed labels:")
        for label, ids, decoded in failures[:30]:
            print(f"  {label!r}: ids={ids}, decoded={decoded!r}")
        raise SystemExit(1)

    sample_images = glob.glob(str(dataset / "*" / "*.png"))
    print(f"Rendered images: {len(sample_images)}")
    print("Tokenizer verification passed.")


if __name__ == "__main__":
    main()
