import argparse
import glob
import os
import random

import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel


def levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def make_validation_split(dataset_dir, max_samples, seed=42):
    paths = glob.glob(os.path.join(dataset_dir, "*", "*.png"))
    random.seed(seed)
    random.shuffle(paths)
    paths = paths[:max_samples] if max_samples else paths

    by_class = {}
    for path in paths:
        label = os.path.basename(os.path.dirname(path))
        by_class.setdefault(label, []).append(path)

    validation_paths = []
    for class_paths in by_class.values():
        random.shuffle(class_paths)
        split_index = max(1, int(0.9 * len(class_paths)))
        validation_paths.extend(class_paths[split_index:])
    return validation_paths, len(paths), len(by_class)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset")
    parser.add_argument("--max-samples", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    if args.dataset:
        dataset_dir = args.dataset
        if not os.path.isabs(dataset_dir):
            dataset_dir = os.path.normpath(os.path.join(script_dir, dataset_dir))
    else:
        dataset_candidates = [
            os.path.join(script_dir, "..", "iahcc_full_data", "iahcc_rendered"),
            os.path.join(script_dir, "..", "iahcc_rendered"),
        ]
        dataset_dir = next(
            (os.path.normpath(path) for path in dataset_candidates if os.path.isdir(path)),
            os.path.normpath(dataset_candidates[0]),
        )

    validation_paths, sample_count, class_count = make_validation_split(
        dataset_dir, args.max_samples
    )
    if not validation_paths:
        raise RuntimeError(f"No validation images found in {dataset_dir}.")

    processor = TrOCRProcessor.from_pretrained(args.model, use_fast=False)
    model = VisionEncoderDecoderModel.from_pretrained(args.model)
    tokenizer = processor.tokenizer
    if model.config.decoder.vocab_size != len(tokenizer):
        raise RuntimeError(
            f"Model/tokenizer vocabulary mismatch: decoder="
            f"{model.config.decoder.vocab_size}, tokenizer={len(tokenizer)}."
        )

    model.config.decoder_start_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    model.generation_config.decoder_start_token_id = tokenizer.bos_token_id
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.eos_token_id = tokenizer.eos_token_id

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    print(f"Model: {args.model}")
    print(f"Dataset directory: {dataset_dir}")
    print(f"Dataset: {sample_count} images, {class_count} classes")
    print(f"Held-out validation images: {len(validation_paths)}")

    predictions, references = [], []
    for start in range(0, len(validation_paths), args.batch_size):
        batch_paths = validation_paths[start:start + args.batch_size]
        images = [Image.open(path).convert("RGB") for path in batch_paths]
        pixel_values = processor(images=images, return_tensors="pt").pixel_values.to(device)
        with torch.inference_mode():
            generated = model.generate(pixel_values, max_new_tokens=8)

        decoded = processor.batch_decode(generated, skip_special_tokens=True)
        labels = [os.path.basename(os.path.dirname(path)) for path in batch_paths]
        predictions.extend(text.strip() for text in decoded)
        references.extend(labels)

        if start == 0:
            target = tokenizer(labels[0], add_special_tokens=False).input_ids
            print(f"DEBUG Target IDs: {[tokenizer.bos_token_id] + target + [tokenizer.eos_token_id]}")
            print(f"DEBUG Raw IDs: {generated[0].tolist()}")
            print(f"DEBUG GT: {labels[0]} | Pred: {predictions[0]!r}")
        if (start + len(batch_paths)) % 100 == 0:
            print(f"Evaluated {start + len(batch_paths)}/{len(validation_paths)}")

    exact = sum(p == r for p, r in zip(predictions, references))
    distance = sum(levenshtein(p, r) for p, r in zip(predictions, references))
    reference_length = sum(len(ref) for ref in references)
    cer = distance / reference_length if reference_length else 0.0
    print(f"Exact-match: {exact / len(references):.4f} ({exact}/{len(references)})")
    print(f"CER: {cer:.4f}")


if __name__ == "__main__":
    main()
