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
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (ca != cb),
                )
            )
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


def score(predictions, references):
    exact = sum(pred == ref for pred, ref in zip(predictions, references))
    distance = sum(
        levenshtein(pred, ref) for pred, ref in zip(predictions, references)
    )
    reference_length = sum(len(ref) for ref in references)
    return exact / len(references), distance / reference_length


def main():
    parser = argparse.ArgumentParser(
        description="Compare greedy and beam-4 decoding on one held-out split."
    )
    parser.add_argument("--model", required=True, help="Trained checkpoint directory")
    parser.add_argument("--dataset")
    parser.add_argument("--max-samples", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    week_dir = os.path.dirname(script_dir)
    if args.dataset:
        dataset_dir = args.dataset
        if not os.path.isabs(dataset_dir):
            dataset_dir = os.path.normpath(os.path.join(week_dir, dataset_dir))
    else:
        candidates = [
            os.path.join(week_dir, "..", "iahcc_full_data", "iahcc_rendered"),
            os.path.join(week_dir, "..", "iahcc_rendered"),
        ]
        dataset_dir = next(
            (os.path.normpath(path) for path in candidates if os.path.isdir(path)),
            os.path.normpath(candidates[0]),
        )

    model_dir = args.model
    if not os.path.isabs(model_dir):
        model_dir = os.path.abspath(model_dir)

    validation_paths, sample_count, class_count = make_validation_split(
        dataset_dir, args.max_samples
    )
    if not validation_paths:
        raise RuntimeError(f"No validation images found in {dataset_dir}.")

    processor = TrOCRProcessor.from_pretrained(model_dir, use_fast=False)
    model = VisionEncoderDecoderModel.from_pretrained(model_dir)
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
    print(f"Model: {model_dir}")
    print(f"Dataset directory: {dataset_dir}")
    print(f"Dataset: {sample_count} images, {class_count} classes")
    print(f"Held-out validation images: {len(validation_paths)}")

    predictions = {"greedy": [], "beam4": []}
    references = []
    for start in range(0, len(validation_paths), args.batch_size):
        batch_paths = validation_paths[start : start + args.batch_size]
        images = [Image.open(path).convert("RGB") for path in batch_paths]
        pixel_values = processor(images=images, return_tensors="pt").pixel_values
        pixel_values = pixel_values.to(device)

        with torch.inference_mode():
            greedy_ids = model.generate(
                pixel_values,
                max_new_tokens=args.max_new_tokens,
                num_beams=1,
            )
            beam_ids = model.generate(
                pixel_values,
                max_new_tokens=args.max_new_tokens,
                num_beams=4,
            )

        greedy_text = processor.batch_decode(greedy_ids, skip_special_tokens=True)
        beam_text = processor.batch_decode(beam_ids, skip_special_tokens=True)
        predictions["greedy"].extend(text.strip() for text in greedy_text)
        predictions["beam4"].extend(text.strip() for text in beam_text)
        references.extend(
            os.path.basename(os.path.dirname(path)) for path in batch_paths
        )

        if start == 0:
            target = tokenizer(
                references[0], add_special_tokens=False
            ).input_ids
            print(
                f"DEBUG Target IDs: "
                f"{[tokenizer.bos_token_id] + target + [tokenizer.eos_token_id]}"
            )
            print(f"DEBUG GT: {references[0]}")
            print(f"DEBUG Greedy: {predictions['greedy'][0]!r}")
            print(f"DEBUG Beam-4: {predictions['beam4'][0]!r}")
        completed = start + len(batch_paths)
        if completed % 1000 < args.batch_size:
            print(f"Evaluated {completed}/{len(validation_paths)}")

    for name in ("greedy", "beam4"):
        exact_match, cer = score(predictions[name], references)
        print(f"=== {name} ===")
        print(f"Exact-match: {exact_match:.4f}")
        print(f"CER: {cer:.4f}")


if __name__ == "__main__":
    main()
