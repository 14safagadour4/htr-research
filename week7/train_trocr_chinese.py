import os
import argparse
import torch
from torch.utils.data import Dataset
from PIL import Image
from transformers import (
    TrOCRProcessor,
    VisionEncoderDecoderModel,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    default_data_collator,
)
import glob, random
from scripts.trocr_labels import encode_label_ids, verify_labels

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="./trocr_chinese_5090_model")
parser.add_argument("--dataset")
parser.add_argument("--output-dir", default="./trocr_chinese_full_nolora")
parser.add_argument("--max-samples", type=int, default=50000)
parser.add_argument("--epochs", type=int, default=10)
parser.add_argument("--batch-size", type=int, default=16)
parser.add_argument("--learning-rate", type=float, default=2e-5)
parser.add_argument("--resume-from-checkpoint")
parser.add_argument("--smoke-test", action="store_true")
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
model_dir = args.model
if not os.path.isabs(model_dir):
    candidates = [
        os.path.normpath(os.path.join(os.getcwd(), model_dir)),
        os.path.normpath(os.path.join(script_dir, model_dir)),
        os.path.normpath(os.path.join(script_dir, os.path.basename(model_dir))),
    ]
    model_dir = next((path for path in candidates if os.path.exists(path)), candidates[0])

MAX_SAMPLES = 64 if args.smoke_test else args.max_samples
DATASET_DIR = dataset_dir
SAVE_STRATEGY = "no" if args.smoke_test else "epoch"

print("Loading Chinese TrOCR model...")
processor = TrOCRProcessor.from_pretrained(model_dir, use_fast=False)
model = VisionEncoderDecoderModel.from_pretrained(model_dir)
decoder_vocab_size = model.config.decoder.vocab_size
tokenizer_vocab_size = len(processor.tokenizer)
if decoder_vocab_size != tokenizer_vocab_size:
    raise RuntimeError(
        f"Model/tokenizer vocabulary mismatch: decoder={decoder_vocab_size}, "
        f"tokenizer={tokenizer_vocab_size} ({model_dir})."
    )
print(f"Loaded {model_dir} with vocabulary size {tokenizer_vocab_size}.")

all_classes = sorted(
    os.path.basename(path)
    for path in glob.glob(os.path.join(DATASET_DIR, "*"))
    if os.path.isdir(path)
)
failures = verify_labels(processor, all_classes)
if failures:
    examples = ", ".join(repr(label) for label, _, _ in failures[:10])
    raise RuntimeError(
        "Tokenizer validation failed for these labels: "
        f"{examples}. Refuse to start training."
    )
print(f"Tokenizer validation passed for {len(all_classes)} classes.")

# Keep the pretrained visual features fixed, but train the complete decoder so
# the Chinese token embeddings and shared vocabulary projection can adapt.
model.encoder.requires_grad_(False)
model.decoder.requires_grad_(True)

if not model.decoder.get_input_embeddings().weight.requires_grad:
    raise RuntimeError("Decoder token embeddings are frozen; refusing to train.")
if not model.decoder.get_output_embeddings().weight.requires_grad:
    raise RuntimeError("Decoder output projection is frozen; refusing to train.")

trainable_parameters = sum(
    parameter.numel() for parameter in model.parameters() if parameter.requires_grad
)
total_parameters = sum(parameter.numel() for parameter in model.parameters())
print(
    f"Trainable parameters: {trainable_parameters:,}/{total_parameters:,} "
    f"(full decoder; encoder frozen)"
)

model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
model.config.pad_token_id = processor.tokenizer.pad_token_id
model.config.eos_token_id = processor.tokenizer.eos_token_id
model.generation_config.decoder_start_token_id = processor.tokenizer.cls_token_id
model.generation_config.pad_token_id = processor.tokenizer.pad_token_id
model.generation_config.eos_token_id = processor.tokenizer.eos_token_id

class ChineseHandwritingDataset(Dataset):
    def __init__(self, image_paths, processor, max_target_length=32):
        self.image_paths = image_paths
        self.processor = processor
        self.max_target_length = max_target_length
    def __len__(self):
        return len(self.image_paths)
    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        label = os.path.basename(os.path.dirname(self.image_paths[idx]))
        pixel_values = self.processor(image, return_tensors="pt").pixel_values.squeeze()
        labels = encode_label_ids(
            self.processor.tokenizer, label, self.max_target_length
        )
        labels = [l if l != self.processor.tokenizer.pad_token_id else -100 for l in labels]
        return {"pixel_values": pixel_values, "labels": torch.tensor(labels)}

print("Finding images...")
all_images = glob.glob(f"{DATASET_DIR}/*/*.png")
print(f"Dataset directory: {DATASET_DIR}")
print(f"PNG images found: {len(all_images)}")
random.seed(42)
random.shuffle(all_images)

if args.smoke_test:
    subset_by_class = {}
    for class_dir in sorted(glob.glob(os.path.join(DATASET_DIR, "*"))):
        if not os.path.isdir(class_dir):
            continue
        class_images = sorted(glob.glob(os.path.join(class_dir, "*.png")))[:8]
        if len(class_images) >= 2:
            subset_by_class[os.path.basename(class_dir)] = class_images
        if len(subset_by_class) == 4:
            break
    if not subset_by_class:
        raise RuntimeError("Smoke test needs at least one class with two images.")
    train_images, val_images = [], []
    for class_images in subset_by_class.values():
        split_idx = len(class_images) - 1
        train_images.extend(class_images[:split_idx])
        val_images.extend(class_images[split_idx:])
else:
    subset_images = all_images[:MAX_SAMPLES] if MAX_SAMPLES else all_images
    print(f"Images selected for this run: {len(subset_images)}")
    subset_by_class = {}
    for image_path in subset_images:
        label = os.path.basename(os.path.dirname(image_path))
        subset_by_class.setdefault(label, []).append(image_path)
    train_images, val_images = [], []
    for class_images in subset_by_class.values():
        random.shuffle(class_images)
        split_idx = max(1, int(0.9 * len(class_images)))
        train_images.extend(class_images[:split_idx])
        val_images.extend(class_images[split_idx:])

if not train_images or not val_images:
    raise RuntimeError("The smoke-test or training split produced an empty dataset.")

print(f"Training on {len(train_images)} images, validating on {len(val_images)} images.")
train_dataset = ChineseHandwritingDataset(train_images, processor)
val_dataset = ChineseHandwritingDataset(val_images, processor)

training_args = Seq2SeqTrainingArguments(
    predict_with_generate=True,
    generation_max_length=9,
    eval_strategy="epoch",
    per_device_train_batch_size=args.batch_size,
    gradient_accumulation_steps=4,
    per_device_eval_batch_size=args.batch_size,
    fp16=False,
    bf16=True,
    dataloader_num_workers=0,
    output_dir=args.output_dir,
    logging_steps=10 if args.smoke_test else 100,
    save_strategy=SAVE_STRATEGY,
    save_total_limit=2,
    num_train_epochs=10 if args.smoke_test else args.epochs,
    warmup_steps=0 if args.smoke_test else 500,
    learning_rate=args.learning_rate,
    load_best_model_at_end=not args.smoke_test,
    metric_for_best_model="exact_match" if not args.smoke_test else None,
    greater_is_better=True,
)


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


def compute_metrics(eval_prediction):
    predictions, labels = eval_prediction
    if isinstance(predictions, tuple):
        predictions = predictions[0]
    decoded_predictions = processor.batch_decode(predictions, skip_special_tokens=True)

    decoded_labels = []
    for label_ids in labels:
        label_ids = [token_id for token_id in label_ids if token_id != -100]
        decoded_labels.append(processor.batch_decode([label_ids], skip_special_tokens=True)[0])

    exact = sum(p.strip() == r.strip() for p, r in zip(decoded_predictions, decoded_labels))
    distance = sum(levenshtein(p, r) for p, r in zip(decoded_predictions, decoded_labels))
    reference_length = sum(len(r) for r in decoded_labels)
    return {
        "exact_match": exact / max(len(decoded_labels), 1),
        "cer": distance / reference_length if reference_length else 0.0,
    }


trainer = Seq2SeqTrainer(
    model=model,
    processing_class=processor.tokenizer,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=default_data_collator,
    compute_metrics=compute_metrics,
)

print("Starting Chinese TrOCR training on 5090...")
trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

if val_images:
    sample_path = val_images[0]
    sample_image = Image.open(sample_path).convert("RGB")
    sample_pixels = processor(sample_image, return_tensors="pt").pixel_values
    sample_pixels = sample_pixels.to(trainer.args.device)
    trainer.model.eval()
    with torch.no_grad():
        raw_ids = trainer.model.generate(sample_pixels, max_new_tokens=8)[0].tolist()
    expected = os.path.basename(os.path.dirname(sample_path))
    prediction = processor.decode(raw_ids, skip_special_tokens=True).strip()
    target_ids = encode_label_ids(processor.tokenizer, expected, 8)
    target_ids = [processor.tokenizer.bos_token_id] + [
        token_id for token_id in target_ids
        if token_id != processor.tokenizer.pad_token_id
    ]
    print(f"DEBUG Target IDs: {target_ids}")
    print(f"DEBUG Raw IDs: {raw_ids}")
    print(f"DEBUG GT: {expected} | Pred: {prediction!r}")

print("Saving model...")
save_dir = os.path.join(args.output_dir, "final")
os.makedirs(save_dir, exist_ok=True)
model.save_pretrained(save_dir)
processor.save_pretrained(save_dir)
print("Training finished and saved!")