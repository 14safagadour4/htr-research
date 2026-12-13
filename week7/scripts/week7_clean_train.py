import os, glob, random, torch, argparse
from torch.utils.data import Dataset
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel, Seq2SeqTrainingArguments, Seq2SeqTrainer, default_data_collator
import sys, os; sys.path.append(os.path.join(os.path.dirname(__file__), "scripts")); from trocr_labels import encode_label_ids, verify_labels

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="./week7/trocr_chinese_5090_model")
parser.add_argument("--dataset", default="./iahcc_full_data/iahcc_rendered")
parser.add_argument("--output-dir", default="./trocr_chinese_week7_final")
parser.add_argument("--epochs", type=int, default=5)
parser.add_argument("--batch-size", type=int, default=16)
parser.add_argument("--max-samples", type=int, default=None)
parser.add_argument("--resume-from-checkpoint", default=None)
args = parser.parse_args()

# Load processor and verify which classes are valid
print("Loading model and checking vocabulary...")
processor = TrOCRProcessor.from_pretrained(args.model, use_fast=False)
all_classes = sorted(os.path.basename(p) for p in glob.glob(os.path.join(args.dataset, "*")) if os.path.isdir(p))
failures = verify_labels(processor, all_classes)
valid_classes = [c for c in all_classes if c not in [f[0] for f in failures]]
print(f"Dataset has {len(all_classes)} classes. Tokenizer supports {len(valid_classes)}.")

# Build a dataset of ONLY valid classes
paths = []
for cls in valid_classes:
    paths.extend(glob.glob(os.path.join(args.dataset, cls, "*.png")))
random.seed(42)
random.shuffle(paths)
if args.max_samples:
    paths = paths[:args.max_samples]
split = int(0.9 * len(paths))
train_paths, val_paths = paths[:split], paths[split:][:500] # Cap val for speed

class IAHCCDataset(Dataset):
    def __init__(self, paths, processor, max_len=32):
        self.paths, self.processor, self.max_len = paths, processor, max_len
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        label = os.path.basename(os.path.dirname(self.paths[i]))
        pv = self.processor(img, return_tensors="pt").pixel_values.squeeze()
        labels = encode_label_ids(self.processor.tokenizer, label, self.max_len)
        labels = [l if l != self.processor.tokenizer.pad_token_id else -100 for l in labels]
        return {"pixel_values": pv, "labels": torch.tensor(labels)}

train_ds = IAHCCDataset(train_paths, processor)
val_ds = IAHCCDataset(val_paths, processor)

# Load model
model = VisionEncoderDecoderModel.from_pretrained(args.model)
model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
model.config.pad_token_id = processor.tokenizer.pad_token_id
model.config.eos_token_id = processor.tokenizer.eos_token_id
model.generation_config.decoder_start_token_id = processor.tokenizer.cls_token_id
model.generation_config.pad_token_id = processor.tokenizer.pad_token_id
model.generation_config.eos_token_id = processor.tokenizer.eos_token_id

training_args = Seq2SeqTrainingArguments(
    predict_with_generate=True, eval_strategy="epoch",
    per_device_train_batch_size=args.batch_size, gradient_accumulation_steps=4,
    fp16=True, dataloader_num_workers=4, output_dir=args.output_dir,
    logging_steps=100, save_strategy="epoch", save_total_limit=2,
    num_train_epochs=3, warmup_steps=500, learning_rate=2e-5,
    load_best_model_at_end=False, metric_for_best_model=None,
    greater_is_better=True,
)

def compute_metrics(pred):
    preds, labels = pred
    if isinstance(preds, tuple): preds = preds[0]
    decoded_preds = processor.batch_decode(preds, skip_special_tokens=True)
    decoded_labels = []
    for l in labels:
        l = [t for t in l if t != -100]
        decoded_labels.append(processor.batch_decode([l], skip_special_tokens=True)[0])
    exact = sum(p.strip() == r.strip() for p, r in zip(decoded_preds, decoded_labels)) / len(decoded_labels)
    return {"exact_match": exact}

trainer = Seq2SeqTrainer(
    model=model, processing_class=processor.tokenizer, args=training_args,
    train_dataset=train_ds, eval_dataset=val_ds, data_collator=default_data_collator,
    compute_metrics=compute_metrics,
)

print("Starting training...")
trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
model.save_pretrained(args.output_dir)
processor.save_pretrained(args.output_dir)
print(f"✅ Saved to {args.output_dir}")
