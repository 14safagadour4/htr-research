import os, glob, random, torch
from torch.utils.data import Dataset
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel, Seq2SeqTrainingArguments, Seq2SeqTrainer, default_data_collator
import sys; sys.path.insert(0, "./scripts")
from trocr_labels import encode_label_ids, verify_labels

MODEL = "./week7/trocr_chinese_5090_model"
DATASET = "./iahcc_full_data/iahcc_rendered"
MAX_SAMPLES = 75000
OUTPUT_DIR = "./trocr_week7_25pct_lean"

print("Loading processor...")
processor = TrOCRProcessor.from_pretrained(MODEL, use_fast=False)

all_classes = sorted(os.path.basename(p) for p in glob.glob(os.path.join(DATASET, "*")) if os.path.isdir(p))
failures = verify_labels(processor, all_classes)
valid_classes = [c for c in all_classes if c not in [f[0] for f in failures]]
print(f"Dataset has {len(all_classes)} classes. Tokenizer supports {len(valid_classes)}.")

paths = []
for cls in valid_classes:
    paths.extend(glob.glob(os.path.join(DATASET, cls, "*.png")))
random.seed(42)
random.shuffle(paths)
paths = paths[:MAX_SAMPLES]
split = int(0.9 * len(paths))
train_paths, val_paths = paths[:split], paths[split:][:200]

class DS(Dataset):
    def __init__(self, paths, proc, max_len=32):
        self.paths, self.proc, self.max_len = paths, proc, max_len
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        label = os.path.basename(os.path.dirname(self.paths[i]))
        pv = self.proc(img, return_tensors="pt").pixel_values.squeeze()
        labels = encode_label_ids(self.proc.tokenizer, label, self.max_len)
        labels = [l if l != self.proc.tokenizer.pad_token_id else -100 for l in labels]
        return {"pixel_values": pv, "labels": torch.tensor(labels)}

train_ds = DS(train_paths, processor)
val_ds = DS(val_paths, processor)
print(f"Training on {len(train_ds)} images, validating on {len(val_ds)}.")

model = VisionEncoderDecoderModel.from_pretrained(MODEL)
model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
model.config.pad_token_id = processor.tokenizer.pad_token_id
model.config.eos_token_id = processor.tokenizer.eos_token_id
model.generation_config.decoder_start_token_id = processor.tokenizer.cls_token_id
model.generation_config.pad_token_id = processor.tokenizer.pad_token_id
model.generation_config.eos_token_id = processor.tokenizer.eos_token_id

args = Seq2SeqTrainingArguments(
    predict_with_generate=True, eval_strategy="epoch",
    per_device_train_batch_size=16, gradient_accumulation_steps=4,
    fp16=True, dataloader_num_workers=4, output_dir=OUTPUT_DIR,
    logging_steps=100, save_strategy="no",
    num_train_epochs=3, warmup_steps=500, learning_rate=2e-5,
)

trainer = Seq2SeqTrainer(
    model=model, processing_class=processor.tokenizer, args=args,
    train_dataset=train_ds, eval_dataset=val_ds, data_collator=default_data_collator,
)

result = trainer.train()
print(f"=== FINAL 25% RESULT ===")
print(f"Train loss: {result.training_loss:.4f}")

model.to("cuda").eval()
preds, refs = [], []
for p in val_paths:
    gt = os.path.basename(os.path.dirname(p))
    img = Image.open(p).convert("RGB")
    pv = processor(img, return_tensors="pt").pixel_values.to("cuda")
    ids = model.generate(pv, max_new_tokens=10)
    toks = [processor.tokenizer.convert_ids_to_tokens(i) for i in ids[0].tolist()]
    pred = "".join(t for t in toks if t not in ("<s>","</s>","<pad>","<unk>"))
    preds.append(pred); refs.append(gt)

exact = sum(p == r for p, r in zip(preds, refs)) / len(refs)
print(f"Exact-match (200 val): {exact:.4f}")
