"""
Experiment 1: 25% vs 100% training data, all other hyperparameters fixed.
Runs two short training passes (3 epochs each) and evaluates on the same
validation split.
"""
import os, glob, random, torch
from torch.utils.data import Dataset
from PIL import Image
from transformers import (
    TrOCRProcessor, VisionEncoderDecoderModel,
    Seq2SeqTrainingArguments, Seq2SeqTrainer,
    default_data_collator,
)
from peft import LoraConfig, get_peft_model
from eval_cer import compute_cer, compute_exact_match
from trocr_labels import encode_label_ids

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WEEK_DIR = os.path.dirname(SCRIPT_DIR)
MODEL_DIR = os.path.join(WEEK_DIR, "trocr_chinese_5090_model")
DATASET_DIR = os.path.normpath(os.path.join(WEEK_DIR, "..", "iahcc_rendered"))
TOTAL_SAMPLES = 2087
SUBSETS = {"25pct": 522, "100pct": 2087}

processor = TrOCRProcessor.from_pretrained(MODEL_DIR, use_fast=False)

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

imgs = glob.glob(f"{DATASET_DIR}/*/*.png")
random.seed(42)
random.shuffle(imgs)

if len(imgs) > TOTAL_SAMPLES:
    # Stratify the requested subset per character.
    by_class = {}
    for path in imgs:
        by_class.setdefault(os.path.basename(os.path.dirname(path)), []).append(path)
    requested_per_class = max(1, TOTAL_SAMPLES // max(len(by_class), 1))
    imgs = []
    for class_paths in by_class.values():
        imgs.extend(class_paths[:requested_per_class])
    imgs = imgs[:TOTAL_SAMPLES]

by_class = {}
for path in imgs:
    by_class.setdefault(os.path.basename(os.path.dirname(path)), []).append(path)

train_pool, val_paths = [], []
for class_paths in by_class.values():
    random.shuffle(class_paths)
    split = max(1, int(0.9 * len(class_paths)))
    train_pool.extend(class_paths[:split])
    val_paths.extend(class_paths[split:])
val_ds = IAHCCDataset(val_paths, processor)

for name, n in SUBSETS.items():
    train_paths = train_pool[:n]
    train_ds = IAHCCDataset(train_paths, processor)

    model = VisionEncoderDecoderModel.from_pretrained(MODEL_DIR)
    lora = LoraConfig(r=16, lora_alpha=32,
                      target_modules=["q_proj", "v_proj"],
                      lora_dropout=0.1, bias="none")
    model = get_peft_model(model, lora)
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.eos_token_id = processor.tokenizer.eos_token_id
    model.generation_config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.generation_config.pad_token_id = processor.tokenizer.pad_token_id
    model.generation_config.eos_token_id = processor.tokenizer.eos_token_id

    args = Seq2SeqTrainingArguments(
        predict_with_generate=True, eval_strategy="steps",
        per_device_train_batch_size=16, gradient_accumulation_steps=4,
        per_device_eval_batch_size=16, fp16=False, bf16=True,
        dataloader_num_workers=0,
        output_dir=f"./trocr_{name}",
        logging_steps=100, save_strategy="no", eval_steps=500,
        num_train_epochs=3, warmup_steps=100, learning_rate=2e-5,
        load_best_model_at_end=False,
    )
    trainer = Seq2SeqTrainer(
        model=model, processing_class=processor.tokenizer,
        args=args, train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=default_data_collator,
    )
    result = trainer.train()
    print(f"[{name}] train_loss={result.training_loss:.4f}")

    # Evaluate on val set
    model.eval()
    preds, refs = [], []
    for p in val_paths:
        gt = os.path.basename(os.path.dirname(p))
        img = Image.open(p).convert("RGB")
        pv = processor(img, return_tensors="pt").pixel_values
        ids = model.generate(pv, max_new_tokens=5)
        preds.append(processor.batch_decode(ids, skip_special_tokens=True)[0])
        refs.append(gt)
    print(f"  Exact-match: {compute_exact_match(preds, refs):.4f}")
    print(f"  CER:         {compute_cer(preds, refs):.4f}")