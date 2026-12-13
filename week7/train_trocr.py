import os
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
from peft import LoraConfig, get_peft_model
import glob
import random

MAX_SAMPLES = 50000
DATASET_DIR = "iahcc_rendered"

processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten", use_fast=False)
model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")

lora_config = LoraConfig(
    r=16, lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.1, bias="none",
)
model = get_peft_model(model, lora_config)
model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
model.config.pad_token_id = processor.tokenizer.pad_token_id
model.config.vocab_size = model.config.decoder.vocab_size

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
        labels = self.processor.tokenizer(
            label, padding="max_length", max_length=self.max_target_length
        ).input_ids
        labels = [l if l != self.processor.tokenizer.pad_token_id else -100 for l in labels]
        return {"pixel_values": pixel_values, "labels": torch.tensor(labels)}

print("Finding images...")
all_images = glob.glob(f"{DATASET_DIR}/*/*.png")
random.seed(42)
random.shuffle(all_images)
subset_images = all_images[:MAX_SAMPLES] if MAX_SAMPLES else all_images
split_idx = int(0.9 * len(subset_images))
train_images = subset_images[:split_idx]
val_images = subset_images[split_idx:]

print(f"Training on {len(train_images)} images, validating on {len(val_images)} images.")

train_dataset = ChineseHandwritingDataset(train_images, processor)
val_dataset = ChineseHandwritingDataset(val_images, processor)

training_args = Seq2SeqTrainingArguments(
    predict_with_generate=True,
    eval_strategy="steps",
    per_device_train_batch_size=32,
    gradient_accumulation_steps=2,
    per_device_eval_batch_size=32,
    fp16=False,
    bf16=True,
    dataloader_num_workers=0,
    output_dir="./trocr_chinese_finetuned",
    logging_steps=100,
    save_strategy="no",
    eval_steps=500,
    num_train_epochs=3,
    warmup_steps=500,
    learning_rate=4e-5,
    load_best_model_at_end=False,
)

trainer = Seq2SeqTrainer(
    model=model,
    processing_class=processor.tokenizer,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=default_data_collator,
)

print("Starting training on 5090...")
trainer.train()

print("Merging LoRA weights and saving model...")
save_dir = "./trocr_chinese_5090_model"
os.makedirs(save_dir, exist_ok=True)
model = model.merge_and_unload()
model.save_pretrained(save_dir)
processor.save_pretrained(save_dir)
print("Training finished and model saved!")