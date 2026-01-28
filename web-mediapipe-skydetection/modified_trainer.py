import os
import torch
import transformers
from datasets import load_dataset
from trl import SFTTrainer
from peft import LoraConfig, PeftModel
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from dotenv import load_dotenv

# --------------------
# ENV
# --------------------
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

# --------------------
# MODEL CONFIG
# --------------------
model_id = "google/gemma-3-4b-it"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

# --------------------
# TOKENIZER
# --------------------
tokenizer = AutoTokenizer.from_pretrained(
    model_id,
    use_auth_token=HF_TOKEN,
)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# --------------------
# MODEL
# --------------------
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="cuda",
    torch_dtype=torch.bfloat16,
    attn_implementation="sdpa",
)

# --------------------
# QUICK SANITY CHECK (OPTIONAL)
# --------------------
text = "Question: What does Medicare IME stand for?"
inputs = tokenizer(text, return_tensors="pt").to("cuda")
with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=50)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))

# --------------------
# LoRA CONFIG
# --------------------
lora_config = LoraConfig(
    r=4,
    lora_alpha=16,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

# --------------------
# DATASET
# --------------------
dataset = load_dataset("junaidiqbalsyed/insurance_policy_qa")

# --------------------
# FORMATTING FUNCTION
# --------------------
def formatting_func(example):
    return f"Question: {example['question']}\nAnswer: {example['actual_answer']}"

# --------------------
# TRAINER
# --------------------
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset["train"],
    peft_config=lora_config,
    formatting_func=formatting_func,
    max_seq_length=2048,
    args=transformers.TrainingArguments(
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        max_steps=1000,
        warmup_steps=20,
        learning_rate=2e-4,
        bf16=True,
        fp16=False,
        logging_steps=10,
        output_dir="./output/gemma3_insurance_qlora",
        optim="paged_adamw_8bit",
        save_strategy="steps",
        save_steps=1000,
        evaluation_strategy="no",
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        report_to="none",
        remove_unused_columns=True,
    ),
)

# --------------------
# TRAIN
# --------------------
torch.cuda.empty_cache()
trainer.train()

# --------------------
# MERGE LoRA INTO BASE MODEL
# --------------------
final_model = PeftModel.from_pretrained(model, "./output/gemma3_insurance_qlora")
final_model = final_model.merge_and_unload()  # merge LoRA weights

# --------------------
# SAVE AS GGUF
# --------------------
# You need `gguf` exporter from Gemma/transformers (assuming installed via gemma-ml or huggingface gguf)
from transformers import export_gguf_model

gguf_path = "./output/gemma3_insurance_qlora.gguf"
export_gguf_model(final_model, tokenizer, gguf_path, max_seq_len=1024)
print(f"✅ Model saved as GGUF at: {gguf_path}")

# --------------------
# TEST AFTER TRAINING
# --------------------
text = "Question: What does Medicare IME stand for?"
inputs = tokenizer(text, return_tensors="pt").to("cuda")
with torch.no_grad():
    outputs = final_model.generate(**inputs, max_new_tokens=100)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
