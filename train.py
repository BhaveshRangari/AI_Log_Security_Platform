"""Fine-tune Qwen2.5-1.5B-Instruct on train.jsonl with Unsloth (4-bit LoRA), then export GGUF.
Works on Google Colab (free T4) or a local 4 GB GPU (if it runs out of memory, use the 0.5B model below).
Install first:  pip install unsloth   (Colab: !pip install unsloth)"""
from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig

MODEL = "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit"   # for 4 GB OOM: "unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit"
model, tok = FastLanguageModel.from_pretrained(MODEL, max_seq_length=1536, load_in_4bit=True)
model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=32, lora_dropout=0,
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
        use_gradient_checkpointing="unsloth")

def fmt(ex):
    return {"text": tok.apply_chat_template(ex["messages"], tokenize=False)}
train = load_dataset("json", data_files="train.jsonl")["train"].map(fmt)
val = load_dataset("json", data_files="val.jsonl")["train"].map(fmt)

SFTTrainer(model=model, tokenizer=tok, train_dataset=train, eval_dataset=val,
    args=SFTConfig(dataset_text_field="text", max_seq_length=1536, per_device_train_batch_size=1,
        gradient_accumulation_steps=8, num_train_epochs=3, learning_rate=2e-4, warmup_steps=5,
        lr_scheduler_type="cosine", logging_steps=5, eval_strategy="epoch", save_strategy="no",
        optim="adamw_8bit", output_dir="out", report_to="none")).train()

# quick look at 5 held-out outputs
FastLanguageModel.for_inference(model)
for ex in val.select(range(min(5, len(val)))):
    ids = tok.apply_chat_template(ex["messages"][:2], add_generation_prompt=True, return_tensors="pt").to("cuda")
    out = model.generate(input_ids=ids, max_new_tokens=220, do_sample=False)
    print("-----\n", tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True))

model.save_pretrained_gguf("explainer_gguf", tok, quantization_method="q4_k_m")
print("Done: explainer_gguf/ has the .gguf file")
