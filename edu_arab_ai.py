# -*- coding: utf-8 -*-
"""final_SFT_NE.py

This script fine-tunes the Fanar-1-9B-Instruct model on an Arabic QA dataset.
"""

import os
import torch
from datasets import Dataset
import gc
from sklearn.model_selection import train_test_split
import pandas as pd
import json
from unsloth import FastLanguageModel
from transformers import TrainingArguments, Trainer, DataCollatorForSeq2Seq
from functools import partial

# Configuration
MODEL_NAME = "QCRI/Fanar-1-9B-Instruct"
DATA_PATH = "arabic_qa_with_instructions.csv"  # Ensure this file exists locally
OUTPUT_DIR = "fanar-1-9b-instruct-trained"

def load_and_prepare_data(csv_file_path):
    if not os.path.exists(csv_file_path):
        raise FileNotFoundError(f"Dataset not found at {csv_file_path}. Please place the CSV file in the same directory.")
        
    df = pd.read_csv(csv_file_path)

    # Convert to list of dictionaries
    data = []
    for _, row in df.iterrows():
        entry = {
            'instruction': str(row.get('instruction', '')),
            'question': str(row.get('question', '')) if pd.notna(row.get('question')) else '',
            'answer': str(row.get('answer', ''))
        }
        data.append(entry)
    print(f'Loaded {len(data)} examples')
    return data

# Load Data
print("Loading data...")
try:
    data = pd.read_csv(DATA_PATH)
except FileNotFoundError:
    print(f"Error: {DATA_PATH} not found. Please provide the dataset.")
    exit(1)

train_df, test_df = train_test_split(data, test_size=0.1, random_state=42)

train_dataset = Dataset.from_pandas(train_df)
eval_dataset = Dataset.from_pandas(test_df)
print("Training Dataset:", train_dataset)

# Load Model
print(f"Loading model: {MODEL_NAME}")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    attn_implementation="flash_attention_2",
    max_seq_length=256,
    dtype=torch.float16,
    load_in_4bit=True,
    token=None,  
)

print('✅ Model Loaded')

# Configure Tokenizer
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# LoRA Configuration
model = FastLanguageModel.get_peft_model(
    model,
    r=64,
    lora_alpha=128,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
    lora_dropout=0.1,
    bias="none",
    use_gradient_checkpointing=True,
)

# Text Formatting Functions
def format_prompt(entry):
    instruction = entry.get("instruction", "")
    question = entry.get("question", "")
    answer = entry.get("answer", "")

    instruction_text = (
        "أجب عن السؤال التالي بدقة كأنك معلم لغة عربية تجاوب أسئلة الطلاب وبناءً على ما يُطلب فيه فقط، "
        "مع الالتزام بموضوعه في قواعد اللغة العربية.\n"
        " إذا كان السؤال يتعلّق بشرح قاعدة نحوية، فاشرح القاعدة باختصار ووضوح.بامثلة \n"
        "وإذا كان السؤال يطلب الإعراب، فقم بإعراب الجملة كلمة بكلمة، ولا تخرج خارج سياق السؤال أو موضوعه في قواعد النحو.\n\n"
        "مثال:\n"
        "### instruction:\n"
        "اعرب الجملة التالية: سافر الطالب\n\n"
        "### answer:\n"
        "سافر: فعل ماضٍ مبني على الفتح\n"
        "الطالب: فاعل مرفوع وعلامة رفعه الضمة\n"
    )

    input_text = f"\n\n### question:\n{question}" if question else ""
    instruction = f"\n\n### instruction:\n{instruction}" if instruction else ""
    output_text = f"\n\n### answer:\n{answer}"

    return instruction_text + input_text + instruction + output_text

def preprocess_function(examples):
    inputs = []

    # Determine which columns are available
    question_column = None
    answer_column = None
    instruction_column = None

    for column in examples:
        if column.lower() in ['question', 'query', 'input', 'text', 'prompt']:
            question_column = column
        elif column.lower() in ['answer', 'response', 'output', 'completion']:
            answer_column = column
        elif column.lower() in ['instruction', 'instructions', 'task']:
            instruction_column = column

    # If question_column or answer_column are not found, use the first two columns
    if not question_column or not answer_column:
        columns = list(examples.keys())
        if len(columns) >= 2:
            question_column = columns[0]
            answer_column = columns[1]

    # Process each example
    for i in range(len(examples[question_column])):
        question = examples[question_column][i]
        answer = examples[answer_column][i]
        instruction = examples[instruction_column][i] if instruction_column else ""

        # Create formatted prompt
        prompt = f"سؤال: {question}\n"
        if instruction_column:
            prompt += f"تعليمات: {instruction}\n"
        prompt += "جواب:"

        # Encode full text for training
        full_text = f"{prompt} {answer}"

        # Tokenize
        encoded = tokenizer(full_text, padding=False, truncation=True, max_length=512)

        # Find the position where the answer starts
        prompt_tokens = tokenizer(prompt, add_special_tokens=False).input_ids
        prompt_length = len(prompt_tokens)

        # Create labels with -100 for parts we don't want to predict
        labels = [-100] * prompt_length + encoded["input_ids"][prompt_length:]

        # Handle potential mismatch in length
        if len(labels) < len(encoded["input_ids"]):
            labels = labels + [-100] * (len(encoded["input_ids"]) - len(labels))
        elif len(labels) > len(encoded["input_ids"]):
            labels = labels[:len(encoded["input_ids"])]

        inputs.append({
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "labels": labels
        })

    return {
        "input_ids": [x["input_ids"] for x in inputs],
        "attention_mask": [x["attention_mask"] for x in inputs],
        "labels": [x["labels"] for x in inputs]
    }

# Data Collator
data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    padding=True,
    max_length=512,
    pad_to_multiple_of=8,
    return_tensors="pt"
)

# Process Datasets
print("Processing datasets...")
train_dataset = train_dataset.map(
    preprocess_function,
    batched=True,
    remove_columns=train_dataset.column_names,
    desc="Processing training dataset"
)

eval_dataset = eval_dataset.map(
    preprocess_function,
    batched=True,
    remove_columns=eval_dataset.column_names,
    desc="Processing evaluation dataset"
)

# Training Arguments
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-5,
    weight_decay=0.01,
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    num_train_epochs=3,
    logging_steps=10,
    eval_steps=100,
    save_steps=100,
    save_total_limit=3,
    metric_for_best_model="eval_loss",
    fp16=True,
    gradient_checkpointing=True,
    report_to="none",
)

# Initialize Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=data_collator,
)

# Train
print("Starting training...")
trainer.train()

# Save Model
print(f"Saving model to {OUTPUT_DIR}")
model.save_model(OUTPUT_DIR)

# Inference Example
print("Running inference test...")
query = tokenizer("سؤال:ما هو تعريف همزة الوصل		.		\nجواب:", return_tensors="pt").to("cuda")
output = model.generate(**query, max_new_tokens=200, temperature=0.1, use_cache=True)
print(tokenizer.decode(output[0], skip_special_tokens=True))