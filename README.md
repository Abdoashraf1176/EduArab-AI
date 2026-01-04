# Arabic Grammar QA Fine-tuning

This project contains code to fine-tune the [Fanar-1-9B-Instruct](https://huggingface.co/QCRI/Fanar-1-9B-Instruct) model on an Arabic Q&A dataset, specifically focused on Arabic grammar explanations.

## Technologies Used

This project leverages several state-of-the-art libraries and techniques for efficient large language model fine-tuning:

### 1. **Unsloth**
We use [Unsloth](https://github.com/unslothai/unsloth), an optimized library that accelerates the fine-tuning of Llama and Mistral based models. It provides:
- **Faster Training**: Up to 2x faster training speeds compared to standard Hugging Face implementations.
- **Memory Efficiency**: Significantly reduces memory usage, allowing for larger batch sizes or longer context windows on consumer GPUs.
- **Optimized Kernels**: Custom Triton kernels for LoRA, RoPE, and other components.

### 2. **QLoRA (Quantized Low-Rank Adaptation)**
To make fine-tuning feasible on limited hardware (like Colab GPUs), we employ QLoRA via `bitsandbytes` and `peft`:
- **4-bit Quantization**: The base model (Fanar-1-9B) is loaded in 4-bit precision to minimize VRAM usage while maintaining performance.
- **LoRA**: Instead of training all model parameters, we train efficient low-rank adapter layers (`r=64`, `alpha=128`) injected into the attention and feed-forward modules (`q_proj`, `k_proj`, `v_proj`, `o_proj`, etc.).

### 3. **Hugging Face Ecosystem**
- **Transformers**: For model loading, tokenization, and the training loop (`Trainer` API).
- **Datasets**: For efficient data loading and preprocessing.
- **PEFT (Parameter-Efficient Fine-Tuning)**: For managing the LoRA adapters.
- **TRL (Transformer Reinforcement Learning)**: Although primarily for RLHF, we use compatible components for SFT (Supervised Fine-Tuning).
- **Flash Attention 2**: Utilized for faster exact attention computation.

### 4. **Base Model: Fanar-1-9B-Instruct**
Developed by QCRI, this is a powerful Arabic-centric Large Language Model. We fine-tune it further on a specific prompt structure to act as an Arabic grammar teacher.

## Files

- `edu_arab_ai.py`: Python script for training the model.
- `edu_arab_ai.ipynb`: Jupyter Notebook version of the training script.

## Setup

1. **Install Dependencies:**

   You can install the required packages using pip:

   ```bash
   pip install unsloth "xformers<0.0.27" "trl<0.9.0" peft accelerate bitsandbytes
   ```

2. **Prepare Data:**

   Ensure that your dataset file `arabic_qa_with_instructions.csv` is placed in the same directory as the script/notebook.
   The CSV should contain columns for `question`, `answer`, and optionally `instruction`.

## Usage

### Run Python Script

```bash
python edu_arab_ai.py
```

### Run Notebook

Open `edu_arab_ai.ipynb` in Jupyter Lab, Jupyter Series, or VS Code and run the cells sequentially.

## Model Details

- **Base Model:** `QCRI/Fanar-1-9B-Instruct`
- **Method:** LoRA (r=64, alpha=128)
- **Quantization:** 4-bit
