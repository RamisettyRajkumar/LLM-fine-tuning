# LLM Fine-Tuning Project — Customer Support Assistant

**Repository contents**
- data/: sample jsonl dataset (customer support instruction-response pairs)
- scripts/prepare_data.py: create train/val splits
- scripts/train.py: example training script using Hugging Face + PEFT (LoRA)
- scripts/evaluate.py: simple BLEU/ROUGE evaluation script
- demo/inference_gradio.py: Gradio demo for inference
- requirements.txt
- report.txt (short report)

## Objective
Fine-tune a small open-source language model (distilgpt2) for a domain-specific text generation task (customer support replies).

## Quick start (English)
1. Create and activate a Python environment (recommended: conda or venv).
   ```bash
   python -m venv venv
   source venv/bin/activate    # on Windows use `venv\Scripts\activate`
   pip install -r requirements.txt
   ```
2. Prepare data splits:
   ```bash
   python scripts/prepare_data.py --input data/customer_support_instructions.jsonl
   ```
3. Train (example):
   ```bash
   python scripts/train.py --model_name distilgpt2 --train_file data/train.jsonl --output_dir models/finetuned --epochs 1 --batch_size 4
   ```
   Notes:
   - For efficiency use PEFT/LoRA (script included).
   - On GPUs, set `fp16=True` in training args for speed (and enable accelerate).
4. Evaluate:
   - Generate predictions from the model (you can write a small script to load model and generate).
   - Use `python scripts/evaluate.py --val_file data/val.jsonl --pred_file predictions.txt`
5. Run demo:
   ```bash
   python demo/inference_gradio.py
   ```
   Open the Gradio link and test.


   ```

## Files to inspect
- `data/customer_support_instructions.jsonl` — original sample dataset (~1200 examples).
- `scripts/train.py` — demonstrates tokenization, LoRA config, and Trainer usage.
- `demo/inference_gradio.py` — simple interactive demo using base or finetuned model.

## Deliverables (what's included)
1. Code repository (this zip) — clear folder structure and requirements.txt.
2. Trained model checkpoint — *not included* due to size, but scripts save to `models/finetuned`.
3. Short report — `report.txt`.

## Future improvements
- Use a larger base model (e.g., GPT-2 medium/large or Llama variants) if resources permit.
- Use `accelerate` for distributed multi-GPU training.
- Use more diverse real-world datasets (Hugging Face customer support datasets).
- Add instruction-tuning format (e.g., with system/user/assistant tags), better prompt templates, and RLHF pipeline for higher quality.

## Notes & Tips
- Always monitor GPU memory. Use smaller batch sizes or gradient accumulation.
- PEFT/LoRA allows fine-tuning large models with much smaller GPU RAM.
- Save model checkpoints frequently.

