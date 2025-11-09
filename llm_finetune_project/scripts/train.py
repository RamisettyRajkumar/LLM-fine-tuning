# train.py
# Example training script using Hugging Face Trainer + PEFT (LoRA)
import argparse
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, DataCollatorForLanguageModeling
from peft import get_peft_config, get_peft_model, LoraConfig, TaskType

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default='distilgpt2', help='Base model name')
    parser.add_argument('--train_file', type=str, default='data/customer_support_instructions.jsonl')
    parser.add_argument('--output_dir', type=str, default='models/finetuned')
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=5e-5)
    return parser.parse_args()

def main():
    args = parse_args()
    # Load dataset (jsonl of instruction/input/output). We will combine fields into a prompt + target.
    dataset = load_dataset('json', data_files=args.train_file, split='train')
    # Preprocess: convert to single text: "Instruction: ... \nResponse: ..."
    def format_example(ex):
        prompt = f"Instruction: {ex['instruction']}\nResponse:"
        return {'text': prompt + ' ' + ex['output']}
    dataset = dataset.map(format_example)
    # Tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model_name)
    # PEFT LoRA config
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=8,
        lora_alpha=32,
        lora_dropout=0.1
    )
    model = get_peft_model(model, peft_config)
    # Tokenize
    def tokenize_fn(ex):
        return tokenizer(ex['text'], truncation=True, max_length=512)
    tokenized = dataset.map(tokenize_fn, batched=True, remove_columns=dataset.column_names)
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    training_args = TrainingArguments(
    output_dir=args.output_dir,
    per_device_train_batch_size=args.batch_size,
    num_train_epochs=args.epochs,
    learning_rate=args.lr,
    fp16=False,
    logging_steps=10,
    save_steps=500  # saves model every 500 steps
)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
        data_collator=data_collator,
        tokenizer=tokenizer
    )
    trainer.train()
    trainer.save_model(args.output_dir)

if __name__ == '__main__':
    main()
