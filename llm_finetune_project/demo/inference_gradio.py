# inference_gradio.py
import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_name = 'distilgpt2'  # replace with your fine-tuned checkpoint path for local inference

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

def generate_response(prompt):
    input_ids = tokenizer(prompt, return_tensors='pt').input_ids
    gen = model.generate(input_ids, max_new_tokens=150, do_sample=True, top_k=50, top_p=0.95)
    return tokenizer.decode(gen[0], skip_special_tokens=True)

def build_prompt(instruction):
    return f"Instruction: {instruction}\nResponse:"

with gr.Blocks() as demo:
    gr.Markdown('# Customer Support Assistant (Demo)')
    inp = gr.Textbox(lines=2, placeholder='Type customer question here...')
    out = gr.Textbox(lines=8)
    btn = gr.Button('Generate')
    btn.click(lambda x: generate_response(build_prompt(x)), inp, out)

if __name__ == '__main__':
    demo.launch()
