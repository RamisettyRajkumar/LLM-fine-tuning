# prepare_data.py (fixed for UTF-8 encoding on Windows)
import argparse, json, random
from pathlib import Path

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--input', default='data/customer_support_instructions.jsonl')
    p.add_argument('--train_out', default='data/train.jsonl')
    p.add_argument('--val_out', default='data/val.jsonl')
    p.add_argument('--val_frac', type=float, default=0.05)
    return p.parse_args()

def main():
    args = parse_args()
    items = []
    with open(args.input, 'r', encoding='utf-8') as f:
        for line in f:
            items.append(json.loads(line))
    random.shuffle(items)
    n_val = max(1, int(len(items) * args.val_frac))
    val = items[:n_val]
    train = items[n_val:]
    Path(args.train_out).write_text('\n'.join(json.dumps(x, ensure_ascii=False) for x in train), encoding='utf-8')
    Path(args.val_out).write_text('\n'.join(json.dumps(x, ensure_ascii=False) for x in val), encoding='utf-8')
    print(f'Wrote {len(train)} train and {len(val)} val examples.')

if __name__ == '__main__':
    main()
