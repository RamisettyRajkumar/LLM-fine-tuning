# evaluate.py
# Simple evaluation using BLEU and ROUGE on validation dataset
import argparse, json
from nltk.translate.bleu_score import sentence_bleu
from rouge_score import rouge_scorer

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--val_file', default='data/val.jsonl')
    p.add_argument('--pred_file', default=None)
    return p.parse_args()

def main():
    args = parse_args()
    refs = []
    preds = []
    with open(args.val_file, 'r', encoding='utf-8') as f:
        for line in f:
            obj = json.loads(line)
            refs.append(obj['output'])
    if args.pred_file:
        with open(args.pred_file,'r',encoding='utf-8') as f:
            for line in f:
                preds.append(line.strip())
    else:
        # If no pred file provided, print a few qualitative examples
        for i in range(min(5, len(refs))):
            print('REF:', refs[i])
        return
    # Compute BLEU and ROUGE
    bleu_scores = []
    scorer = rouge_scorer.RougeScorer(['rouge1','rougeL'], use_stemmer=True)
    rouge1 = []
    rougeL = []
    for r,p in zip(refs, preds):
        bleu_scores.append(sentence_bleu([r.split()], p.split()))
        sc = scorer.score(r,p)
        rouge1.append(sc['rouge1'].fmeasure)
        rougeL.append(sc['rougeL'].fmeasure)
    import statistics
    print('BLEU (mean):', statistics.mean(bleu_scores))
    print('ROUGE-1 (mean):', statistics.mean(rouge1))
    print('ROUGE-L (mean):', statistics.mean(rougeL))

if __name__ == '__main__':
    main()
