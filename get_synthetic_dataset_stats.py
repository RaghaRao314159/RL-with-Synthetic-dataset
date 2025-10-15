import json

def print_divider():
    print("=" * 50)

def print_subdivider():
    print("-" * 50)

# open up synthetic dataset posneg.jsonl abd ge the mean length of all articles, positive and negative examples
filename = 'synthetic_data_POSNEG.jsonl'

article_lengths = []
positive_lengths = []
negative_lengths = []

with open(filename, 'r') as f:
    for line in f:
        data = json.loads(line)
        # Extract article text after instruction and two newlines
        prompt = data['conversations'][0]['prompt']
        article = prompt.split('\n\n', 1)[-1]
        positive = data['conversations'][1]['chosen']
        negative = data['conversations'][2]['rejected']
        article_lengths.append(len(article))
        positive_lengths.append(len(positive))
        negative_lengths.append(len(negative))

def mean(lst):
    return sum(lst) / len(lst) if lst else 0

# POSNEG dataset stats
print_divider()
print("Synthetic Dataset: POSITIVE-NEGATIVE (for ORPO/DPO)")
print_divider()
print(f"{'Mean article length:':35} {mean(article_lengths):8.2f}")
print(f"{'Mean positive example length:':35} {mean(positive_lengths):8.2f}")
print(f"{'Mean negative example length:':35} {mean(negative_lengths):8.2f}")
print_subdivider()
print(f"{'Compression Ratios:':35}")
compression_ratios_pos = [a/p if p > 0 else 0 for a, p in zip(article_lengths, positive_lengths)]
compression_ratios_neg = [a/n if n > 0 else 0 for a, n in zip(article_lengths, negative_lengths)]
print(f"  {'Article / Positive summary:':31} {mean(compression_ratios_pos):8.2f}")
print(f"  {'Article / Negative summary:':31} {mean(compression_ratios_neg):8.2f}")
print_divider()

# Now compute stats for synthetic_data.jsonl (article + summary only)
filename2 = 'synthetic_data.jsonl'
article_lengths2 = []
summary_lengths2 = []

with open(filename2, 'r') as f:
    for line in f:
        data = json.loads(line)
        # Article is in data['conversations'][0]['content'] after instruction and two newlines
        prompt = data['conversations'][0]['content']
        article = prompt.split('\n\n', 1)[-1]
        summary = data['conversations'][1]['content']
        article_lengths2.append(len(article))
        summary_lengths2.append(len(summary))

# Article+summary dataset stats
print("Synthetic Dataset: ARTICLE + SUMMARY (for GRPO)")
print_divider()
print(f"{'Mean article length:':35} {mean(article_lengths2):8.2f}")
print(f"{'Mean summary length:':35} {mean(summary_lengths2):8.2f}")
print_subdivider()
print(f"{'Compression Ratio:':35}")
compression_ratios_summary = [a/s if s > 0 else 0 for a, s in zip(article_lengths2, summary_lengths2)]
print(f"  {'Article / Summary:':31} {mean(compression_ratios_summary):8.2f}")
print_divider()


