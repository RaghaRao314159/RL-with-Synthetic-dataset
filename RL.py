#!/usr/bin/env python
# coding: utf-8

# In[ ]:


from unsloth import FastLanguageModel, is_bfloat16_supported
import torch
from datasets import load_dataset
from rouge_score import rouge_scorer
from trl import ORPOConfig, ORPOTrainer, GRPOConfig, GRPOTrainer, DPOConfig, DPOTrainer

# Enable reward modelling stats
from unsloth import PatchDPOTrainer
import matplotlib.pyplot as plt
import wandb


# In[2]:


import os
import random
import numpy as np
# os.environ["OMP_NUM_THREADS"] = "16"
# os.environ["MKL_NUM_THREADS"] = "16"
# os.environ["TOKENIZERS_PARALLELISM"] = "true"   # HF tokenizer parallelism

# torch.set_num_interop_threads(16)


# ---
# ## Define constants

# In[3]:

from huggingface_hub import login
HUGGINGFACE_TOKEN = "VALID-KEY-HERE"
login(HUGGINGFACE_TOKEN)

# base model(finetuned by unsloth)
BASE_HUGGINGFACE_DIRECTORY = "unsloth"
BASE_MODEL = "Qwen3-0.6B"

# hyperparameters------------------
# model architecture
MAX_SEQ_LENGTH = 1024
LORA_RANK = 16

# training
TRAINSET_SIZE = 1500
TESTSET_SIZE = 32
EPOCHS = 12

# reward function
REWARD_WEIGHTS = [0.25, 0.75]

# RL algorithm
AVAILABLE_ALGORITHMS = ["GRPO", "ORPO", "DPO"]
ALGORITHM = AVAILABLE_ALGORITHMS[0]

# Save model
SAVE_MODEL_NAME = "qwen_grpo"
# SAVE_MODEL_NAME = "qwen_orpo"
# SAVE_MODEL_NAME = "qwen_sft"
# SAVE_MODEL_NAME = "qwen_dpo"
SAVE_HUGGINGFACE_DIRECTORY = "RaghavendraSqwish"

EXPERIMENT_DESCRIPTION = "weighted_rewards_0.25-0.75"
# EXPERIMENT_DESCRIPTION = "hard_rewards"

WANDB_API_KEY_SQWISH = "VALID-KEY-HERE"
WANDB_API_KEY_RAGHAVENDRA = "VALID-KEY-HERE"
REPORT = "wandb"
wandb.login(key=WANDB_API_KEY_RAGHAVENDRA)

# ---
# ## Define base model

# In[ ]:


model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = f"{BASE_HUGGINGFACE_DIRECTORY}/{BASE_MODEL}",
    max_seq_length = MAX_SEQ_LENGTH,
    load_in_4bit = False, # False for LoRA 16bit
    fast_inference = True, # Enable vLLM fast inference
    max_lora_rank = LORA_RANK,
    gpu_memory_utilization = 0.35, # Reduce if out of memory
)

# 2) Monkey-patch the tokenizer’s chat template so it never inserts reasoning
orig_apply = tokenizer.apply_chat_template
def apply_no_think(messages, **kwargs):
    return orig_apply(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,      # ← hard-disable chain-of-thought
        **{k: v for k, v in kwargs.items() if k not in ("tokenize","add_generation_prompt")}
    )
tokenizer.apply_chat_template = apply_no_think

model = FastLanguageModel.get_peft_model(
    model,
    r = LORA_RANK, # Choose any number > 0 ! Suggested 8, 16, 32, 64, 128
    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ], # Remove QKVO if out of memory
    lora_alpha = LORA_RANK,
    use_gradient_checkpointing = "unsloth", # Enable long context finetuning
    random_state = 3407,
)


# ---
# ## Define dataset

# In[ ]:


from datasets import load_dataset

if ALGORITHM == "GRPO":
    dataset_original = load_dataset("json", data_files="synthetic_data.jsonl", split="train")  
    def formatting_prompts_func(example):
        return {
            "prompt": [
                {"role": "user", "content": example["conversations"][0]["content"]}
            ],
            "answer": example["conversations"][1]["content"]
        }
        
elif ALGORITHM in ["ORPO", "DPO"]:
    dataset_original = load_dataset("json", data_files="synthetic_data_POSNEG.jsonl", split="train")
    def formatting_prompts_func(example):
        return {
            "prompt": example["conversations"][0]["prompt"],
            "chosen": example["conversations"][1]["chosen"],
            "rejected": example["conversations"][2]["rejected"]
        }

if TRAINSET_SIZE < len(dataset_original):
    dataset_split = dataset_original.select(range(TRAINSET_SIZE)).train_test_split(test_size=0.1, seed=42)
else:
    dataset_split = dataset_original.train_test_split(test_size=TESTSET_SIZE, seed=42)

print(dataset_split)
dataset_mapped = dataset_split.map(formatting_prompts_func, remove_columns=["conversations"])
print(dataset_mapped)


# In[ ]:


# define, for each algorithm, how to pull out each text field
accessors = {
    "GRPO": {
        "prompt":  lambda x: x["prompt"][0]["content"],
        "answer":  lambda x: x["answer"],
    },
    "ORPO": {
        "prompt":   lambda x: x["prompt"],
        "chosen":   lambda x: x["chosen"],
        "rejected": lambda x: x["rejected"],
    },
}

# pick the right fields for this run
fields = accessors[ALGORITHM]

def compute_and_print_stats(name, fn):
    # first example
    sample = fn(dataset_mapped["train"][0])
    print(f"Number of words in {name}:",  len(sample.split()))
    print(f"Token count in {name}:",      len(tokenizer.encode(sample)))
    print()

    # collect across the whole train set
    all_texts    = [fn(item) for item in dataset_mapped["train"]]
    word_lengths = [len(txt.split())         for txt in all_texts]
    tok_lengths  = [len(tokenizer.encode(txt)) for txt in all_texts]

    print(f"Max {name} length in words:   {max(word_lengths)}")
    print(f"Min {name} length in words:   {min(word_lengths)}")
    print(f"Max {name} length in tokens:  {max(tok_lengths)}")
    print(f"Min {name} length in tokens:  {min(tok_lengths)}")
    print("-" * 40)

# drive it
for field_name, accessor_fn in fields.items():
    compute_and_print_stats(field_name, accessor_fn)


# ---
# ## Train model

# In[7]:


def reward_summaryVsummary(completions, answer, **kwargs):
    # ORPO returns 8 completions for the same 8 answers
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    return [scorer.score(completion[0]['content'], ans)['rougeL'].fmeasure for completion, ans in zip(completions, answer)]

def reward_articleVsummary(prompts, completions, **kwargs):
    # ORPO returns 8 completions for the same 8 answers
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    return [scorer.score(completion[0]['content'], prompt[0]['content'])['rougeL'].fmeasure for prompt, completion in zip(prompts, completions)]

def reward_tradeoff(prompts, completions, **kwargs):
    rewards = []
    rewards_summary = reward_articleVsummary(prompts, completions)
    for prompt, completion, reward_summary in zip(prompts, completions, rewards_summary):
        length_ratio = len(completion[0]['content']) / len(prompt[0]['content'])
        rewards.append(reward_summary * REWARD_WEIGHTS[0] - length_ratio * REWARD_WEIGHTS[1])
    return rewards

def reward_hard(prompts, completions, **kwargs):
    rewards = []
    for prompt, completion in zip(prompts, completions):
        length_ratio = len(completion[0]['content']) / len(prompt[0]['content'])
        if length_ratio > 0.3 or length_ratio < 0.1:
            rewards.append(-1)
        else:
            rewards.append(0)
    return rewards

def reward_hard_soft(prompts, completions, **kwargs):
    rewards = []
    rewards_summary = reward_articleVsummary(prompts, completions)
    for prompt, completion, reward_summary in zip(prompts, completions, rewards_summary):
        length_ratio = len(completion[0]['content']) / len(prompt[0]['content'])
        if length_ratio > 0.3 or length_ratio < 0.1:
            rewards.append(reward_summary - 1)
        else:
            rewards.append(reward_summary)
    return rewards


# In[8]:


if ALGORITHM == "GRPO":
    training_args = GRPOConfig(
        use_vllm = True, # use vLLM for fast inference!
        learning_rate = 5e-6,
        adam_beta1 = 0.9,
        adam_beta2 = 0.99,
        weight_decay = 0.1,
        warmup_ratio = 0.1,
        lr_scheduler_type = "cosine",
        optim = "adamw_8bit",
        per_device_train_batch_size = 64,
        gradient_accumulation_steps = 4, # Increase to 4 for smoother training
        num_generations = 8, # Decrease if out of memory
        logging_steps = 4,
        bf16 = is_bfloat16_supported(),
        fp16 = not is_bfloat16_supported(),
        max_prompt_length = 300,
        max_completion_length = 100,
        num_train_epochs = EPOCHS,
        # max_steps = 250,
        save_steps = 250,
        max_grad_norm = 0.1,
        report_to = [REPORT], # Can use Weights & Biases
        output_dir = "outputs",
        # dataloader_num_workers = 16, 
        # dataloader_pin_memory         = True, # speed up host→GPU copies
        # dataloader_prefetch_factor    = 2,    # let each worker prefetch 2 batches
        # dataloader_persistent_workers = True, 
    )
    
    trainer = GRPOTrainer(
        model = model,
        processing_class = tokenizer,
        reward_funcs = [
            reward_tradeoff
        ],
        args = training_args,
        train_dataset = dataset_mapped["train"],
        # eval_dataset = dataset_mapped["test"],
    )

elif ALGORITHM == "ORPO":
    PatchDPOTrainer()
    training_args = ORPOConfig(
        max_length = MAX_SEQ_LENGTH,
        max_prompt_length = 350,
        max_completion_length = 150,
        per_device_train_batch_size = 4,
        gradient_accumulation_steps = 4,
        beta = 0.1,
        # ── NEW: evaluation settings ──────────────────────────────
        eval_strategy          = "steps",    # or "steps"
        eval_steps             = 1,        # only needed if eval. strategy="steps"
        # save_strategy          = "steps",    # so you can inspect best checkpoints
        load_best_model_at_end = True,
        # metric_for_best_model  = "eval_loss",
        greater_is_better      = False,
        # ───────────────────────────────────────────────────────────
        logging_steps = 1,
        optim = "adamw_8bit",
        lr_scheduler_type = "linear",
        # max_steps = 30,
        num_train_epochs = EPOCHS,
        fp16 = not is_bfloat16_supported(),
        bf16 = is_bfloat16_supported(),
        output_dir = "outputs",
        report_to = "none" # Use this for WandB etc
    )
    
    trainer = ORPOTrainer(
        model = model,
        processing_class = tokenizer,
        args = training_args,
        train_dataset = dataset_mapped["train"],
        eval_dataset = dataset_mapped["test"],
    )

elif ALGORITHM == "DPO":
    training_args = DPOConfig(
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        warmup_ratio = 0.1,
        num_train_epochs = EPOCHS,
        learning_rate = 5e-6,
        fp16 = not is_bfloat16_supported(),
        bf16 = is_bfloat16_supported(),
        logging_steps = 1,
        optim = "adamw_8bit",
        weight_decay = 0.0,
        lr_scheduler_type = "linear",
        seed = 42,
        output_dir = "outputs",
        report_to = "none", # Use this for WandB etc
        max_prompt_length = 350,
        max_completion_length = 150,
        max_length = MAX_SEQ_LENGTH
    )
    
    trainer = DPOTrainer(
        model = model,
        ref_model = None,
        args = training_args,
        train_dataset = dataset_mapped["train"],
        processing_class = tokenizer,
    )


# In[ ]:

wandb.init(project="RaghavendraSqwish",
           name=f"{SAVE_MODEL_NAME}_rank{LORA_RANK}_epochs{EPOCHS}_{EXPERIMENT_DESCRIPTION}")
trainer.train()


# In[ ]:


# 2) Grab the full history of logs
logs = trainer.state.log_history

# save the logs in a csv file
import pandas as pd
df = pd.DataFrame(logs)
df.to_csv(f"experiments/logs_{SAVE_MODEL_NAME}_rank{LORA_RANK}_epochs{EPOCHS}_{EXPERIMENT_DESCRIPTION}.csv", index=False)


# In[ ]:


# 3) Pull out the step-wise losses
#    (these dicts have keys like 'step', 'loss', 'learning_rate', and, on eval, 'eval_loss')
train_steps = [x["step"] for x in logs if "loss" in x and "eval_loss" not in x]
train_losses = [x["loss"] for x in logs if "loss" in x and "eval_loss" not in x]

if ALGORITHM in ["ORPO", "DPO"]:
    eval_steps = [x["step"] for x in logs if "eval_loss" in x]
    eval_losses = [x["eval_loss"] for x in logs if "eval_loss" in x]

elif ALGORITHM == "GRPO":
    rewards = [x["reward"] for x in logs if "reward" in x]
    rewards_running_avg = [sum(rewards[i:i+100])/100 for i in range(len(rewards))]

# 4) Plot with matplotlib

# Each epoch, which is a multiple of 34 steps, is indicated on the plot by shading the area between the vertical lines
# exclude these vertical lines from the legend
plt.axvspan(0, 34, color='b', alpha=0.1)
plt.axvspan(34, 68, color='r', alpha=0.1)
plt.axvspan(68, 102, color='g', alpha=0.1)

# Plot a running average of the loss
train_losses_running_avg = [sum(train_losses[i:i+100])/100 for i in range(len(train_losses))]
plt.plot(train_steps, train_losses_running_avg, label="train loss")

if ALGORITHM in ["ORPO", "DPO"]:
    plt.plot(eval_steps,  eval_losses,  label="eval loss")
# plt.axvline(x=34, color='r', linestyle='--')
# plt.axvline(x=68, color='r', linestyle='--')
# plt.axvline(x=102, color='r', linestyle='--')
plt.xlabel("global step")
plt.ylabel("loss")
plt.legend()
if ALGORITHM == "GRPO":
    plt.title("Training loss")
else:
    plt.title("Training & Validation Loss")
plt.grid(True)

plt.savefig(f"experiments/loss_{SAVE_MODEL_NAME}_rank{LORA_RANK}_epochs{EPOCHS}_{EXPERIMENT_DESCRIPTION}.png")

if ALGORITHM == "GRPO":
    plt.figure()
    plt.plot(rewards_running_avg,  label="rewards")
    plt.title("Training rewards")
    plt.savefig(f"experiments/rewards_{SAVE_MODEL_NAME}_rank{LORA_RANK}_epochs{EPOCHS}_{EXPERIMENT_DESCRIPTION}.png")


# ---
# ## Save model

# In[ ]:


# model.save_lora("grpo_saved_lora")
model.push_to_hub_merged(f"{SAVE_HUGGINGFACE_DIRECTORY}/{SAVE_MODEL_NAME}_rank{LORA_RANK}_{EXPERIMENT_DESCRIPTION}", tokenizer, save_method = "merged_16bit", token=HUGGINGFACE_TOKEN)

