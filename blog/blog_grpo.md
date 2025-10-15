# LLM Training with GRPO 

## What we'll cover
- [Choice of Model](#choice-of-model)
- [Loading the Dataset](#loading-the-dataset)
- [Group Relative Policy Optimization](#group-relative-policy-optimization)
- [Odds Ratio Policy Optimization](#odds-ratio-policy-optimization)
## Using Unsloth
```python
import os
if "COLAB_" not in "".join(os.environ.keys()):
    !pip install unsloth vllm
else:
    # [NOTE] Do the below ONLY in Colab! Use [[pip install unsloth vllm]]
    !pip install --no-deps unsloth vllm==0.8.5.post1
    import sys, re, requests; modules = list(sys.modules.keys())
    for x in modules: sys.modules.pop(x) if "PIL" in x or "google" in x else None
    !pip install --no-deps bitsandbytes accelerate xformers==0.0.29.post3 peft trl triton cut_cross_entropy unsloth_zoo
    !pip install sentencepiece protobuf "datasets>=3.4.1" huggingface_hub hf_transfer
    
    # vLLM requirements - vLLM breaks Colab due to reinstalling numpy
    f = requests.get("https://raw.githubusercontent.com/vllm-project/vllm/refs/heads/main/requirements/common.txt").content
    with open("vllm_requirements.txt", "wb") as file:
        file.write(re.sub(rb"(transformers|numpy|xformers)[^\n]{1,}\n", b"", f))
    !pip install -r vllm_requirements.txt
```
```python
# training model
from unsloth import FastLanguageModel, is_bfloat16_supported
import torch
from datasets import load_dataset
from rouge_score import rouge_scorer
from trl import GRPOConfig, GRPOTrainer

# Enable reward modelling stats
import matplotlib.pyplot as plt
import wandb
import random
import numpy as np
```

## Choice of Model
The best models now are "thinking" models that perform long chain-of-thought reasoning before answering. There are many tutorials that run trhough how these models can be trained but there is a lack of a guide on how to use the best models available while desabling chain-of-thought. In this blog, i explore the use of Qwen3, the latest model series from Alibaba, with "think" disabled.

Chain-of-thought is usually disabled on the tokenizer's chat template. This is shown in the next section where the model and the tokenizer are initialised. 

### Why disable "Think"?
Essentially, for speed. For multiple applications, users/clients require quick responses. To ensure the quality of the response remains high, we will have to rely on the latest generation of models, which all mostly have "think" baked into their response formats. Therefore, this guide will prove useful in various such scenarios. Qwen has been performing really well on HuggingFace LLM Leaderboard so it is worthwhile exploring. 

### Base Model
I have finetuned the [Qwen3-0.6B instruct model](https://huggingface.co/unsloth/Qwen3-0.6B) which I will refer to as the base model in this blog. In technical terms, this model is not a pretrained base model but an already finetuned instruct model. Finetuning a pretrained base model such as Qwen3-0.6B will require a lot of data and time as the pretrained model, not surprisingly, merely predicts the next token and does not follow instructions. 
```python
 model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = f"{BASE_HUGGINGFACE_DIRECTORY}/{BASE_MODEL}",
    max_seq_length = MAX_SEQ_LENGTH,
    load_in_4bit = False, # False for LoRA 16bit
    fast_inference = True, # Enable vLLM fast inference
    max_lora_rank = LORA_RANK, # 8, 16, 32, ... (the learger the rank, the more memory it uses)
    gpu_memory_utilization = 0.2, # Reduce if out of memory
)

# Disable "think" by monkey-patching the tokenizer’s chat template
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
    lora_alpha = LORA_RANK, # scaling parameter for delta W (LoRA) = alpha/rank ---> set same as rank so no need to retune for different rank
    use_gradient_checkpointing = "unsloth", # Enable long context finetuning
    random_state = 3407,
)                           
```

## Loading the Dataset
GRPO requires a dataset to contain a prompt ans answer field. Most datasets will not be in this format. You can map the dataset you use into this format using a formatting function.

```python
# format of my original synthetic dataset: 
# {"conversations": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]}
# {"conversations": [{"role": "user", "content": prompt2}, {"role": "assistant", "content": answer2}]} ...
dataset_original = load_dataset("json", data_files="synthetic_data.jsonl", split="train")  
def formatting_prompts_func(example):
    return {
        "prompt": [
            {"role": "user", "content": example["conversations"][0]["content"]}
        ],
        "answer": example["conversations"][1]["content"]
    }
TESTSET_SIZE = 32
dataset_split = dataset_original.train_test_split(test_size=TESTSET_SIZE, seed=42)
dataset_mapped = dataset_split.map(formatting_prompts_func, remove_columns=["conversations"])
```

## Group Relative Policy Optimization
### Introduction
**Group Relative Policy Optimization** is a variant of Proximal Policy Optimization (PPO) that eliminates the need for a separate value (critic) network by estimating the baseline from a group of sampled outputs. This reduces memory overhead while leveraging the comparative nature of reward models.

![ppo](ppo.png)
![grpo](grpo.png)



The GRPO loss is defined as an expectation over all prompts in dataset and all possible outputs resulting from these prompts:  

$$
J_{\text{GRPO}}(\theta)
= \mathbb{E}_{\substack{q \sim \mathcal{D} \\ \{o_i\}_{i=1}^{G} \sim \pi_{\theta_{\text{old}}}(O|q)}} \left[
    \frac{1}{G} \sum_{i=1}^{G} \frac{1}{|o_i|} \sum_{t=1}^{|o_i|}
    \min \left( r_{i,t}(\theta) \, \hat{A}_{i,t}, \,
               \text{clip}(r_{i,t}(\theta), 1 - \epsilon, 1 + \epsilon) \, \hat{A}_{i,t} \right)
\right]
-\beta \, D_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})
$$

$$
r_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})} \quad \text{(Likelihood ratio)}
$$

$$
\hat{A}_{i,t} = \frac{R_i - \text{mean}\left( \{R_i\}_{i=1}^{G} \right)}{\text{std}\left( \{R_i\}_{i=1}^{G} \right)} \quad \text{(Advantage)}
$$

### Implementation of loss with trl
In practice, the GRPO loss cannot be computed directly as the expectation over the dataset is intractable. Instead, we can use a Monte Carlo estimate of the expectation.

**Tradtional GRPO Loss** \
The loss is instead calculated as an average over a mini-batch of prompts and outputs:
$$
\mathcal{L}_{\mathrm{GRPO}} = 
\frac{1}{|Batch|} \displaystyle\sum_{b=1}^{|Batch|} \frac{\displaystyle\sum_{t=1}^{|Tokens|} \ell_t \,\odot\, m_t}
     {\displaystyle\max\left(1,\,\sum_{t=1}^{|Tokens|} m_t \right)}
$$
***Issues***
This loss is normalised over the output sequence length (number of tokens in the output). This encourages the model to pick shorter outputs with a higher advantage over longer outputs with lower advantage. 
- Short, high-value snippets get over-emphasized.
- Longer, more nuanced outputs get penalized.

This is also known as the "Length Bias" problem in GRPO

**BNPO (batch‐normalized per active token)** \
The BNPO loss is normalised over the number of active tokens in the batch. This is a more stable loss that does not suffer from the length bias problem.
$$
\mathcal{L}_{\mathrm{BNPO}} = 
\frac{\displaystyle\sum_{b=1}^{|Batch|}\displaystyle\sum_{t=1}^{|Tokens|} \ell_t \,\odot\, m_t}
     {\displaystyle\max\left(1,\, \displaystyle\sum_{b=1}^{|Batch|}\sum_{t=1}^{|Tokens|} m_t \right)}
$$

Here is the python code for setting up the GRPO loss with trl:
```python
training_args = GRPOConfig(
        use_vllm = True, # use vLLM for fast inference!
        learning_rate = 5e-6, # learning rate for gradient descent
        adam_beta1 = 0.9, # beta1 for adamw optimizer
        adam_beta2 = 0.99, # beta2 for adamw optimizer
        weight_decay = 0.1, # weight decay for adamw optimizer
        warmup_ratio = 0.1, # Gradually increases learning rate at the start
        lr_scheduler_type = "cosine", # After warmup, does cosine annealing on learning rate
        optim = "adamw_8bit", # Quantisation of adam update steps. This is fine and doesnt have huge impact on accuracy
        per_device_train_batch_size = 64, # batch size per device
        gradient_accumulation_steps = 4, # effective batch size is 256 = 64 * 4
        num_generations = 8, # Number of outputs that GRPO produces to estimate the advantage
        logging_steps = 4, # log every 4 steps
        bf16 = is_bfloat16_supported(), # use bfloat16 for faster training
        fp16 = not is_bfloat16_supported(), # if bf16 is not supported, use fp16
        max_prompt_length = 300, # max length of the prompt
        max_completion_length = 100, # max length of the completion
        num_train_epochs = 3, # number of times to train over whole dataset
        # max_steps = 250, # max number of steps
        save_steps = 250, # save every 250 steps
        max_grad_norm = 0.1, # max gradient norm clipping to prevent exploding gradients
        report_to = "none", # Can use Weights & Biases
        output_dir = "outputs",
        loss_type = "bnpo", # or "grpo" or "dr_grpo"
    )
```

### Evaluation
**Dataset** \
[CNN articles](https://huggingface.co/datasets/abisee/cnn_dailymail) and [Wikipedia extracts](https://huggingface.co/datasets/agentlans/wikipedia-paragraphs) are used for evaluation. Note that some of the CNN articles contain political content, ehich makes them partially out of distribution for the trained model, as the synthetic dataset generated by an LLM lacks political content. the wikipedia extracts are meanwhile more similar to the synthetic dataset. 

**Metrics** \
Before we dive into the reward functions, let's first look at the evaluation metrics.
I have used the ROUGE-L score for the summarisation task. ROUGE-L is a standard metric for summarisation. It counts the longest common subsequence between the article and the generated summary. I have also enabled "stemming" for the ROUGE-L score. Stemming is a process of reducing words to their root form. For example, "running" and "runs" are reduced to the same word after stemming. This is done to reduce the impact of synonyms and variations of the same word.
```python
from rouge_score import rouge_score
scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
rougeL_score = scorer.score(generated_summary, article)['rougeL'].fmeasure
```

### Reward Functions
In the flowchart above, a reward model is trained to guide the policy model (LLM). Practically, we can instead use a function as there are  multiple metrics that indictative of a good summary. Here are some that I experimented with. 
**1. Hard Reward** \
A hard reward is discrete and sparse. Here is a hard reward that I used for the summarisation task.
$$
\text{reward(article, generated summary)} = 
\begin{cases}
-1 & \text{if the generated summary is too long or too short } \\
0 & \text{otherwise}
\end{cases}
$$
```python
def reward_hard(prompts, completions, **kwargs):
    rewards = []
    for prompt, completion in zip(prompts, completions):
        length_ratio = len(completion[0]['content']) / len(prompt[0]['content'])
        if length_ratio > 0.3 or length_ratio < 0.1:
            rewards.append(-1)
        else:
            rewards.append(0)
    return rewards
```
I have defined long and short as 30% and 10% of the original article length respectively.

***Why might this hard reward be beneficial for the model?*** 
- The model already knows how to summarise. Therfore, the necessary signal is not the quality of the summary, but the size of the summary.
- Robust to reward hacking as the model cannot game the system to obtain an increasing amount of reward.

***Why might this hard reward be detrimental for the model?*** 
- The model may not be able to learn to summarise well if the reward is too sparse as the feedback (gradients) is too weak.
- For the same reason, convergece is slow.
![GRPO_HARD_REWARDS](grpo_hard_rewards.png)

The evaluation metrics show that the model with hard rewards performed worse than the base model, hence not a good signal for summarisation In situations where the output is clear cut correct/incorrect like Mathematics, the hard reward is a good signal.


**2. Soft Reward** \
Soft rewards are dense and continuous. Listed are some soft rewards that I considered. Their performance is shown in the graph below. 

***Reward-1*** 
$$
\text{reward-1(article, generated summary)} = \text{ROUGE-L(article, generated summary)}
$$
```python
def reward_articleVsummary(prompts, completions, **kwargs):
    # GRPO returns 8 completions for the same 8 answers
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    return [scorer.score(completion[0]['content'], prompt[0]['content'])['rougeL'].fmeasure for prompt, completion in zip(prompts, completions)]
```

Reward-1 is the ROUGE-L score. Other alternatives are BERT score and BLEU score. BLEU score is more commonly used for machine translation. BERT score is not used as it encourages the model to paraphrase instead of using the same keywords in the article.
When Reward-1 is used, the evauation metrics are much better than the base model. However, notice that there are multiple ROUGE-L scores that are 1. This is a clear indication of reward hacking. The model has learned to copy the article to get a high reward. 

***Reward-2*** 

$$
\text{reward-2(article, generated summary)} = 
-\frac{\text{length of generated summary}}{\text{length of article}}
$$

Reward-2 is a pseudo dense-reward as it is technically discrete. Reward-2 exists to counteract reward hacking by penalising the length of the generated summary. 

***Reward-3*** 
$$
\text{reward-3} = 0.5 \text{ reward-1} + 0.5 \text{ reward-2}
$$
```python
def reward_tradeoff(prompts, completions, **kwargs):
    rewards = []
    rewards_summary = reward_articleVsummary(prompts, completions)
    for prompt, completion, reward_summary in zip(prompts, completions, rewards_summary):
        length_ratio = len(completion[0]['content']) / len(prompt[0]['content'])
        rewards.append(length_ratio * REWARD_WEIGHTS[0] + reward_summary * REWARD_WEIGHTS[1])
    return rewards
```

Reward-3 is a weighted average of Reward-1 and Reward-2 and it produces a good balance between obtaining high reward but still being concise. When trained on Reward-3, the model is able to obtain a better ROUGE-L score than base model while being concise.


The ratios of Reward-1 and Reward-2 make a huge difference in the performance of the model. The ratio of 0.5-0.5 is empirically the best ratio for the model to learn from. A lower penalisation weight given to length (Reward 2) results in reward hacking. A higher penalisation weight for length is no better. A ratio of 0.25-0.75 is shown below. This performs significantly worse than the base model as the model leaves out key details in its summaries. Notice that it has a compression ratio of 10, which is a very short summary.

![GRPO_ROUGE_SUMMARY](grpo_rouge_summary.png)

**3. Combination of Hard and Soft Reward** \
$$
\text{reward-4} = \text{ROUGE\_L} +
\begin{cases}
-1 & \text{if the generated summary is too long or too short} \\
0 & \text{otherwise}
\end{cases}
$$
```python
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
```

reward-4 is a combination of hard and soft rewards. It should ideally capture the best of both worlds. It performs better than the base model and equally as well as reward-3.


![GRPO_HARD_SOFT_REWARDS](grpo_hard_soft_rewards.png)

### Training
```python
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
wandb.init(project=WEIGHTS_AND_BIASES_PROJECT_NAME,
           name=f"{SAVE_MODEL_NAME}_rank{LORA_RANK}_epochs{EPOCHS}_{EXPERIMENT_DESCRIPTION}")
trainer.train()
```

## Saving the model
```python
model.push_to_hub_merged(f"{SAVE_HUGGINGFACE_DIRECTORY}/{SAVE_MODEL_NAME}_rank{LORA_RANK}_{EXPERIMENT_DESCRIPTION}", tokenizer, save_method = "merged_16bit", token=HUGGINGFACE_TOKEN)
```