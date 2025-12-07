# ACL Anthology Dataset Experiment Report

## Overview

This report documents the complete fine-tuning experiment pipeline for the ACL Anthology dataset, including base model evaluation, fine-tuning, and fine-tuned model testing.

**Dataset**: ACL papers scraped from ACL Anthology website  
**Location**: `/Users/zeynep_yilmaz/Desktop/llama3.2_arxiv_summarize/acl_scraped_dataset`  
**Fine-Tuned Model**: [`yilmazzey/llama3.2_3b_acl`](https://huggingface.co/yilmazzey/llama3.2_3b_acl)  
**Status**: ✅ Fine-tuning completed, model uploaded to Hugging Face

---

## Experiment Pipeline Overview

The following flowchart illustrates the complete 4-phase fine-tuning experiment pipeline:

![ACL Anthology Dataset Fine-tuning Experiment Pipeline](FD3A47B0-91D2-427A-8802-0212DE2F8567.jpeg)

**Figure 1**: Complete workflow from base model evaluation through fine-tuning to fine-tuned model testing. The pipeline consists of four main phases: (1) Base Model Evaluation, (2) Fine-Tuning Preparation, (3) Fine-Tuning, and (4) Fine-Tuned Model Testing.

---

## 1. Base Model Evaluation

### 1.1 Configuration

**Notebook**: `notebooks/base_results_llama3_2_3b.ipynb`  
**Base Model**: `meta-llama/Llama-3.2-3B-Instruct`  
**Test Dataset Size**: 200 papers  
**Test Dataset File**: `dataset_analysis+preprocessing/first_200_papers_test.json`

### 1.2 Model Configuration

```python
MODEL_NAME = "meta-llama/Llama-3.2-3B-Instruct"
QUANT_CONFIG = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)
```

### 1.3 Generation Parameters

| Parameter | Value | Description |
|----------|-------|-------------|
| `MAX_NEW_TOKENS` | 400 | Maximum tokens to generate |
| `TEMPERATURE` | 0.7 | Sampling temperature |
| `TOP_P` | 0.9 | Nucleus sampling parameter |
| `REPETITION_PENALTY` | 1.1 | Penalty for token repetition |
| `NO_REPEAT_NGRAM_SIZE` | 3 | Prevents 3-gram repetition |
| `MAX_CONTENT_LENGTH` | 6000 | Maximum content characters (truncation) |
| `MAX_INPUT_LENGTH` | 8192 | Maximum input tokens |

### 1.4 Prompt Template

**Function**: `get_arxiv_prompt(title, content)`

```python
def get_arxiv_prompt(title, content):
    """Generate prompt for abstract generation - NEVER includes the original abstract"""
    return f"""Create a concise and informative abstract for the following scientific paper:

Title: {title}

Paper content:
<content>
{content}
</content>

Your abstract should:
1. Begin with a clear statement of the research problem or objective.
2. Briefly describe the methodology used.
3. Summarize the key findings and results.
4. State the main conclusions and implications.
5. Be self-contained and understandable on its own.
6. Use formal academic language and avoid first-person pronouns.
7. Be between 140-250 words.
8. Avoid citations, references, or detailed numerical data.
Focus on the most significant aspects of the research.

Output ONLY the abstract text with no additional comments, explanations, or metadata."""
```

**Key Characteristics**:
- Uses XML-style `<content>` tags
- 8 numbered instructions
- Explicit word count requirement (140-250 words)
- Emphasizes no citations or references

### 1.5 Dataset Statistics

| Metric | Value |
|--------|-------|
| **Total Papers** | 200 |
| **Valid Papers** | 200 |
| **Article Length (min/avg/max)** | 10,916 / 40,204 / 90,645 characters |
| **Abstract Length (min/avg/max)** | 178 / 955 / 2,487 characters |

### 1.6 Evaluation Metrics

**Results File**: `base_outputs/evaluation_summary-2.csv`

| Metric | Score | Assessment |
|--------|-------|------------|
| **ROUGE-1** | 0.371 | 🟡 Moderate |
| **ROUGE-2** | 0.074 | 🔴 Low |
| **ROUGE-L** | 0.183 | 🔴 Low |
| **ROUGE-Lsum** | 0.341 | 🟡 Moderate |
| **BERTScore Precision** | 0.589 | 🟡 Moderate |
| **BERTScore Recall** | 0.549 | 🟡 Moderate |
| **BERTScore F1** | 0.568 | 🟡 Moderate |
| **UniEval Coherence** | 0.932 | 🟢 Excellent |
| **UniEval Consistency** | 0.681 | 🟡 Moderate |
| **UniEval Fluency** | 0.924 | 🟢 Excellent |
| **UniEval Relevance** | 0.932 | 🟢 Excellent |
| **Avg Generated Length** | 169.2 words | - |
| **Avg Reference Length** | 142.7 words | - |
| **Length Ratio** | 1.186 | - |
| **Evaluation Time** | 20.86 seconds | - |

**Overall Assessment**: The base model shows excellent coherence, fluency, and relevance scores, but low ROUGE scores indicate limited lexical overlap with reference abstracts. This suggests the model generates semantically appropriate but lexically different abstracts.

---

## 2. Fine-Tuning Process

### 2.1 Configuration

**Notebook**: `notebooks/finetune_llama3_2_3b_json_dataset.ipynb`  
**Training Dataset**: `dataset_analysis+preprocessing/4234-1500-800.json`  
**Total Dataset Size**: 4,234 papers  
**Train/Validation Split**: 80/20 (3,387 train / 847 validation)

### 2.2 Dataset Details

| Metric | Value |
|--------|-------|
| **Total Papers** | 4,234 |
| **Valid Papers (after filtering)** | 4,234 |
| **Training Examples** | 3,387 |
| **Validation Examples** | 847 |
| **Filter Criteria** | Article > 500 chars, Abstract > 100 chars |

### 2.3 LoRA Configuration

```python
model = FastLanguageModel.get_peft_model(
    model,
    r=32,                                    # LoRA rank
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_alpha=64,                           # LoRA alpha (2x rank)
    lora_dropout=0.05,                       # LoRA dropout
    bias="none",                             # No bias training
    use_gradient_checkpointing="unsloth",    # Memory optimization
    random_state=42,                         # Reproducibility
)
```

**Trainable Parameters**: 48,627,712 (1.49% of total 3,261,377,536 parameters)

### 2.4 Training Hyperparameters

**TrainingArguments**:

| Parameter | Value | Description |
|----------|-------|-------------|
| `per_device_train_batch_size` | 4 | Batch size per device |
| `gradient_accumulation_steps` | 16 | Gradient accumulation |
| **Effective Batch Size** | **64** | 4 × 16 × 1 GPU |
| `per_device_eval_batch_size` | 4 | Evaluation batch size |
| `warmup_ratio` | 0.06 | Warmup steps ratio |
| `num_train_epochs` | 2 | Number of training epochs |
| `learning_rate` | 1e-4 | Learning rate |
| `max_seq_length` | 8192 | Maximum sequence length |
| `fp16` | Dynamic | FP16 if bfloat16 not supported |
| `bf16` | Dynamic | BFloat16 if supported |
| `logging_steps` | 20 | Logging frequency |
| `eval_steps` | 400 | Evaluation frequency |
| `save_steps` | 400 | Checkpoint saving frequency |
| `eval_strategy` | "steps" | Evaluation strategy |
| `save_strategy` | "steps" | Saving strategy |
| `load_best_model_at_end` | True | Load best model |
| `metric_for_best_model` | "eval_rougeL" | Best model metric |
| `greater_is_better` | True | Higher is better |
| `optim` | "adamw_8bit" | 8-bit AdamW optimizer |
| `seed` | 42 | Random seed |
| `dataloader_num_workers` | 2 | DataLoader workers |
| `gradient_checkpointing` | True | Gradient checkpointing |

**Total Training Steps**: 106 steps (3,387 examples / 64 batch size × 2 epochs)

### 2.5 Prompt Template (Fine-Tuning)

**Function**: `get_prompt(title, content)`

```python
def get_prompt(title, content):
    """Generate prompt for abstract generation - NEVER includes the original abstract"""
    return f"""Generate a comprehensive abstract for the following academic paper:

Title: {title}

Paper Content:
{content}

Instructions:
- Begin with the research problem or objective
- Describe the methodology and approach
- Summarize key findings and results
- State conclusions and implications
- Use formal academic language
- Be concise (150-250 words)
- No citations

Abstract:"""
```

**Key Differences from Base Model Prompt**:
- ✅ Cleaner format (no XML tags)
- ✅ Bullet points instead of numbered list
- ✅ Simpler structure
- ✅ Matches fine-tuned model inference format

### 2.6 Training Process

**Framework**: Unsloth (FastLanguageModel) + SFTTrainer  
**Hardware**: NVIDIA A100 GPU  
**Training Time**: ~45-55 minutes  
**WandB Project**: `arxiv-abstract-finetuning-json`

**Training Format**:
- Each example formatted as: `prompt + " " + abstract + eos_token`
- Content truncated to 8000 characters to fit context window
- Title extracted from first line of article

### 2.7 Model Upload

**Hugging Face Repository**: `yilmazzey/llama3.2_3b_acl`  
**Status**: ✅ Successfully uploaded  
**URL**: https://huggingface.co/yilmazzey/llama3.2_3b_acl

---

## 3. Fine-Tuned Model Testing

### 3.1 Configuration

**Notebook**: `notebooks/test_finetuned_model-2.ipynb`  
**Fine-Tuned Model**: `yilmazzey/llama3.2_3b_acl`  
**Test Dataset**: Same 200 papers used for base model evaluation  
**Test Dataset File**: `dataset_analysis+preprocessing/first_200_papers_test.json`

### 3.2 Model Configuration

```python
MODEL_NAME = "yilmazzey/llama3.2_3b_acl"
QUANT_CONFIG = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)
```

### 3.3 Generation Parameters

**Identical to Base Model** (for fair comparison):

| Parameter | Value |
|----------|-------|
| `MAX_NEW_TOKENS` | 400 |
| `TEMPERATURE` | 0.7 |
| `TOP_P` | 0.9 |
| `REPETITION_PENALTY` | 1.1 |
| `NO_REPEAT_NGRAM_SIZE` | 3 |
| `MAX_CONTENT_LENGTH` | 6000 |

### 3.4 Prompt Template

**Function**: `get_arxiv_prompt(title, content)`

**CRITICAL**: Uses the same prompt format as fine-tuning (not the base model prompt):

```python
def get_arxiv_prompt(title, content):
    """Generate prompt for abstract generation - SAME FORMAT AS FINE-TUNING"""
    return f"""Generate a comprehensive abstract for the following academic paper:

Title: {title}

Paper Content:
{content}

Instructions:
- Begin with the research problem or objective
- Describe the methodology and approach
- Summarize key findings and results
- State conclusions and implications
- Use formal academic language
- Be concise (150-250 words)
- No citations

Abstract:"""
```

**Note**: This prompt matches the fine-tuning format, not the base model evaluation format. This is intentional as the model was trained on this format.

### 3.5 Evaluation Status

**Status**: ⏳ **Pending Evaluation**

The fine-tuned model has been tested on the same 200-paper test set, but comprehensive evaluation metrics have not yet been computed and compared with the base model results.

**Expected Evaluation Metrics**:
- ROUGE scores (ROUGE-1, ROUGE-2, ROUGE-L, ROUGE-Lsum)
- BERTScore (Precision, Recall, F1)
- UniEval (Coherence, Consistency, Fluency, Relevance)
- Length statistics
- Comparison with base model results

---

## 4. Comparison and Analysis

### 4.1 Prompt Evolution

| Stage | Prompt Style | Characteristics |
|-------|--------------|------------------|
| **Base Model** | XML tags, numbered list | 8 detailed instructions, `<content>` tags |
| **Fine-Tuning** | Clean, bullet points | Simplified, matches inference format |
| **Fine-Tuned Test** | Clean, bullet points | Matches fine-tuning format |

### 4.2 Key Differences

1. **Prompt Format**: Base model used XML-style tags and numbered instructions; fine-tuning used cleaner bullet-point format
2. **Dataset Size**: Base model tested on 200 papers; fine-tuning used 4,234 papers (3,387 train / 847 validation)
3. **Model**: Base model is `meta-llama/Llama-3.2-3B-Instruct`; fine-tuned model is `yilmazzey/llama3.2_3b_acl`

### 4.3 Expected Improvements

After fine-tuning, we expect improvements in:
- **ROUGE Scores**: Better lexical overlap with reference abstracts
- **Consistency**: More consistent abstract structure and style
- **Domain Adaptation**: Better understanding of ACL paper structure and terminology

---

## 5. Files and Artifacts

### 5.1 Notebooks

- `notebooks/base_results_llama3_2_3b.ipynb` - Base model evaluation
- `notebooks/finetune_llama3_2_3b_json_dataset.ipynb` - Fine-tuning process
- `notebooks/test_finetuned_model-2.ipynb` - Fine-tuned model testing

### 5.2 Datasets

- `dataset_analysis+preprocessing/4234-1500-800.json` - Full training dataset (4,234 papers)
- `dataset_analysis+preprocessing/first_200_papers_test.json` - Test dataset (200 papers)

### 5.3 Results

- `base_outputs/evaluation_summary-2.csv` - Base model evaluation summary
- `base_outputs/detailed_rouge_scores-2.csv` - Detailed ROUGE scores per paper
- `base_outputs/200_generation_complete.csv` - Complete generation results
- `base_outputs/200_generation.csv` - Generation results

### 5.4 Model

- **Hugging Face**: `yilmazzey/llama3.2_3b_acl`
- **Local Checkpoints**: `./llama32_3b_arxiv_final/` (if saved locally)

---

## 6. Next Steps

1. **Complete Fine-Tuned Model Evaluation**: Compute comprehensive metrics for fine-tuned model on test set
2. **Comparative Analysis**: Compare base vs. fine-tuned model results
3. **Error Analysis**: Identify cases where fine-tuning improved or degraded performance
4. **Prompt Optimization**: Test if using base model prompt format improves fine-tuned model performance
5. **Ablation Studies**: Test different LoRA configurations, learning rates, and training epochs

---

## 7. Reproducibility

### 7.1 Environment

- **Python**: 3.11+
- **PyTorch**: Latest with CUDA support
- **Key Libraries**: transformers, datasets, unsloth, trl, bitsandbytes, accelerate
- **Hardware**: NVIDIA A100 GPU (recommended)

### 7.2 Random Seeds

- **Training Seed**: 42
- **LoRA Random State**: 42

### 7.3 Model Access

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import BitsAndBytesConfig

model_name = "yilmazzey/llama3.2_3b_acl"
quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=quant_config,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(model_name)
```

---

## 8. Summary

This experiment successfully fine-tuned Llama 3.2 3B on 4,234 ACL papers using LoRA (1.49% trainable parameters). The model was trained for 2 epochs with an effective batch size of 64 and uploaded to Hugging Face as `yilmazzey/llama3.2_3b_acl`. 

**Key Achievements**:
- ✅ Base model evaluated on 200 test papers
- ✅ Fine-tuning completed on 4,234 papers (3,387 train / 847 validation)
- ✅ Model uploaded to Hugging Face Hub
- ⏳ Fine-tuned model evaluation pending

**Pending Tasks**:
- Complete evaluation of fine-tuned model on test set
- Compare base vs. fine-tuned model performance
- Analyze improvements and degradation cases

---

*Report Generated: 2025-01-27*  
*Last Updated: Based on experiment completion date*

