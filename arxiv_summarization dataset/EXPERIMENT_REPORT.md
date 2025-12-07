# ArXiv Summarization Dataset Experiment Report

## Overview

This report documents the complete fine-tuning experiment pipeline for the ArXiv summarization dataset, including base model evaluation, preprocessing, and fine-tuning setup.

**Dataset**: Preprocessed ArXiv papers from Hugging Face  
**Source Dataset**: `ccdv/arxiv-summarization`  
**Preprocessed Dataset**: [`yilmazzey/arxiv_summarization_20k_preprocessed`](https://huggingface.co/datasets/yilmazzey/arxiv_summarization_20k_preprocessed)  
**Location**: `/Users/zeynep_yilmaz/Desktop/llama3.2_arxiv_summarize/arxiv_summarization dataset`  
**Status**: 🔄 Fine-tuning in progress

---

## 1. Base Model Evaluation

### 1.1 Configuration

**Notebook**: `better_formatted/notebooks/base_results_arxiv_summarize-2.ipynb`  
**Base Model**: `meta-llama/Llama-3.2-3B-Instruct`  
**Test Dataset Size**: 50 papers  
**Source Dataset**: `ccdv/arxiv-summarization`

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
| `MAX_INPUT_LENGTH` | 8192 | Maximum input tokens |

**Note**: No content truncation applied (full content used)

### 1.4 Prompt Template

**Function**: `get_arxiv_prompt(title, content)`

```python
def get_arxiv_prompt(title, content):
    """Generate prompt for abstract generation"""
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
- Avoid technical jargon where possible
- Do not include citations or references

Abstract:"""
```

**Key Characteristics**:
- ✅ Clean format (no XML tags)
- ✅ Bullet points (not numbered list)
- ✅ Simplified instructions
- ✅ Clear ending with "Abstract:" prompt
- ✅ Emphasis on avoiding technical jargon

**Improvements over Original Prompt**:
- Removed XML `<content>` tags
- Simplified from 8 numbered instructions to bullet points
- Removed redundant instructions
- Cleaner structure reduces cognitive load

### 1.5 Dataset Statistics

| Metric | Value |
|--------|-------|
| **Test Dataset Size** | 50 papers |
| **Source Dataset** | `ccdv/arxiv-summarization` |

### 1.6 Evaluation Metrics

**Results File**: `better_formatted/data/evaluation_summary.csv`

| Metric | Score | Assessment |
|--------|-------|------------|
| **ROUGE-1** | 0.360 | 🟡 Moderate |
| **ROUGE-2** | 0.079 | 🔴 Low |
| **ROUGE-L** | 0.180 | 🔴 Low |
| **ROUGE-Lsum** | 0.298 | 🟡 Moderate |
| **BERTScore Precision** | 0.569 | 🟡 Moderate |
| **BERTScore Recall** | 0.573 | 🟡 Moderate |
| **BERTScore F1** | 0.571 | 🟡 Moderate |
| **UniEval Coherence** | 0.946 | 🟢 Excellent |
| **UniEval Consistency** | 0.690 | 🟡 Moderate |
| **UniEval Fluency** | 0.941 | 🟢 Excellent |
| **UniEval Relevance** | 0.934 | 🟢 Excellent |
| **Avg Generated Length** | 202.4 words | - |
| **Avg Reference Length** | 168.2 words | - |
| **Length Ratio** | 1.203 | - |
| **Evaluation Time** | 5.02 seconds | - |

**Overall Assessment**: The base model shows excellent coherence (0.946), fluency (0.941), and relevance (0.934) scores, indicating high-quality abstract generation. However, ROUGE scores are low, suggesting semantic similarity without exact lexical overlap.

### 1.7 Improvement Analysis

**Comparison with Original Prompt** (see `IMPROVEMENT_ANALYSIS.md`):

The improved prompt achieved significantly better results compared to the original hallucination-prone prompt:

| Metric | Original | Improved | Improvement |
|--------|----------|----------|-------------|
| **UniEval Coherence** | Lower | 0.946 | ✅ Significant |
| **UniEval Fluency** | Lower | 0.941 | ✅ Significant |
| **UniEval Relevance** | Lower | 0.934 | ✅ Significant |
| **Hallucinations** | High | Low | ✅ Major reduction |

**Key Improvements**:
1. **Simpler Prompt**: Reduced from 8 numbered instructions to bullet points
2. **No XML Tags**: Removed `<content>` tags that confused the model
3. **Repetition Controls**: Added `repetition_penalty` and `no_repeat_ngram_size`
4. **More Context**: Increased from 4000 chars to full content, 4096 to 8192 tokens
5. **More Generation Space**: Increased from 300 to 400 tokens

---

## 2. Dataset Preprocessing

### 2.1 Preprocessing Notebooks

- `dataset_analysis+preprocessing/dataset_analysis.ipynb` - Dataset analysis
- `dataset_analysis+preprocessing/dataset_preprocessing.ipynb` - Preprocessing pipeline

### 2.2 Preprocessed Dataset

**Hugging Face Dataset**: [`yilmazzey/arxiv_summarization_20k_preprocessed`](https://huggingface.co/datasets/yilmazzey/arxiv_summarization_20k_preprocessed)

**Preprocessing Steps**:
1. Loaded from `ccdv/arxiv-summarization`
2. Filtered and validated papers
3. Preprocessed to 20,000 examples
4. Formatted for fine-tuning

### 2.3 Length Experiments

**Location**: `abstract_length_tuning/`

**Experiments Conducted**:
- Length control parameter tuning
- Generation length optimization
- Comparison of different length settings

**Results Files**:
- `length_control_results.csv`
- `length_control_summary.csv`
- `length_comparison_evaluation.csv`
- `length_comparison_summary.csv`
- `optimized_generation_results.csv`

---

## 3. Fine-Tuning Process

### 3.1 Configuration

**Notebook**: `../finetune/finetune_llama3_2_3b.ipynb`  
**Training Dataset**: `yilmazzey/arxiv_summarization_20k_preprocessed`  
**Status**: 🔄 **In Progress**

### 3.2 Dataset Details

| Metric | Value |
|--------|-------|
| **Preprocessed Dataset** | `yilmazzey/arxiv_summarization_20k_preprocessed` |
| **Expected Training Samples** | 20,000 |
| **Train/Validation Split** | To be determined |

### 3.3 LoRA Configuration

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

### 3.4 Training Hyperparameters

**WandB Configuration**:

```python
wandb.init(
    project="arxiv-abstract-finetuning",
    config={
        "model_name": "meta-llama/Llama-3.2-3B-Instruct",
        "epochs": 3,  # Initial config, later changed to 2
        "batch_size": 4,
        "gradient_accumulation": 4,
        "learning_rate": 1e-4,
        "lora_rank": 32,
        "train_samples": 20000,
        "context_length": 8192,
    }
)
```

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

### 3.5 Prompt Template (Fine-Tuning)

**Function**: `get_prompt(title, content)`

```python
def get_prompt(title, content):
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

**Note**: This matches the improved base model prompt format.

### 3.6 Training Process

**Framework**: Unsloth (FastLanguageModel) + SFTTrainer  
**Hardware**: NVIDIA A100 GPU (recommended)  
**WandB Project**: `arxiv-abstract-finetuning`

**Training Format**:
- Each example formatted as: `prompt + " " + abstract + eos_token`
- Content handling: Truncated to fit context window
- Title extraction: From article text

### 3.7 Training Status

**Status**: 🔄 **Fine-tuning in progress**

The fine-tuning process has been initiated but not yet completed. Once finished, the model will be:
- Evaluated on the same test set as the base model
- Compared with base model results
- Uploaded to Hugging Face Hub (if successful)

---

## 4. Fine-Tuned Model Testing

### 4.1 Status

**Status**: ⏳ **Pending** (awaiting fine-tuning completion)

Once fine-tuning is complete, the fine-tuned model will be:
1. Tested on the same 50-paper test set used for base model evaluation
2. Evaluated using the same metrics (ROUGE, BERTScore, UniEval)
3. Compared with base model results
4. Analyzed for improvements and potential regressions

### 4.2 Expected Evaluation

**Test Dataset**: Same 50 papers from `ccdv/arxiv-summarization`  
**Evaluation Metrics**:
- ROUGE scores (ROUGE-1, ROUGE-2, ROUGE-L, ROUGE-Lsum)
- BERTScore (Precision, Recall, F1)
- UniEval (Coherence, Consistency, Fluency, Relevance)
- Length statistics
- Comparison with base model results

---

## 5. Comparison and Analysis

### 5.1 Prompt Evolution

| Stage | Prompt Style | Characteristics |
|-------|--------------|------------------|
| **Original (Hallucination)** | XML tags, numbered list | 8 detailed instructions, `<content>` tags |
| **Improved Base Model** | Clean, bullet points | Simplified, no XML tags |
| **Fine-Tuning** | Clean, bullet points | Matches improved base model format |

### 5.2 Key Differences from ACL Experiment

| Aspect | ACL Dataset | ArXiv Dataset |
|--------|-------------|---------------|
| **Dataset Size** | 4,234 papers | 20,000 papers (preprocessed) |
| **Test Set Size** | 200 papers | 50 papers |
| **Base Prompt** | XML tags, numbered | Clean, bullet points |
| **Fine-Tuning Status** | ✅ Completed | 🔄 In progress |
| **Model Upload** | ✅ `yilmazzey/llama3.2_3b_acl` | ⏳ Pending |

### 5.3 Expected Improvements

After fine-tuning, we expect improvements in:
- **ROUGE Scores**: Better lexical overlap with reference abstracts
- **Consistency**: More consistent abstract structure and style
- **Domain Adaptation**: Better understanding of ArXiv paper structure
- **Length Control**: Better adherence to 150-250 word requirement

---

## 6. Files and Artifacts

### 6.1 Notebooks

- `better_formatted/notebooks/base_results_arxiv_summarize-2.ipynb` - Base model evaluation (improved)
- `hallunication_originalprompt/base_outputs.ipynb` - Original base model evaluation (hallucination-prone)
- `dataset_analysis+preprocessing/dataset_analysis.ipynb` - Dataset analysis
- `dataset_analysis+preprocessing/dataset_preprocessing.ipynb` - Preprocessing pipeline
- `../finetune/finetune_llama3_2_3b.ipynb` - Fine-tuning process

### 6.2 Datasets

- **Source**: `ccdv/arxiv-summarization` (Hugging Face)
- **Preprocessed**: `yilmazzey/arxiv_summarization_20k_preprocessed` (Hugging Face)

### 6.3 Results

**Base Model Results**:
- `better_formatted/data/evaluation_summary.csv` - Evaluation summary
- `better_formatted/data/detailed_rouge_scores.csv` - Detailed ROUGE scores
- `better_formatted/data/arxiv_abstract_generation_complete.csv` - Complete results
- `better_formatted/data/arxiv_abstracts_with_evaluation.csv` - Results with evaluation
- `better_formatted/visualizations/evaluation_visualizations.png` - Evaluation charts
- `better_formatted/visualizations/unieval_visualizations.png` - UniEval charts

**Length Experiments**:
- `abstract_length_tuning/length_control_results.csv`
- `abstract_length_tuning/length_control_summary.csv`
- `abstract_length_tuning/length_comparison_evaluation.csv`
- `abstract_length_tuning/length_comparison_summary.csv`
- `abstract_length_tuning/optimized_generation_results.csv`
- `abstract_length_tuning/length_comparison_comprehensive.png`
- `abstract_length_tuning/optimized_generation_evaluation.png`

**Original (Hallucination-Prone) Results**:
- `hallunication_originalprompt/base_model_test_set_abstracts.csv`
- `hallunication_originalprompt/base_model_test_set_abstracts.jsonl`

### 6.4 Analysis Documents

- `IMPROVEMENT_ANALYSIS.md` - Detailed analysis of improvements from original to improved prompt

---

## 7. Next Steps

1. **Complete Fine-Tuning**: Finish training on 20,000 preprocessed ArXiv papers
2. **Evaluate Fine-Tuned Model**: Test on same 50-paper test set
3. **Comparative Analysis**: Compare base vs. fine-tuned model results
4. **Error Analysis**: Identify cases where fine-tuning improved or degraded performance
5. **Model Upload**: Upload fine-tuned model to Hugging Face Hub
6. **Ablation Studies**: Test different hyperparameters and configurations

---

## 8. Reproducibility

### 8.1 Environment

- **Python**: 3.11+
- **PyTorch**: Latest with CUDA support
- **Key Libraries**: transformers, datasets, unsloth, trl, bitsandbytes, accelerate
- **Hardware**: NVIDIA A100 GPU (recommended)

### 8.2 Random Seeds

- **Training Seed**: 42
- **LoRA Random State**: 42

### 8.3 Dataset Access

```python
from datasets import load_dataset

# Preprocessed dataset
dataset = load_dataset("yilmazzey/arxiv_summarization_20k_preprocessed", split="train")

# Original dataset
original_dataset = load_dataset("ccdv/arxiv-summarization", split="train")
```

---

## 9. Summary

This experiment is fine-tuning Llama 3.2 3B on 20,000 preprocessed ArXiv papers using LoRA (1.49% trainable parameters). The base model was evaluated on 50 papers and showed excellent coherence, fluency, and relevance scores.

**Key Achievements**:
- ✅ Base model evaluated on 50 test papers with improved prompt
- ✅ Dataset preprocessed to 20,000 examples
- ✅ Length control experiments completed
- ✅ Fine-tuning process initiated
- 🔄 Fine-tuning in progress
- ⏳ Fine-tuned model evaluation pending

**Pending Tasks**:
- Complete fine-tuning on 20,000 papers
- Evaluate fine-tuned model on test set
- Compare base vs. fine-tuned model performance
- Upload model to Hugging Face Hub
- Analyze improvements and degradation cases

---

*Report Generated: 2025-01-27*  
*Last Updated: Based on current experiment status*

