# Llama 3.2 3B Abstract Generation Fine-tuning Project

## Project Overview

This repository contains the complete pipeline for fine-tuning **Meta's Llama 3.2 3B Instruct** model on two different academic paper datasets to generate high-quality abstracts. The project includes baseline model evaluation, data preparation scripts, fine-tuning experiments, and comprehensive evaluation metrics.

### Objective
Fine-tune Llama 3.2 3B to generate accurate, coherent, and relevant abstracts from academic paper titles and content sections using two different datasets:
1. **ACL Anthology Dataset** - Papers scraped from ACL website
2. **ArXiv Summarization Dataset** - Preprocessed Hugging Face dataset

## Fine-Tuning Experiments

### Experiment 1: ACL Anthology Dataset

**Dataset**: ACL papers scraped from ACL website  
**Location**: `acl_scraped_dataset/`  
**Fine-Tuned Model**: [`yilmazzey/llama3.2_3b_acl`](https://huggingface.co/yilmazzey/llama3.2_3b_acl) (Hugging Face)  
**Status**: ✅ Fine-tuning completed, model uploaded  
**Evaluation**: ⏳ Pending evaluation

**Files**:
- Training notebook: `acl_scraped_dataset/notebooks/finetune_llama3_2_3b_json_dataset.ipynb`
- Base model evaluation: `acl_scraped_dataset/notebooks/base_results_llama3_2_3b.ipynb`
- Fine-tuned model test: `acl_scraped_dataset/notebooks/test_finetuned_model-2.ipynb`

### Experiment 2: ArXiv Summarization Dataset

**Dataset**: Preprocessed ArXiv papers from Hugging Face  
**Source Dataset**: `ccdv/arxiv-summarization`  
**Preprocessed Dataset**: [`yilmazzey/arxiv_summarization_20k_preprocessed`](https://huggingface.co/datasets/yilmazzey/arxiv_summarization_20k_preprocessed) (Hugging Face)  
**Status**: 🔄 Fine-tuning in progress  
**Experiments**: Length control experiments completed

**Files**:
- Fine-tuning notebook: `finetune/finetune_llama3_2_3b.ipynb`
- Base model evaluation: `arxiv_summarization dataset/better_formatted/notebooks/base_results_arxiv_summarize-2.ipynb`
- Length experiments: `base_outputs/abstract_length_tuning/`

## Base Model Evaluation Results

### ArXiv Dataset Evaluation
Based on evaluation of 50 papers using the base Llama 3.2 3B Instruct model on the ArXiv dataset:

**Overall Assessment**: 🟢 **EXCELLENT** - Model generates high-quality abstracts

### Key Metrics

| Metric | Score | Assessment |
|--------|-------|------------|
| **ROUGE-1** | 0.360 | 🟡 Moderate |
| **ROUGE-2** | 0.079 | 🔴 Low |
| **ROUGE-L** | 0.180 | 🔴 Low |
| **BERTScore F1** | 0.571 | 🟡 Moderate |
| **UniEval Coherence** | 0.946 | 🟢 Excellent |
| **UniEval Fluency** | 0.941 | 🟢 Excellent |
| **UniEval Relevance** | 0.934 | 🟢 Excellent |
| **UniEval Consistency** | 0.690 | 🟡 Moderate |

### Evaluation Metrics Used

1. **ROUGE Scores** (Recall-Oriented Understudy for Gisting Evaluation)
   - ROUGE-1: Unigram overlap
   - ROUGE-2: Bigram overlap
   - ROUGE-L: Longest common subsequence

2. **BERTScore**
   - Semantic similarity using BERT embeddings

3. **UniEval**
   - Multi-dimensional evaluation:
     - Coherence
     - Fluency
     - Relevance
     - Consistency

### Recommendations from Base Model Evaluation

- 🟡 **Coherence**: Some room for improvement in logical flow
- 🟢 **Fluency**: Excellent language quality
- 🟢 **Length**: Appropriate abstract length maintained

---

## Model Information

- **Base Model**: `meta-llama/Llama-3.2-3B-Instruct`
- **Model Size**: 3 Billion parameters
- **Quantization**: 4-bit quantization (NF4) with BitsAndBytes
- **Task**: Abstract generation from paper titles and content sections

### Fine-Tuned Models

1. **ACL Model**: `yilmazzey/llama3.2_3b_acl`
   - Trained on ACL Anthology scraped dataset
   - Available on Hugging Face Hub

2. **ArXiv Model**: (In progress)
   - Training on preprocessed ArXiv dataset
   - Will be uploaded upon completion
---

## Project Structure

```
llama3.2_arxiv_summarize/
├── acl_scraped_dataset/          # ACL Anthology experiment
│   ├── notebooks/
│   │   ├── base_results_llama3_2_3b.ipynb
│   │   ├── finetune_llama3_2_3b_json_dataset.ipynb
│   │   └── test_finetuned_model-2.ipynb
│   └── base_outputs/            # Base model results
├── arxiv_summarization dataset/  # ArXiv dataset experiment
│   └── better_formatted/
│       └── notebooks/
│           └── base_results_arxiv_summarize-2.ipynb
├── finetune/                     # ArXiv fine-tuning notebooks
│   └── finetune_llama3_2_3b.ipynb
├── base_outputs/                 # Evaluation results
│   └── abstract_length_tuning/   # Length control experiments
└── clean_dataset/                # Preprocessed datasets
```

## Future Work

1. **ACL Model Evaluation**: Complete evaluation of `yilmazzey/llama3.2_3b_acl` model
2. **ArXiv Fine-Tuning**: Complete fine-tuning on ArXiv dataset
3. **Comparative Analysis**: Compare both fine-tuned models against base model
4. **Optimization**: Improve coherence and consistency metrics
5. **Scaling**: Evaluate on larger test sets

---

## License

This project uses Meta's Llama 3.2 model. Please refer to Meta's license terms for model usage.

---

## Contact & Contributions

For questions or contributions, please refer to the project repository.

---

## Dataset Sources and Citations

### Dataset 1: ACL Anthology Dataset

**Source**: Papers scraped from ACL Anthology website  
**Location**: `acl_scraped_dataset/`  
**License**: ACL Anthology papers are made available under the [ACL Anthology License](https://www.aclweb.org/anthology/info/copyright/). Individual papers may have different licenses as specified by their authors.

**Citation for ACL Anthology**:
```bibtex
@misc{acl-anthology,
  title = {ACL Anthology},
  author = {Association for Computational Linguistics},
  url = {https://aclanthology.org/},
  note = {Accessed: 2024}
}
```

**Note**: When using ACL Anthology papers, please cite the individual papers according to their original publications. The ACL Anthology provides access to papers published at ACL conferences and workshops.

### Dataset 2: ArXiv Summarization Dataset

**Source**: Preprocessed from Hugging Face dataset `ccdv/arxiv-summarization`  
**Preprocessed Dataset**: [`yilmazzey/arxiv_summarization_20k_preprocessed`](https://huggingface.co/datasets/yilmazzey/arxiv_summarization_20k_preprocessed)  
**Original Dataset**: [`ccdv/arxiv-summarization`](https://huggingface.co/datasets/ccdv/arxiv-summarization)

**Citation for ArXiv Summarization Dataset**:
```bibtex
@inproceedings{cohan-etal-2018-discourse,
  title = "A Discourse-Aware Attention Model for Abstractive Summarization of Long Documents",
  author = "Cohan, Arman and Dernoncourt, Franck and Kim, Doo Soon and Bui, Trung and Kim, Seokhwan and Chang, Walter and Goharian, Nazli",
  booktitle = "Proceedings of the 2018 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 2 (Short Papers)",
  month = jun,
  year = "2018",
  address = "New Orleans, Louisiana",
  publisher = "Association for Computational Linguistics",
  url = "https://aclanthology.org/N18-2097",
  doi = "10.18653/v1/N18-2097",
  pages = "615--621"
}
```

**Paper**: [ACL Anthology](https://aclanthology.org/N18-2097) | **DOI**: [10.18653/v1/N18-2097](https://doi.org/10.18653/v1/N18-2097)

**ArXiv Papers**: The original ArXiv papers are available under various licenses as specified by their authors. Please refer to individual paper licenses when using ArXiv content.


