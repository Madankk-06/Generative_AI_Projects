<div align="center">

# 🤖 Generative & Agentic AI Projects

**Production-Grade LLM Architectures, Multi-Agent Systems, Async RAG, Alignment (LoRA & DPO), Quantization, and Custom CUDA Kernels**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co)
[![LangChain](https://img.shields.io/badge/LangChain-Agentic_AI-1C3C3C?style=for-the-badge)](https://langchain.com)
[![CUDA](https://img.shields.io/badge/CUDA-Custom_Kernels-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-zone)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge)](LICENSE)

</div>

---

## 📌 Overview

This repository houses **16 end-to-end Generative & Agentic AI implementations** spanning from low-level Transformer math and custom CUDA kernels up to production-ready multi-agent workflows, high-throughput asynchronous Retrieval-Augmented Generation (RAG), alignment pipelines (LoRA & DPO), and enterprise LLM gateways.

Each notebook is self-contained and designed for direct execution in **Google Colab** or local GPU environments.

---

## 🗂️ Architecture & Notebook Catalog

### 1. Transformer Internals & LLM Foundations
| # | Implementation | Key Techniques | Launch |
|---:|---|---|---|
| 01 | `1_Vectorized_Scaled_Dot_Product_Attention_from_Scratch.ipynb` | Vectorized QKV projections, causal masking, numerical stability | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Madankk-06/Generative_AI_Projects/blob/main/1_Vectorized_Scaled_Dot_Product_Attention_from_Scratch.ipynb) |
| 02 | `2_Custom_Byte_Pair_Encoding_(BPE)_Tokenizer_&_Autoregressive_Causal_LM.ipynb` | Custom BPE subword tokenizer, merge rules, causal LM training loop | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Madankk-06/Generative_AI_Projects/blob/main/2_Custom_Byte_Pair_Encoding_(BPE)_Tokenizer_%26_Autoregressive_Causal_LM.ipynb) |
| 03 | `5_CustomTransformer_Backpropagation_&_Multi_Head_Gradient_Tracking_Engine.ipynb` | Custom backward pass, multi-head gradient norms & flow diagnostics | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Madankk-06/Generative_AI_Projects/blob/main/5_CustomTransformer_Backpropagation_%26_Multi_Head_Gradient_Tracking_Engine.ipynb) |
| 04 | `14_Custom_CUDA_Kernel_Integration_for_Accelerated_Activation_Functions.ipynb` | Custom CUDA C++/PyTorch extension for fused activation throughput | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Madankk-06/Generative_AI_Projects/blob/main/14_Custom_CUDA_Kernel_Integration_for_Accelerated_Activation_Functions.ipynb) |

### 2. Alignment, Fine-Tuning & Model Compression
| # | Implementation | Key Techniques | Launch |
|---:|---|---|---|
| 05 | `3_Local_7B_Parameter_LLM_Quantization.ipynb` | INT4/INT8 weight quantization, VRAM profiling, local inference | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Madankk-06/Generative_AI_Projects/blob/main/3_Local_7B_Parameter_LLM_Quantization.ipynb) |
| 06 | `7_LoRA_fine_tuning.ipynb` | Parameter-Efficient Fine-Tuning (PEFT) via Low-Rank Adaptation | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Madankk-06/Generative_AI_Projects/blob/main/7_LoRA_fine_tuning.ipynb) |
| 07 | `12_Knowledge_Distillation_of_Dual_Encoder_Vision_Language_Models.ipynb` | Teacher-student cross-modal distillation for Vision-Language Models | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Madankk-06/Generative_AI_Projects/blob/main/12_Knowledge_Distillation_of_Dual_Encoder_Vision_Language_Models.ipynb) |
| 08 | `13_Direct_Preference_Optimization_(DPO).ipynb` | RLHF-free human preference alignment using Direct Preference Optimization | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Madankk-06/Generative_AI_Projects/blob/main/13_Direct_Preference_Optimization_(DPO).ipynb) |

### 3. RAG, Vector Search & Agentic AI Systems
| # | Implementation | Key Techniques | Launch |
|---:|---|---|---|
| 09 | `4_Hierarchical_Navigable_Small_World_(HNSW)_Vector_Indexing_from_Scratch.ipynb` | Graph-based Approximate Nearest Neighbor (ANN) index from scratch | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Madankk-06/Generative_AI_Projects/blob/main/4_Hierarchical_Navigable_Small_World_(HNSW)_Vector_Indexing_from_Scratch.ipynb) |
| 10 | `6_High_Throughput_Asynchronous_RAG_Pipeline.ipynb` | Async embedding retrieval, concurrent reranking, batched generation | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Madankk-06/Generative_AI_Projects/blob/main/6_High_Throughput_Asynchronous_RAG_Pipeline.ipynb) |
| 11 | `8_Multi_Agent_AI_System.ipynb` | Autonomous multi-agent orchestration, task handoffs, tool calling | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Madankk-06/Generative_AI_Projects/blob/main/8_Multi_Agent_AI_System.ipynb) |
| 12 | `9_Real_Time_Vector_Stream_Ingestion.ipynb` | Streaming document chunking, dynamic embeddings, live index updates | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Madankk-06/Generative_AI_Projects/blob/main/9_Real_Time_Vector_Stream_Ingestion.ipynb) |
| 13 | `nlp_vector_lab_1.ipynb` | Large-scale text vectorization & sparse feature extraction (50K reviews) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Madankk-06/Generative_AI_Projects/blob/main/nlp_vector_lab_1.ipynb) |

### 4. Production LLM Systems, Safety & Generative Media
| # | Implementation | Key Techniques | Launch |
|---:|---|---|---|
| 14 | `10_Denoising_Diffusion_Probabilistic_Model_(DDPM).ipynb` | Forward noise schedule & reverse Markov denoising diffusion sampling | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Madankk-06/Generative_AI_Projects/blob/main/10_Denoising_Diffusion_Probabilistic_Model_(DDPM).ipynb) |
| 15 | `11_Prompt_Injection_Guardrails.ipynb` | Adversarial prompt-injection detection & LLM output safety guardrails | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Madankk-06/Generative_AI_Projects/blob/main/11_Prompt_Injection_Guardrails.ipynb) |
| 16 | `15_Enterprise_LLM_Gateway_with_Dynamic_Rate_Limiting.ipynb` | Token-bucket rate limiting, provider fallback routing & telemetry | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Madankk-06/Generative_AI_Projects/blob/main/15_Enterprise_LLM_Gateway_with_Dynamic_Rate_Limiting.ipynb) |

---

## 🚀 Quick Start (Local Execution)

```bash
# 1. Clone the repository
git clone https://github.com/Madankk-06/Generative_AI_Projects.git
cd Generative_AI_Projects

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 3. Install core dependencies and launch Jupyter
pip install torch transformers datasets accelerate peft langchain jupyter
jupyter notebook
```

---

## 💡 Key Engineering Takeaways

- **First-Principles LLM Mechanics:** Implementing scaled dot-product attention, BPE tokenization, HNSW graph indexing, and Transformer gradient tracking from scratch builds intuition for throughput bottlenecks.
- **Efficient Adaptation & Serving:** Combining 4-bit/8-bit quantization with LoRA and DPO dramatically reduces GPU memory footprints while preserving reasoning quality.
- **Production Agentic Systems:** Real-world GenAI products depend on async RAG concurrency, prompt-injection guardrails, and resilient LLM gateway rate limiting.

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Madan K K** — *Generative & Agentic AI Engineer*  
- 🌐 Portfolio: [madankk.is-a.dev](https://madankk.is-a.dev)
- 🐙 GitHub: [@Madankk-06](https://github.com/Madankk-06)
- 💼 LinkedIn: [linkedin.com/in/madankk04122004](https://linkedin.com/in/madankk04122004)
