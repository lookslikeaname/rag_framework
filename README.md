# Two-Stage Retrieval for RAG: Dense Search + LLM Reranking

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1-orange)
![FAISS](https://img.shields.io/badge/Vector_Store-FAISS_CPU-yellow)
![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-green)

The retrieval part of a **Retrieval-Augmented Generation (RAG)** pipeline, built from scratch with PyTorch and Transformers. Instead of high-level chains (e.g., pure LangChain), the embedding, pooling and reranking logic is written by hand, so every step is explicit and easy to change. The whole pipeline runs on a single Google Colab T4 GPU.

## How It Works

A custom `RAG` class covers the lifecycle: Document Loading $\to$ Splitting $\to$ Indexing $\to$ Retrieval $\to$ Reranking.

1.  **Dense Retrieval:** `Qwen/Qwen3-Embedding-0.6B` + FAISS (`IndexFlatIP`) for fast candidate generation. Queries get a task instruction, as recommended for Qwen3-Embedding; documents are embedded without it.
2.  **Cross-Encoder Reranking:** `Qwen/Qwen3-Reranker-0.6B` scores every (query, document) pair by the probability of the "yes" token and reorders the top-100 candidates.

##  Key Features

* **Low-Level Implementation:** Manual `last_token_pool` (with left/right padding handling) and yes/no logit scoring instead of black-box wrappers.
* **Two-Stage Filtering:** Cheap dense search for recall, then an LLM-based reranker for precision.
* **Format Support:** PDF and TXT files via `LangChain` loaders, chunked with `RecursiveCharacterTextSplitter` (500 chars, 125 overlap).

## Technical Details
|Component | Implementation | Reason
| :--- | :--- | :--- |
| Vector Store | FAISS (IndexFlatIP) | Exact search, cosine similarity on normalized vectors. |
| Embedder | Qwen3-Embedding-0.6B | Lightweight, strong dense embeddings. |
| Reranker | Qwen3-Reranker-0.6B | CausalLM-based relevance scoring, more precise than cosine similarity. |
| Hardware | Single Colab T4 (15GB) | Both 0.6B models fit on the GPU together. |

## Usage

Open `RAG framework.ipynb` in Google Colab with a T4 runtime. The demo uses three public reports from arXiv (DeepSeek-V3, DeepSeek-R1, Gemini 1.5); the notebook downloads them automatically.

```python
rag = RAG()  # GPU if available, otherwise CPU
rag.build_index(["deepseek_v3_tech_report.pdf", "deepseek_r1.pdf", "gemini_1.5.pdf"])

candidates = rag.search("what is the attention mechanism used in deepseek-v3", k=100)
scores = rag.rerank("what is the attention mechanism used in deepseek-v3", candidates)
```

## Next Steps

- [ ] Generation step: pass the reranked context to an LLM.
- [ ] Evaluation: Hit@k / MRR before and after reranking on a small set of questions.
