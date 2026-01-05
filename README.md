# Hardware-Aware RAG Framework: Modular & Memory Optimized

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1-orange)
![FAISS](https://img.shields.io/badge/Vector_Store-FAISS_CPU-yellow)
![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-green)

A fully functional **Retrieval-Augmented Generation (RAG)** pipeline built from scratch using PyTorch. Unlike standard high-level implementations (e.g., pure LangChain chains), this project focuses on **explicit memory management** and **architecture control** to run modern LLM pipelines on resource-constrained hardware (e.g., Google Colab T4 with 15GB VRAM).

## 🛑 The Challenge: GPU Memory Bottlenecks

Running a complete RAG pipeline typically requires loading three distinct models simultaneously into VRAM:
1.  **Embedding Model:** To vectorize queries.
2.  **Reranker Model:** To refine search results.
3.  **LLM (Generator):** To generate the answer.

On a standard 15GB GPU, loading all these (especially with a 7B+ parameter LLM) triggers immediate **OOM (Out Of Memory)** errors. Quantization helps, but often degrades retrieval quality or introduces compatibility issues.

## ⚡ The Solution: Hardware-Aware Pipeline

I engineered a custom `RAG` class that implements a **Dynamic Device Placement Strategy**:

* **CPU Offloading:** The **Vector Search (FAISS)** and **Embedding generation** are strictly offloaded to the CPU or managed dynamically.
* **Sequential Loading:** The pipeline ensures that heavy tensor operations for retrieval do not compete for VRAM with the generation process.
* **Two-Stage Retrieval:** Implemented a robust "Search-then-Rerank" logic to maximize context relevance without overloading the context window.

## 🛠️ Key Features

* **Custom RAG Class:** A modular Python class encapsulating the entire lifecycle: Document Loading $\to$ Splitting $\to$ Indexing $\to$ Retrieval $\to$ Reranking.
* **Two-Stage Filtering:**
    1.  **Dense Retrieval:** Uses `Qwen/Qwen3-Embedding` + FAISS (IndexFlatIP) for fast candidate generation.
    2.  **Cross-Encoder Reranking:** Uses `Qwen/Qwen3-Reranker` to score document relevance based on Log-Probabilities of "yes/no" tokens.
* **Low-Level Implementation:** Manual implementation of pooling layers (`last_token_pool`) and logit computation, bypassing black-box abstractions for better control.
* **Format Support:** Native support for PDF and TXT files using `LangChain` loaders.

## 📊 Technical Details
|Component | Implementation | Reason
| :--- | :--- | :--- |
| Vector Store | FAISS (IndexFlatIP) | CPU-optimized, exact search for high precision. | 
| Embedder | Qwen-Embedding-0.6B | Lightweight, high-performance dense vector generation. | 
| Reranker | Qwen-Reranker-0.6B | CausalLM-based classification for superior ranking over cosine similarity.
| Memory Strategy | Explicit .to('cpu') / .to('cuda') | Prevents VRAM saturation during the retrieval phase.
