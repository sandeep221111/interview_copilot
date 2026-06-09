# AI Interview Copilot - Advanced Hybrid RAG Pipeline

An intelligent, production-grade AI Mock Interviewer built using **LangChain**, **Groq (Llama 3.1)**, and a **Dual-Engine Hybrid Retrieval (RAG)** system. The application parses a candidate's profile, securely searches across context using both vector embeddings and keyword indexes, and maintains dynamic conversational state memory to simulate a realistic, adaptive technical interview.

---

## 🚀 Key Features

* **Dual-Engine Hybrid Search (RAG):** Combines semantic intelligence and structural keyword matching to avoid information retrieval gaps.
  * **Chroma DB:** Handles vector-based semantic search to understand deep contextual meaning.
  * **BM25 Retriever:** Handles traditional token-based exact keyword matching (e.g., catching specific frameworks like "FastAPI").
* **Stateful Conversational Memory:** Uses LangChain's message history wrappers to ensure the AI interviewer remembers prior questions and user answers, preventing repetitive loops.
* **Low-Latency LLM Inference:** Powered by Groq Cloud's infrastructure running **Llama-3.1-8b-instant** with highly optimized prompt controls.
* **Custom Context Manager:** A deduplication mechanism that merges outputs from both retrievers and feeds uniquely streamlined chunks into the LLM prompt context window.

---

## 🏗️ Architecture Workflow

1. **Document Loading & Chunking:** The pipeline loads the local candidate text file via `TextLoader` and chunks it using `RecursiveCharacterTextSplitter` into optimized overlapping tokens.
2. **Parallel Embedding & Indexing:** Chunks are concurrently mapped to the vector space via HuggingFace's `all-MiniLM-L6-v2` transformers and indexed structurally in the BM25 repository.
3. **Hybrid Context Generation:** The custom search layer processes dictionary inputs routed from the memory engine, queries both index stores, removes duplicates, and constructs the context array.
4. **Execution Chain (LCEL):** LangChain Expression Language pipelines bind the context, state records, and active input variables into the `ChatPromptTemplate` which resolves straight through the parsed Groq LLM endpoint.

---

## 🛠️ Tech Stack & Frameworks

* **Orchestration:** LangChain, LangChain Core, LangChain Community
* **LLM Engine:** Groq Cloud API (Model: `llama-3.1-8b-instant`)
* **Vector Store:** Chroma DB
* **Keyword Indexer:** BM25 / Rank-BM25
* **Embedding Model:** Hugging Face (`all-MiniLM-L6-v2`)
* **Environment Management:** Python-Dotenv

---

## 💻 Installation & Setup Guide

### 1. Clone the Repository
```bash
git clone [https://github.com/your-username/interview_copilot.git](https://github.com/your-username/interview_copilot.git)
cd interview_copilot
