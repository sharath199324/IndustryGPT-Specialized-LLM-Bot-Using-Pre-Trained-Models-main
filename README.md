# 🎬 Movie Recommendation Chatbot

### RAG + QLoRA Fine-Tuned LLM (Phi-3) on MovieLens 32M

An end-to-end **Retrieval-Augmented Generation (RAG)** movie recommendation system built using:

* 🧠 **Microsoft Phi-3 Mini (4K Instruct)**
* ⚡ **QLoRA (4-bit quantized fine-tuning)**
* 🔎 **FAISS vector similarity search**
* 📊 **MovieLens 32M dataset**
* 🌐 **Gradio interactive UI**
* 📈 Offline evaluation with Precision@K

This project demonstrates modern **LLM fine-tuning + retrieval + evaluation + deployment** in a single pipeline.

---
# Github - 
https://github.com/sharath199324/IndustryGPT-Specialized-LLM-Bot-Using-Pre-Trained-Models-main.git
---
# Research Project - 
https://docs.google.com/document/d/1HmqLx6SKwupzLDNDEJuLMF76cbc04atf/edit?usp=drive_link&ouid=105164809986658397139&rtpof=true&sd=true
---

# 🏗️ System Architecture

**Flow:**

1. MovieLens ratings → filtered (rating ≥ 4.0)
2. Convert user preferences → chat format
3. Fine-tune Phi-3 using LoRA (QLoRA)
4. Build FAISS vector index for movies
5. Retrieve top-K similar movies
6. Inject retrieved context into prompt
7. Generate final recommendation response
8. Evaluate with Precision@K
9. Deploy via Gradio

---

# 📊 Dataset

## 🎥 MovieLens 32M

* 32M ratings
* User–movie interactions
* Movie metadata (title, genres)

Used for:

* Supervised fine-tuning data creation
* Offline evaluation
* Embedding corpus for FAISS

---

# 🧩 Project Structure

```
Sp_6/
│
├── dataset.ipynb                     # Data preparation
├── Movie Recommendation Chatbot.ipynb  # Training + RAG + Evaluation + UI
│
├── ml-32m/
│   ├── ratings.csv
│   ├── movies.csv
│
├── train.jsonl
├── val.jsonl
│
├── faiss_index.bin
├── movie_metadata.pkl
│
└── movie-chatbot-phi3-lora/          # LoRA adapter
```

---

# 🧠 Model

## Microsoft – Phi-3 Mini 4K Instruct

Model ID:

```
microsoft/Phi-3-mini-4k-instruct
```

Why Phi-3?

* Lightweight and efficient
* Strong instruction-following ability
* Compatible with 4-bit quantization
* Suitable for parameter-efficient fine-tuning

---

# ⚡ Fine-Tuning Strategy

## QLoRA Setup

* 4-bit quantization using `bitsandbytes`
* LoRA adapters using `peft`
* Training via `trl.SFTTrainer`

### LoRA Configuration

```python
r = 8
lora_alpha = 16
lora_dropout = 0.05
target_modules = ["qkv_proj", "o_proj"]
```

✔ Only adapter weights are trained
✔ Base model remains frozen
✔ Drastically reduced GPU memory usage

---

# 🔎 Retrieval (RAG Layer)

## Embedding Model

```
sentence-transformers/all-MiniLM-L6-v2
```

## FAISS Index

Steps:

1. Combine movie title + genres
2. Generate dense embeddings
3. Build FAISS L2 index
4. Retrieve Top-K relevant movies
5. Inject retrieved context into LLM prompt

This enables **semantic recommendation beyond collaborative filtering**.

---

# 📈 Evaluation

We implement **offline ranking evaluation**.

## Train/Test Split (Per User)

Each user with ≥5 ratings:

* 80% train
* 20% test

## Metric: Precision@K

[
Precision@K = \frac{Relevant\ Items\ in\ TopK}{K}
]

Where:

* Relevant = rating ≥ 4.0 in test set
* Recommended = FAISS Top-K results

Example:

```python
Precision@10: 0.23
```

This evaluates ranking quality of semantic recommendations.

---

# 🌐 Deployment

## Gradio Interface

Launch:

```python
demo = gr.ChatInterface(
    fn=chat_function,
    title="🎬 Movie Recommendation Chatbot",
    description="RAG + LoRA fine-tuned movie assistant",
)

demo.launch(share=True)
```

Features:

* Interactive chat UI
* Shareable public link
* Real-time generation
* RAG-enhanced responses

---

# 🛠 Installation

Run in **Google Colab**:

```bash
pip install transformers datasets accelerate peft trl bitsandbytes
pip install sentence-transformers faiss-cpu
pip install gradio
```

---

# 💾 Artifacts Generated

| File                     | Purpose                   |
| ------------------------ | ------------------------- |
| train.jsonl              | Chat-format training data |
| val.jsonl                | Validation dataset        |
| movie-chatbot-phi3-lora/ | LoRA adapter weights      |
| faiss_index.bin          | Vector similarity index   |
| movie_metadata.pkl       | Movie metadata            |
| outputs/                 | Training checkpoints      |

---

# 🚀 Key Highlights

* ✅ End-to-End ML System
* ✅ LLM Fine-Tuning with QLoRA
* ✅ Retrieval-Augmented Generation
* ✅ Semantic Search with FAISS
* ✅ Offline Ranking Evaluation
* ✅ Web Deployment with Gradio
* ✅ Scalable & Memory Efficient

---

# 📌 Future Improvements

* Add Recall@K and NDCG
* Hybrid recommender (Collaborative + Semantic)
* Model serving via FastAPI
* Deploy on Hugging Face Spaces
* Add user personalization memory
* Add production logging & monitoring

---

# 👤 Author

P.Sharath Kumar
