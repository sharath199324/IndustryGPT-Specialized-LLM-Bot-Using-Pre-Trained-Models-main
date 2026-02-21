# 🦙 Llama 3 LoRA Fine-Tuning on PDFs

A comprehensive implementation for fine-tuning Meta's Llama 3 8B model using LoRA (Low Rank Adaptation) technique on PDF documents, complete with a Gradio web interface for interactive chat.


- 📝 [Research Paper]()

## 📋 Features

- **PDF Processing**: Extract and chunk text from PDF documents
- **LoRA Fine-tuning**: Memory-efficient fine-tuning using Parameter Efficient Fine-Tuning (PEFT)
- **4-bit Quantization**: Reduced memory usage with `bitsandbytes` integration
- **Gradio Interface**: Interactive web UI for chatting with your fine-tuned model
- **Instruction Dataset Generation**: Automatic conversion of PDF content to instruction-style training data
- **Hugging Face Integration**: Seamless model loading and saving

## 🚀 Getting Started

### Prerequisites

- CUDA-compatible GPU with sufficient VRAM (recommended: 16GB+)
- Python 3.8+
- Hugging Face account with access to Llama 3 models

### Installation

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd Llama-Finetune
   ```

2. **Install required libraries** (as outlined in the notebook)
   - PyTorch with CUDA support
   - Transformers library
   - PEFT (Parameter Efficient Fine-Tuning)
   - bitsandbytes
   - Gradio
   - PyPDF2/pdfplumber for PDF processing
   - Other dependencies as needed

3. **Hugging Face Authentication**
   - Create a Hugging Face account
   - Accept the Llama 3 license agreement
   - Generate and configure your HF token

## 📁 Project Structure

```
Llama-Finetune/
├── Llama_Finetune.ipynb    # Main notebook with complete pipeline
├── pdfs/                   # Directory for PDF documents
│   └── Attention All You Need.pdf  # Example PDF (Transformer paper)
├── README.md              # This file
└── .git/                  # Git repository
```

## 🔧 Usage

### Step-by-step Process

1. **Environment Setup**
   - Install CUDA-enabled PyTorch
   - Configure required libraries

2. **Hugging Face Login**
   - Authenticate to access gated Llama 3 weights

3. **PDF Processing**
   - Extract text from PDFs in the `pdfs/` directory
   - Chunk content for optimal training

4. **Dataset Creation**
   - Convert PDF chunks to instruction-style JSONL format
   - Prepare data for training

5. **Tokenization**
   - Process text using Llama 3 tokenizer

6. **LoRA Fine-tuning**
   - Fine-tune model using 4-bit quantization
   - Efficient training with minimal memory usage

7. **Inference**
   - Load fine-tuned adapters
   - Test model performance

8. **Gradio Interface**
   - Launch interactive web UI
   - Chat with your fine-tuned model

### Running the Notebook

Open `Llama_Finetune.ipynb` in Jupyter/Google Colab and follow the step-by-step instructions. The notebook is designed to be run sequentially from top to bottom.

