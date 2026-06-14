# Medical Awareness Assistant — RAG

A local Gradio web app that answers educational medical-awareness questions using Retrieval-Augmented Generation (RAG). The assistant retrieves relevant chunks from local `.txt` files, sends only that context to Cohere's chat model, and returns a grounded educational answer with source files.

> Disclaimer: This project is for educational health-awareness purposes only. It does not diagnose, prescribe treatment, or replace advice from a qualified health professional.

## Features

- Local `.txt` knowledge base
- Optional upload of new `.txt` files from the UI
- Document chunking with overlap
- Cohere `embed-v4.0` embeddings
- Cosine-similarity retrieval
- Cohere chat generation using `command-a-03-2025`
- Source-file tracking
- Medical safety prompt that avoids diagnosis and prescriptions

## Project Structure

```text
medical-rag-assistant/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env.example
├── data/
│   ├── diabetes_awareness.txt
│   ├── hypertension_awareness.txt
│   ├── heart_attack_awareness.txt
│   ├── stroke_awareness.txt
│   └── asthma_awareness.txt
└── screenshots/
    └── demo.png
```

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/medical-rag-assistant.git
cd medical-rag-assistant
```

### 2. Create a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your Cohere API key

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Then edit `.env`:

```env
CO_API_KEY=your_real_cohere_api_key_here
```

Never upload `.env` to GitHub.

### 5. Run the app

```bash
python app.py
```

Open the local Gradio link shown in your terminal.

## Example Questions

- What are the warning signs of a stroke?
- What are common risk factors for type 2 diabetes?
- How can someone reduce the risk of high blood pressure?
- What are common asthma triggers?
- What should someone do if they suspect a heart attack?

## How It Works

1. Loads `.txt` files from the `data/` folder.
2. Splits them into overlapping chunks.
3. Embeds chunks using Cohere `embed-v4.0`.
4. Embeds the user question.
5. Finds the most similar chunks using cosine similarity.
6. Sends the retrieved context and question to Cohere Chat.
7. Returns an educational answer and source files.

## Limitations

- The assistant can only answer from the provided text files.
- It is not a medical diagnostic tool.
- It does not verify symptoms for a specific patient.
- The quality of answers depends on the quality and completeness of the uploaded documents.
- For emergency symptoms, users should seek emergency medical help immediately.

## Data Sources Used to Prepare the Sample Files

The five sample `.txt` files are paraphrased educational summaries based on official or widely recognized public-health sources:

- CDC Diabetes: https://www.cdc.gov/diabetes/
- CDC High Blood Pressure: https://www.cdc.gov/high-blood-pressure/
- American Heart Association Heart Attack Warning Signs: https://www.heart.org/en/health-topics/heart-attack/warning-signs-of-a-heart-attack
- CDC Stroke: https://www.cdc.gov/stroke/
- CDC Asthma: https://www.cdc.gov/asthma/

## Suggested CV Description

**Medical Awareness RAG Assistant** — Built a local Gradio-based AI assistant that uses Cohere embeddings and chat generation to answer health-awareness questions from local medical documents. Implemented document chunking, semantic search with cosine similarity, source tracking, uploadable `.txt` knowledge files, and safety prompts to avoid diagnosis.
