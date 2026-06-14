import os
from pathlib import Path
from typing import Dict, List, Tuple

import cohere
import gradio as gr
import numpy as np
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

DATA_DIR = Path("data")
EMBED_MODEL = os.getenv("COHERE_EMBED_MODEL", "embed-v4.0")
CHAT_MODEL = os.getenv("COHERE_CHAT_MODEL", "command-a-03-2025")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))
TOP_K_DEFAULT = int(os.getenv("TOP_K", "3"))


def get_cohere_client() -> cohere.ClientV2:
    """
    Creates a Cohere client safely.
    Set CO_API_KEY or COHERE_API_KEY in your environment or .env file.
    Never hardcode API keys in source code.
    """
    api_key = os.getenv("CO_API_KEY") or os.getenv("COHERE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Missing Cohere API key. Add CO_API_KEY=your_key_here to a .env file "
            "or set it as an environment variable."
        )
    return cohere.ClientV2(api_key=api_key)


def read_txt_file(path: Path) -> str:
    """Reads a UTF-8 text file and returns clean text."""
    return path.read_text(encoding="utf-8").strip()


def load_documents_from_folder(folder: Path = DATA_DIR) -> Tuple[List[str], List[str]]:
    """Loads all .txt files from the data folder."""
    documents: List[str] = []
    sources: List[str] = []

    if not folder.exists():
        return documents, sources

    for path in sorted(folder.glob("*.txt")):
        text = read_txt_file(path)
        if text:
            documents.append(text)
            sources.append(path.name)

    return documents, sources


def load_documents_from_uploads(file_paths: List[str]) -> Tuple[List[str], List[str]]:
    """Loads uploaded .txt files from Gradio file paths."""
    documents: List[str] = []
    sources: List[str] = []

    if not file_paths:
        return documents, sources

    for file_path in file_paths:
        path = Path(file_path)
        if path.suffix.lower() != ".txt":
            continue

        text = read_txt_file(path)
        if text:
            documents.append(text)
            sources.append(path.name)

    return documents, sources


def chunk_text(text: str, source: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    """Splits one document into overlapping character chunks."""
    chunks = []
    sources = []

    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)
            sources.append(source)

        if end == text_length:
            break

        start += max(1, chunk_size - overlap)

    return chunks, sources


def chunk_documents(documents: List[str], sources: List[str]) -> Tuple[List[str], List[str]]:
    """Splits multiple documents into chunks."""
    all_chunks: List[str] = []
    all_sources: List[str] = []

    for doc, source in zip(documents, sources):
        chunks, chunk_sources = chunk_text(doc, source)
        all_chunks.extend(chunks)
        all_sources.extend(chunk_sources)

    return all_chunks, all_sources


def embed_texts(texts: List[str], input_type: str) -> np.ndarray:
    """
    Embeds text using Cohere.
    input_type should be 'search_document' for knowledge-base chunks
    and 'search_query' for user questions.
    """
    if not texts:
        return np.array([])

    co = get_cohere_client()
    all_embeddings = []
    batch_size = 16

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = co.embed(
            texts=batch,
            model=EMBED_MODEL,
            input_type=input_type,
            embedding_types=["float"],
        )
        all_embeddings.extend(response.embeddings.float)

    return np.array(all_embeddings, dtype=np.float32)


def build_index(documents: List[str], sources: List[str]) -> Dict:
    """Creates a simple in-memory vector index."""
    chunks, chunk_sources = chunk_documents(documents, sources)

    if not chunks:
        return {
            "chunks": [],
            "sources": [],
            "embeddings": np.array([]),
            "message": "No valid .txt documents were found.",
        }

    embeddings = embed_texts(chunks, input_type="search_document")

    return {
        "chunks": chunks,
        "sources": chunk_sources,
        "embeddings": embeddings,
        "message": f"Indexed {len(chunks)} chunks from {len(set(chunk_sources))} source file(s).",
    }


def build_default_index() -> Dict:
    """Builds the index from the local data/ folder."""
    documents, sources = load_documents_from_folder(DATA_DIR)
    return build_index(documents, sources)


def rebuild_index_from_uploads(file_paths):
    """
    Rebuilds index using uploaded files.
    If no files are uploaded, rebuilds from the local data/ folder.
    """
    try:
        if file_paths:
            documents, sources = load_documents_from_uploads(file_paths)
        else:
            documents, sources = load_documents_from_folder(DATA_DIR)

        index = build_index(documents, sources)
        return index, f"✅ {index['message']}"
    except Exception as exc:
        empty_index = {"chunks": [], "sources": [], "embeddings": np.array([]), "message": str(exc)}
        return empty_index, f"❌ Indexing error: {exc}"


def retrieve_context(question: str, index: Dict, top_k: int) -> Tuple[str, str]:
    """Finds the most relevant chunks for a user question."""
    chunks = index.get("chunks", [])
    sources = index.get("sources", [])
    embeddings = index.get("embeddings", np.array([]))

    if len(chunks) == 0 or embeddings.size == 0:
        raise RuntimeError("The document index is empty. Add .txt files and rebuild the index.")

    query_embedding = embed_texts([question], input_type="search_query")
    similarities = cosine_similarity(query_embedding, embeddings)[0]
    top_indices = np.argsort(similarities)[::-1][:top_k]

    context_blocks = []
    used_sources = []

    for rank, idx in enumerate(top_indices, start=1):
        score = similarities[idx]
        source = sources[idx]
        used_sources.append(source)
        context_blocks.append(
            f"[Source: {source} | Match score: {score:.3f}]\n{chunks[idx]}"
        )

    context = "\n\n---\n\n".join(context_blocks)
    source_summary = ", ".join(sorted(set(used_sources)))

    return context, source_summary


def extract_response_text(response) -> str:
    """Extracts text from Cohere Chat API response safely."""
    pieces = []

    for item in response.message.content:
        text = getattr(item, "text", None)
        if text:
            pieces.append(text)

    return "\n".join(pieces).strip() or "No text response was generated."


def medical_chat(question: str, top_k: int, index: Dict):
    """
    Answers a user question using RAG.
    The model is instructed to answer only from retrieved context.
    """
    if not question or not question.strip():
        return "Please enter a valid question.", "None"

    try:
        context, sources = retrieve_context(question.strip(), index, top_k)

        system_prompt = (
            "You are a medical awareness assistant for educational purposes only. "
            "Use ONLY the provided context. Do not diagnose, prescribe medicine, or replace a clinician. "
            "If the answer is not supported by the context, say that the documents do not contain enough information. "
            "For emergency warning signs such as stroke symptoms, severe chest pain, trouble breathing, or loss of consciousness, "
            "tell the user to seek emergency medical help immediately."
        )

        user_prompt = (
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer in one clear paragraph. Include practical awareness information, but do not give a diagnosis."
        )

        co = get_cohere_client()
        response = co.chat(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )

        return extract_response_text(response), sources

    except Exception as exc:
        return f"Error: {exc}", "N/A"


try:
    DEFAULT_INDEX = build_default_index()
    DEFAULT_STATUS = f"✅ {DEFAULT_INDEX['message']}"
except Exception as exc:
    DEFAULT_INDEX = {"chunks": [], "sources": [], "embeddings": np.array([]), "message": str(exc)}
    DEFAULT_STATUS = f"❌ Startup indexing error: {exc}"


with gr.Blocks(theme=gr.themes.Soft(primary_hue="blue", secondary_hue="slate")) as demo:
    gr.Markdown("# 🏥 Medical Awareness Assistant — RAG")
    gr.Markdown(
        "Ask educational health-awareness questions and get answers grounded in local `.txt` documents. "
        "**This app does not diagnose or replace professional medical advice.**"
    )

    index_state = gr.State(DEFAULT_INDEX)

    with gr.Row():
        with gr.Column(scale=2):
            gr.Markdown("## Knowledge base")
            status = gr.Markdown(DEFAULT_STATUS)

            upload_files = gr.File(
                label="Optional: upload .txt files",
                file_count="multiple",
                file_types=[".txt"],
                type="filepath",
            )

            rebuild_btn = gr.Button("Rebuild Index", variant="secondary")

            top_k = gr.Slider(
                minimum=1,
                maximum=5,
                value=TOP_K_DEFAULT,
                step=1,
                label="Number of retrieved chunks",
            )

            gr.Markdown("## Ask a question")
            input_box = gr.Textbox(
                label="Your Question",
                placeholder="e.g., What are the warning signs of a stroke?",
                lines=2,
            )

            submit_btn = gr.Button("Get Answer", variant="primary")

            gr.Examples(
                examples=[
                    ["What are the warning signs of a stroke?"],
                    ["What are common risk factors for type 2 diabetes?"],
                    ["How can someone reduce the risk of high blood pressure?"],
                    ["What are common asthma triggers?"],
                    ["What should someone do if they suspect a heart attack?"],
                ],
                inputs=input_box,
            )

        with gr.Column(scale=3):
            output_text = gr.Textbox(
                label="AI Educational Response",
                lines=10,
                interactive=False,
            )

            source_text = gr.Label(label="Source Files Used")

    rebuild_btn.click(
        fn=rebuild_index_from_uploads,
        inputs=upload_files,
        outputs=[index_state, status],
    )

    submit_btn.click(
        fn=medical_chat,
        inputs=[input_box, top_k, index_state],
        outputs=[output_text, source_text],
    )

    input_box.submit(
        fn=medical_chat,
        inputs=[input_box, top_k, index_state],
        outputs=[output_text, source_text],
    )

    gr.HTML(
        "<p style='text-align:center;color:gray;'>"
        "DISCLAIMER: This tool is for educational health awareness only. "
        "Always consult a qualified health professional for medical advice."
        "</p>"
    )


if __name__ == "__main__":
    demo.launch()
