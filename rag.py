import os
import re
import json
import requests
from pathlib import Path

# vector + db
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from chromadb import PersistentClient
client = PersistentClient(path="./video_db")

# CONFIG

CHROMA_DIR = "./video_db" #
COLLECTION_NAME = "video"
EMBED_MODEL_NAME = "all-mpnet-base-v2"
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen3:4b"   # change if you use another model

# tuning
CHUNK_MAX_CHARS = 700
MIN_CHUNK_WORDS = 6
RETRIEVE_FOR_SUMMARY = 10
RETRIEVE_NORMAL = 5
RELEVANCE_WORD_OVERLAP = 3   # heuristic: if < this, allow model-knowledge fallback

# EMBEDDING MODEL

embedder = SentenceTransformer(EMBED_MODEL_NAME)

# Utilities: load transcript (prefer JSON)

def load_transcript_text():
    """
    Prefer structured transcript.json if present (created by your pipeline).
    Fallback to transcript.txt otherwise.
    Returns plain text (joined segments) and raw structured captions (list of dicts) if available.
    """
    json_path = Path("transcript.json")
    txt_path = Path("transcript.txt")

    if json_path.exists():
        try:
            with json_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            captions = data.get("captions", [])
            # Build readable text for chunking from captions
            text = " ".join([c.get("text", "") for c in captions])
            return text.strip(), captions
        except Exception as e:
            print("Error reading transcript.json:", e)

    if txt_path.exists():
        with txt_path.open("r", encoding="utf-8") as f:
            text = f.read()
        return text, None

    raise FileNotFoundError("No transcript.json or transcript.txt found in working directory.")

# Chunking

def chunk_text(text, max_chars=CHUNK_MAX_CHARS):
    """
    Split text into sentence-aware chunks up to max_chars. Avoid tiny chunks.
    """
    if not text or not text.strip():
        return []

    # Split into sentences (simple heuristic)
    sentences = re.split(r'(?<=[.!?])\s+', text.replace("\n", " ").strip())
    chunks = []
    buf = ""

    for s in sentences:
        s = s.strip()
        if not s:
            continue
        if len(buf) + len(s) + 1 <= max_chars:
            buf = (buf + " " + s).strip()
        else:
            # push buf if it's not too short
            if len(buf.split()) >= MIN_CHUNK_WORDS:
                chunks.append(buf.strip())
            else:
                # merge with previous chunk if possible, else push anyway
                if chunks:
                    chunks[-1] = (chunks[-1] + " " + buf).strip()
                else:
                    chunks.append(buf.strip())
            buf = s
    if buf:
        if len(buf.split()) >= MIN_CHUNK_WORDS or not chunks:
            chunks.append(buf.strip())
        else:
            chunks[-1] = (chunks[-1] + " " + buf).strip()

    # final pass: merge too-small tail chunks
    merged = []
    for c in chunks:
        if merged and len(c.split()) < MIN_CHUNK_WORDS:
            merged[-1] = merged[-1] + " " + c
        else:
            merged.append(c)
    return merged

# Chroma DB helpers

def get_chroma_client(persist_directory=CHROMA_DIR):
    """
    Create / return chromadb client. Uses duckdb+parquet implementation by default.
    """
    settings = Settings(chroma_db_impl="duckdb+parquet", persist_directory=persist_directory)
    client = PersistentClient(path=CHROMA_DIR)
    return client


def build_db(chunks):
    client = get_chroma_client()

    # delete collection if exists
    try:
        client.delete_collection(COLLECTION_NAME)
    except:
        pass

    col = client.create_collection(name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

    # embeddings
    ids = [f"chunk_{i}" for i in range(len(chunks))]
    embeddings = embedder.encode(chunks, show_progress_bar=False).tolist()

    col.add(
        documents=chunks,
        embeddings=embeddings,
        ids=ids
    )

    return col

# Ollama request wrapper

def ollama_query(model, prompt, max_tokens=512):
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "stream": False
    }
    r = requests.post(OLLAMA_URL, json=payload, timeout=60)
    r.raise_for_status()
    data = r.json()
    # many local instances return {"response": "..."} but some may differ; handle commonly used formats
    if isinstance(data, dict) and "response" in data:
        return data["response"]
    if isinstance(data, dict) and "text" in data:
        return data["text"]
    # fallback: return stringified json
    return json.dumps(data)

# Prompts

SUMMARY_PROMPT = """
You are a video analyst creating an informative synopsis.
Synthesize the provided context into a concise, narrative summary of the video's main topic and key points.
Do NOT just list facts or percentages. Focus on the creator's objective, the subject matter, and the main conclusion.
Ensure the summary flows well and reads naturally.
Use ONLY the context below unless explicitly allowed to use external knowledge.
If the context is empty or insufficient, you may rely on your own knowledge but indicate that you used outside knowledge.

Context:
{context}

Answer:
"""

QA_PROMPT_STRICT = """
Use ONLY the context below. 
Do NOT hallucinate. If the answer is not contained in the context, reply: "NOT_FOUND_IN_TRANSCRIPT".

Context:
{context}

Question: {question}

Answer:
"""

QA_PROMPT_ALLOW_KNOWLEDGE = """
Use the context below to answer the question. If the context does not contain enough information, you may use your general knowledge to answer — but clearly mark which parts are from the transcript and which parts are from your general knowledge.

Context:
{context}

Question: {question}

Answer:
"""

# RAG query logic (with fallback to own knowledge)

def rag_query(question, collection):
    """
    Returns an answer string. If the transcript/context doesn't contain the answer,
    the model is allowed to use its own knowledge (per user request).
    """
    is_summary_q = bool(re.search(r"\b(summariz|summary|summarise|tl;dr)\b", question.lower()))

    # embed query
    q_emb = embedder.encode([question], show_progress_bar=False).tolist()[0]
    n_results = RETRIEVE_FOR_SUMMARY if is_summary_q else RETRIEVE_NORMAL

    # query collection
    # include documents and distances if supported
    try:
        results = collection.query(
            query_embeddings=[q_emb],
            n_results=n_results,
            include=["documents", "distances"]
        )
    except TypeError:
        # older/newer versions may accept different params
        results = collection.query([q_emb], n_results=n_results)

    docs = []
    try:
        docs = results["documents"][0] if results and "documents" in results else results["documents"]
    except Exception:
        # try alternative structure
        if isinstance(results, dict) and "documents" in results:
            docs = results["documents"][0] if isinstance(results["documents"][0], list) else results["documents"]

    # join retrieved context
    context = "\n\n".join([d for d in docs if d]) if docs else ""

    # Heuristic: check overlap between question and context (word intersection)
    def word_set(s):
        return set(re.findall(r"\w{3,}", s.lower()))
    q_words = word_set(question)
    c_words = word_set(context)
    overlap = len(q_words & c_words)

    allow_own_knowledge = False
    if is_summary_q:
        prompt = SUMMARY_PROMPT.replace("{context}", context)
    else:
        # If no context or very low overlap, let model use its own knowledge
        if not context or overlap < RELEVANCE_WORD_OVERLAP:
            allow_own_knowledge = True
            prompt = QA_PROMPT_ALLOW_KNOWLEDGE.replace("{context}", context).replace("{question}", question)
        else:
            prompt = QA_PROMPT_STRICT.replace("{context}", context).replace("{question}", question)

    # If strict mode and context is empty, respond with not-found quickly
    if not allow_own_knowledge and not context:
        return "NOT_FOUND_IN_TRANSCRIPT"

    # Query model
    answer = ollama_query(OLLAMA_MODEL, prompt)

    # If strict mode and model returned powerfully but likely hallucination marker, we can double-check:
    if not allow_own_knowledge and "NOT_FOUND_IN_TRANSCRIPT" in answer:
        return "NOT_FOUND_IN_TRANSCRIPT"

    # If we allowed own knowledge, it's good to mark it clearly (optional)
    if allow_own_knowledge:
        answer = "(Used general knowledge when transcript context was insufficient)\n\n" + answer

    return answer


# Auto-question generator(Suggestions)

def generate_suggestions(text, limit=6):
    prompt = f"""
Generate 5 short, useful and specific questions someone would ask about the following video content, and one of the questions MUST be a request for a summary.
Only output the questions, one per line, with no numbering or extra commentary.

Content:
{text[:2500]}
"""
    resp = ollama_query(OLLAMA_MODEL, prompt, max_tokens=300)
    # Parse lines that look like questions
    lines = [l.strip("-• \t") for l in resp.splitlines() if l.strip()]
    qs = [l for l in lines if l.endswith("?")]
    # fallback: include non-? lines if we don't have enough
    if len(qs) < limit:
        for l in lines:
            if l not in qs:
                qs.append(l)
            if len(qs) >= limit:
                break
    return qs[:limit]

# MAIN CLI

def main():
    print("Loading transcript...")
    try:
        text, structured_captions = load_transcript_text()
    except FileNotFoundError as e:
        print(e)
        return

    print("Chunking transcript...")
    chunks = chunk_text(text, max_chars=CHUNK_MAX_CHARS)
    if not chunks:
        print("No chunks produced from transcript. Exiting.")
        return

    print(f"Building vector DB ({len(chunks)} chunks)...")
    col = build_db(chunks)

    # show suggestions
    print("\nSuggested Questions:")
    try:
        suggestions = generate_suggestions(text)
        for q in suggestions:
            print(" •", q)
    except Exception as e:
        print("Could not generate suggestions:", e)

    # interactive loop
    while True:
        q = input("\nAsk something about the video (or 'exit'): ").strip()
        if not q:
            continue
        if q.lower() == "exit":
            break

        try:
            ans = rag_query(q, col)
        except Exception as e:
            ans = f"Error during RAG query: {e}"

        print("\n>>", ans, "\n")

if __name__ == "__main__":
    main()
