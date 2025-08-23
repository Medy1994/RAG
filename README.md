import os
import sys
import glob
import textwrap

import ollama
import PyPDF2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ------------------------------
# 🔧 CONFIG
# ------------------------------
FOLDER_PATH = r"C:\Users\91997\Desktop\Extra\sid chaudhari\7th Mechanical\machine Design"
GEN_MODEL = "deepseek-r1:1.5b"   # change if you use another model
CHUNK_SIZE = 500  # characters


# ------------------------------
# 📂 Load files
# ------------------------------
def load_files(folder_path):
    docs = []
    file_count = 0

    # PDFs
    for filepath in glob.glob(os.path.join(folder_path, "*.pdf")):
        try:
            with open(filepath, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                text = ""
                for page in reader.pages:
                    text += page.extract_text() or ""
                docs.append(text)
                file_count += 1
        except Exception as e:
            print(f"⚠️ Could not read PDF {filepath}: {e}")

    # TXT
    for filepath in glob.glob(os.path.join(folder_path, "*.txt")):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                text = f.read()
                docs.append(text)
                file_count += 1
        except Exception as e:
            print(f"⚠️ Could not read TXT {filepath}: {e}")

    return docs, file_count


# ------------------------------
# ✂️ Split into chunks
# ------------------------------
def chunk_text(text, chunk_size=500):
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]


# ------------------------------
# 🧮 Vector Index (TF-IDF)
# ------------------------------
def build_index(chunks):
    vectorizer = TfidfVectorizer().fit(chunks)
    vectors = vectorizer.transform(chunks)
    return vectorizer, vectors


def retrieve(query, vectorizer, vectors, chunks, top_k=5):
    q_vec = vectorizer.transform([query])
    sims = cosine_similarity(q_vec, vectors).flatten()
    idxs = sims.argsort()[-top_k:][::-1]
    return [chunks[i] for i in idxs]


# ------------------------------
# ✅ Check Ollama model
# ------------------------------
def check_model(model_name):
    try:
        models = ollama.list()
        names = []
        for m in models.get("models", []):
            if "name" in m:
                names.append(m["name"])
            elif "model" in m:
                names.append(m["model"])

        if model_name not in names:
            print(f"❌ Model '{model_name}' not found in Ollama.")
            print("👉 Run `ollama list` to see installed models.")
            print("👉 Pull model with:  ollama pull", model_name)
            sys.exit(1)
        else:
            print(f"✅ Found Ollama model: {model_name}")
    except Exception as e:
        print("⚠️ Could not connect to Ollama. Is it running?")
        print("Error:", e)
        sys.exit(1)


# ------------------------------
# 🤖 Ask Question
# ------------------------------
def ask_question(query):
    retrieved = retrieve(query, vectorizer, vectors, chunks, top_k=5)
    context = "\n".join(retrieved)

    prompt = f"""You are an assistant for answering questions.
Use the following context to answer the question.

Context:
{context}

Question:
{query}

Answer clearly and concisely:
"""

    response = ollama.chat(
        model=GEN_MODEL,
        messages=[{"role": "user", "content": prompt}]
    )

    return retrieved, response["message"]["content"]


# ------------------------------
# 🚀 MAIN
# ------------------------------
if __name__ == "__main__":
    # 1. Load docs
    docs, count = load_files(FOLDER_PATH)
    print(f"📂 Loaded {count} files.")

    # 2. Chunk
    chunks = []
    for d in docs:
        chunks.extend(chunk_text(d, CHUNK_SIZE))
    print(f"📑 Total chunks created: {len(chunks)}")

    if not chunks:
        print("⚠️ No text chunks found. Check your folder path or files.")
        sys.exit(1)

    # 3. Build index
    vectorizer, vectors = build_index(chunks)

    # 4. Check Ollama
    check_model(GEN_MODEL)

    # 5. Start Q/A loop
    print("\n🤖 Ask me questions about your folder files!")
    print("Type 'exit' to quit.\n")

    while True:
        query = input("You: ")
        if query.lower() in ["exit", "quit", "q"]:
            print("👋 Goodbye!")
            break

        docs, ans = ask_question(query)
        print("\n📖 Answer:\n")
        print(textwrap.fill(ans, width=80))
        print("\n📚 Context used (top 2 chunks):\n")
        for d in docs[:2]:
            print("- " + d[:200].replace("\n", " ") + "...")
        print("\n" + "="*80 + "\n")
