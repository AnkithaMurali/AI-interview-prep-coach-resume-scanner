import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import pickle

# Paths
RESUME_DIR = "resumes"
JD_DIR = "job_descriptions"
INDEX_FILE = "resume_index.faiss"
META_FILE = "resume_metadata.pkl"

# Load model
model = SentenceTransformer("all-MiniLM-L6-v2")

# ----- Step 1: Load resumes -----
resume_texts = []
metadata = []
for filename in os.listdir(RESUME_DIR):
    if filename.endswith(".txt"):
        path = os.path.join(RESUME_DIR, filename)
        with open(path, "r", encoding="utf-8") as f:
            resume_texts.append(f.read())
            metadata.append(filename)

# ----- Step 2: Encode resumes -----
embeddings = model.encode(resume_texts, convert_to_numpy=True)
faiss.normalize_L2(embeddings)  # for cosine similarity

# ----- Step 3: Build FAISS index -----
dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(embeddings)

# ----- Step 4: Save index and metadata -----
faiss.write_index(index, INDEX_FILE)
with open(META_FILE, "wb") as f:
    pickle.dump(metadata, f)

print(f"Ingested {len(resume_texts)} resumes into FAISS")
