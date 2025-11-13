# build_faiss_index.py
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Load model
print("Loading model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load documents
with open("resume.txt", "r") as f:
    resume_text = f.read()

with open("job_description.txt", "r") as f:
    jd_text = f.read()

documents = [resume_text, jd_text]

# Generate embeddings
print("Generating embeddings...")
embeddings = model.encode(documents, convert_to_numpy=True)

# Normalize embeddings (helps cosine similarity)
faiss.normalize_L2(embeddings)

# Create FAISS index
dimension = embeddings.shape[1]  # embedding size
index = faiss.IndexFlatIP(dimension)  # IP = inner product (cosine similarity after normalization)

# Add embeddings to index
index.add(embeddings)

print("FAISS index built successfully!")
print(f"Number of vectors in index: {index.ntotal}")

# Save index to file
faiss.write_index(index, "resume_jd.index")
print("Index saved as resume_jd.index")
