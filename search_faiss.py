# search_faiss.py
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Load model
print("Loading model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load FAISS index
print("Loading FAISS index...")
index = faiss.read_index("resume_jd.index")

# Re-load documents (must be in same order as when indexing)
with open("resume.txt", "r") as f:
    resume_text = f.read()

with open("job_description.txt", "r") as f:
    jd_text = f.read()

documents = [resume_text, jd_text]

# Ask user for a query
query = input("\nEnter text to search (e.g. paste a job description or skill):\n")

# Encode and normalize query
query_embedding = model.encode([query], convert_to_numpy=True)
faiss.normalize_L2(query_embedding)

# Search in FAISS
k = 2  # top 2 results
D, I = index.search(query_embedding, k)

print("\nTop matches:")
for rank, (score, idx) in enumerate(zip(D[0], I[0])):
    print(f"\nRank {rank+1} | Score: {score:.4f}")
    print(f"Matched text:\n{documents[idx][:500]}...")  # print first 500 chars
