from sentence_transformers import SentenceTransformer, util

# Load model
print("Loading model...")
model = SentenceTransformer('all-MiniLM-L6-v2')

# Example resume + job description
resume_text = "I am a software engineer with experience in Python and machine learning."
job_text = "Looking for a backend developer with strong SQL and API development skills."

# Generate embeddings
resume_emb = model.encode(resume_text, convert_to_tensor=True)
job_emb = model.encode(job_text, convert_to_tensor=True)

# Compute cosine similarity
similarity = util.cos_sim(resume_emb, job_emb)

print("\nResume:", resume_text)
print("Job:", job_text)
print("Cosine Similarity Score:", similarity.item())
