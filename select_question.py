from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import json
import os

# -----------------------------
# 1. Load model
# -----------------------------
model = SentenceTransformer('all-MiniLM-L6-v2')

# -----------------------------
# 2. Load question banks
# -----------------------------
with open('question_templates/technical_questions.txt', 'r') as f:
    technical_questions = [line.strip() for line in f if line.strip()]

with open('question_templates/behavioral_questions.txt', 'r') as f:
    behavioral_questions = [line.strip() for line in f if line.strip()]

# -----------------------------
# 3. Load JD and Resume
# -----------------------------
with open('job_descriptions/jd1.txt', 'r') as f:
    jd_text = f.read()

with open('resumes/resume1.txt', 'r') as f:
    resume_text = f.read()

# Combine JD + resume as context
context_text = jd_text + " " + resume_text

# -----------------------------
# 4. Encode context and questions
# -----------------------------
context_embedding = model.encode([context_text])[0]
tech_embeddings = model.encode(technical_questions)
behav_embeddings = model.encode(behavioral_questions)

# -----------------------------
# 5. Compute similarities
# -----------------------------
tech_similarities = cosine_similarity([context_embedding], tech_embeddings)[0]
behav_similarities = cosine_similarity([context_embedding], behav_embeddings)[0]

# -----------------------------
# 6. Pick top 3-4 questions
# -----------------------------
top_n = 4

tech_top_idx = np.argsort(-tech_similarities)[:top_n]
behav_top_idx = np.argsort(-behav_similarities)[:top_n]

tech_top_questions = [technical_questions[idx] for idx in tech_top_idx]
behav_top_questions = [behavioral_questions[idx] for idx in behav_top_idx]

# -----------------------------
# 7. Print results to console
# -----------------------------
print("Top Technical Questions:\n")
for q in tech_top_questions:
    print("-", q)

print("\nTop Behavioral Questions:\n")
for q in behav_top_questions:
    print("-", q)

# -----------------------------
# 8. Save results to JSON
# -----------------------------
output_data = {
    "technical_questions": tech_top_questions,
    "behavioral_questions": behav_top_questions
}

os.makedirs("output", exist_ok=True)
with open("output/top_questions.json", "w") as f:
    json.dump(output_data, f, indent=4)

print("\n✅ Questions saved to output/top_questions.json")
