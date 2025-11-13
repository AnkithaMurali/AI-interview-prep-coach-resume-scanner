import os
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import re

# -----------------------------
# Step 1: Skills dictionary
# -----------------------------
SKILLS = [
    'python', 'java', 'c++', 'javascript', 'react', 'node.js', 'sql',
    'mysql', 'postgresql', 'mongodb', 'aws', 'azure', 'docker', 'kubernetes',
    'tensorflow', 'pytorch', 'machine learning', 'deep learning', 'nlp'
]

# -----------------------------
# Step 2: Skill extraction
# -----------------------------
def extract_skills(text):
    text = text.lower()
    found_skills = [skill for skill in SKILLS if re.search(r'\b' + re.escape(skill) + r'\b', text)]
    return found_skills

# -----------------------------
# Step 3: Skill match score
# -----------------------------
def skill_match_score(jd_skills, resume_skills):
    if not jd_skills:
        return 0.0
    return len(set(jd_skills) & set(resume_skills)) / len(jd_skills)

# -----------------------------
# Step 4: Keyword overlap fallback
# -----------------------------
def keyword_overlap(jd_text, resume_text):
    jd_words = set(jd_text.lower().split())
    resume_words = set(resume_text.lower().split())
    if not jd_words:
        return 0.0
    return len(jd_words & resume_words) / len(jd_words)

# -----------------------------
# Load model
# -----------------------------
model = SentenceTransformer('all-MiniLM-L6-v2')

# -----------------------------
# Paths
# -----------------------------
resume_folder = './resumes/'         # folder with resume1.txt, resume2.txt, ...
jd_folder = './job_descriptions/'    # folder with jd1.txt, jd2.txt, ...

# -----------------------------
# Read files
# -----------------------------
resumes = {}
for file in os.listdir(resume_folder):
    if file.endswith('.txt'):
        with open(os.path.join(resume_folder, file), 'r') as f:
            resumes[file] = f.read()

jds = {}
for file in os.listdir(jd_folder):
    if file.endswith('.txt'):
        with open(os.path.join(jd_folder, file), 'r') as f:
            jds[file] = f.read()

# -----------------------------
# Step 5: Ranking resumes per JD
# -----------------------------
embedding_weight = 0.6
skill_weight = 0.3
keyword_weight = 0.1  # fallback weight

for jd_file, jd_text in jds.items():
    print(f"\n🔹 JD: {jd_file}")
    jd_embedding = model.encode([jd_text])[0]
    jd_skills = extract_skills(jd_text)

    scores = []
    for resume_file, resume_text in resumes.items():
        resume_embedding = model.encode([resume_text])[0]
        cos_sim = cosine_similarity([jd_embedding], [resume_embedding])[0][0]

        resume_skills = extract_skills(resume_text)
        skill_score = skill_match_score(jd_skills, resume_skills)
        missing_skills = list(set(jd_skills) - set(resume_skills))

        # fallback keyword overlap
        kw_overlap = keyword_overlap(jd_text, resume_text)

        final_score = embedding_weight * cos_sim + skill_weight * skill_score + keyword_weight * kw_overlap

        scores.append({
            'resume': resume_file,
            'final_score': final_score,
            'cosine_sim': cos_sim,
            'skills_matched': list(set(jd_skills) & set(resume_skills)),
            'missing_skills': missing_skills
        })

    # Sort by final score descending
    scores = sorted(scores, key=lambda x: x['final_score'], reverse=True)

    # Display top 3
    for i, s in enumerate(scores[:3], 1):
        print(f"Rank {i}: {s['resume']} | Score: {s['final_score']:.4f} | "
              f"Skills matched: {s['skills_matched']} | Missing skills: {s['missing_skills']}")
