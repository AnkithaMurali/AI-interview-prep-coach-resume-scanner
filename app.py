import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import json
import speech_recognition as sr
from nltk.tokenize import word_tokenize
import nltk
nltk.download('punkt')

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
# 3. Load benchmark answers
# -----------------------------
with open('benchmark_answers.json', 'r') as f:
    benchmark_data = json.load(f)
benchmark_dict = {q['question']: q['benchmark_answer'] for q in benchmark_data['questions']}

# -----------------------------
# Behavioral scoring function
# -----------------------------
def behavioral_score(answer):
    tokens = word_tokenize(answer.lower())
    total_words = len(tokens)
    unique_words = len(set(tokens))
    richness = unique_words / total_words if total_words > 0 else 0

    soft_skills = ['leadership', 'teamwork', 'initiative', 'problem-solving', 
                   'communication', 'adaptability', 'collaboration']
    keyword_hits = sum([1 for word in soft_skills if word in tokens])
    
    score = 0.6 * richness + 0.4 * (keyword_hits / len(soft_skills))
    return min(score, 1.0)

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("Smart Interview Prep AI 🚀")

resume_file = st.file_uploader("Upload Resume (.txt)", type=["txt"])
jd_file = st.file_uploader("Upload Job Description (.txt)", type=["txt"])

if resume_file and jd_file:
    resume_text = resume_file.read().decode("utf-8")
    jd_text = jd_file.read().decode("utf-8")

    context_text = resume_text + " " + jd_text
    context_embedding = model.encode([context_text])[0]

    tech_embeddings = model.encode(technical_questions)
    behav_embeddings = model.encode(behavioral_questions)

    tech_sim = cosine_similarity([context_embedding], tech_embeddings)[0]
    behav_sim = cosine_similarity([context_embedding], behav_embeddings)[0]

    top_n = 3
    tech_idx = np.argsort(-tech_sim)[:top_n]
    behav_idx = np.argsort(-behav_sim)[:top_n]

    recognizer = sr.Recognizer()
    
    st.subheader("Top Technical Questions")
    for i, idx in enumerate(tech_idx):
        q = technical_questions[idx]
        st.write(f"**Q{i+1}: {q}**")
        if st.button(f"Answer Q{i+1}"):
            with sr.Microphone() as source:
                st.info("Listening... Speak now!")
                audio = recognizer.listen(source)
                try:
                    answer = recognizer.recognize_google(audio)
                    st.write("Your Answer:", answer)
                    benchmark_answer = benchmark_dict.get(q, "")
                    answer_emb = model.encode([answer])[0]
                    benchmark_emb = model.encode([benchmark_answer])[0]
                    score = cosine_similarity([answer_emb], [benchmark_emb])[0][0]
                    st.success(f"Similarity Score: {score:.2f}")
                    if score > 0.7:
                        st.write("✅ Great! Your answer is strong.")
                    elif score > 0.4:
                        st.write("⚠️ Good, but can improve.")
                    else:
                        st.write("❌ Needs improvement. Refer to benchmark answer.")
                except Exception as e:
                    st.error("Could not recognize speech. Try again.")

    st.subheader("Top Behavioral Questions")
    for i, idx in enumerate(behav_idx):
        q = behavioral_questions[idx]
        st.write(f"**Q{i+1}: {q}**")
        if st.button(f"Answer B{i+1}"):
            with sr.Microphone() as source:
                st.info("Listening... Speak now!")
                audio = recognizer.listen(source)
                try:
                    answer = recognizer.recognize_google(audio)
                    st.write("Your Answer:", answer)
                    score = behavioral_score(answer)
                    st.success(f"Behavioral Score: {score:.2f}")
                    if score >= 0.8:
                        st.write("✅ Excellent answer!")
                    elif score >= 0.6:
                        st.write("⚠️ Good answer, can improve.")
                    elif score >= 0.4:
                        st.write("⚠️ Average answer, try to include more key points.")
                    else:
                        st.write("❌ Needs improvement. Focus on clarity and key points.")
                except Exception as e:
                    st.error("Could not recognize speech. Try again.")
