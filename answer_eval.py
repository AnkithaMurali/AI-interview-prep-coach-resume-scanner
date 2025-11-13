import json
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import speech_recognition as sr
import numpy as np

# -----------------------------
# 1. Load top-N questions for this candidate
# -----------------------------
with open('output/top_questions.json', 'r') as f:
    top_questions_data = json.load(f)

technical_questions = top_questions_data.get('technical_questions', [])
behavioral_questions = top_questions_data.get('behavioral_questions', [])

all_questions = technical_questions + behavioral_questions

if not all_questions:
    print("No questions found in top_n_questions.json")
    exit()

# -----------------------------
# 2. Load benchmark answers
# -----------------------------
with open('benchmark_answers.json', 'r') as f:
    benchmark_data = json.load(f)

# Map questions to benchmark answers
benchmark_dict = {q['question']: q['benchmark_answer'] for q in benchmark_data['questions']}

# -----------------------------
# 3. Load SentenceTransformer model
# -----------------------------
model = SentenceTransformer('all-MiniLM-L6-v2')

# -----------------------------
# 4. Initialize speech recognizer
# -----------------------------
recognizer = sr.Recognizer()
mic = sr.Microphone()

# -----------------------------
# 5. Loop through questions
# -----------------------------
for i, question in enumerate(all_questions, 1):
    print(f"\nQuestion {i}: {question}")
    benchmark_answer = benchmark_dict.get(question, "")

    if not benchmark_answer:
        print("No benchmark answer found for this question. Skipping...")
        continue

    print("Please answer now... (speak into the microphone)")
    
    # Record audio
    with mic as source:
        recognizer.adjust_for_ambient_noise(source)
        audio = recognizer.listen(source)
    
    # Convert speech to text
    try:
        user_answer = recognizer.recognize_google(audio)
        print(f"Your answer: {user_answer}")
    except sr.UnknownValueError:
        print("Could not understand audio. Moving to next question.")
        continue
    except sr.RequestError as e:
        print(f"Speech Recognition service error: {e}")
        continue

    # -----------------------------
    # 6. Compute similarity score
    # -----------------------------
    embeddings = model.encode([user_answer, benchmark_answer])
    score = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]

    print(f"Similarity score: {score:.2f}")

    # -----------------------------
    # 7. Provide feedback
    # -----------------------------
    if score >= 0.8:
        feedback = "Excellent answer!"
    elif score >= 0.6:
        feedback = "Good answer, can improve further."
    elif score >= 0.4:
        feedback = "Average answer, try to include more key points."
    else:
        feedback = "Poor answer, missing important points."

    print("Feedback:", feedback)

print("\nAll questions answered.")
