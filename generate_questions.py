# generate_questions.py

import random

RESUME_FILE = "/Users/apple/Desktop/sde projects - final/resume-matcher/resumes/resume2.txt"
JD_FILE = "/Users/apple/Desktop/sde projects - final/resume-matcher/job_descriptions/jd2.txt"

TECH_FILE = "question_templates/technical_questions.txt"
BEHAV_FILE = "question_templates/behavioral_questions.txt"

# Load questions
with open(TECH_FILE, "r") as f:
    tech_questions = [line.strip() for line in f if line.strip()]

with open(BEHAV_FILE, "r") as f:
    behav_questions = [line.strip() for line in f if line.strip()]

# Load resume + JD
with open(RESUME_FILE, "r") as f:
    resume_text = f.read()

with open(JD_FILE, "r") as f:
    jd_text = f.read()

# For now, just pick random questions
num_tech = 3
num_behav = 2

selected_tech = random.sample(tech_questions, num_tech)
selected_behav = random.sample(behav_questions, num_behav)

print("----- Technical Questions -----")
for q in selected_tech:
    print("-", q)

print("\n----- Behavioral Questions -----")
for q in selected_behav:
    print("-", q)
