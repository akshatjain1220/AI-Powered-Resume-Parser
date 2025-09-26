#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os, re, json, pdfplumber, docx, pandas as pd, phonenumbers
import spacy
from sentence_transformers import SentenceTransformer, util
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline


# In[2]:


def extract_text_from_pdf(path):
    text = ""
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            text += page.extract_text() + "\n"
    return text

def extract_text_from_docx(path):
    doc = docx.Document(path)
    return "\n".join([p.text for p in doc.paragraphs])

def extract_text(path):
    if path.lower().endswith(".pdf"):
        return extract_text_from_pdf(path)
    elif path.lower().endswith(".docx"):
        return extract_text_from_docx(path)
    elif path.lower().endswith(".txt"):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    else:
        return ""


# In[3]:


def extract_email(text):
    match = re.search(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-z]{2,}", text)
    return match.group(0) if match else None

def extract_phone(text):
    phone_pattern = re.compile(
        r'''(
            (\+?\d{1,3}[\s-]?)?       
            (\(?\d{2,4}\)?[\s-]?)?     
            \d{10,12}                   
        )''', re.VERBOSE)

    matches = phone_pattern.findall(text)
    phones = [match[0] for match in matches]  
    phones = list(set(phones))
    return phones

def extract_links(text):
    links = re.findall(r"https?://[^\s]+", text)
    linkedin = next((l for l in links if "linkedin" in l.lower()), None)
    github = next((l for l in links if "github" in l.lower()), None)
    return linkedin, github


# In[4]:


def normalize_text(text):
    def title_case_word(word):
        return word.capitalize() if word.isupper() else word
    return ' '.join([title_case_word(w) for w in text.split()])


# In[5]:


import json
import warnings


# In[6]:


with open("skills") as f:
    SKILLS = [line.strip().lower() for line in f if line.strip()]

def extract_skills_if_empty(text):
    text_lower = text.lower()
    found_skills = [skill for skill in SKILLS if re.search(r'\b' + re.escape(skill) + r'\b', text_lower)]
    return list(set(found_skills))


# In[7]:


warnings.filterwarnings("ignore", category=UserWarning, module="spacy")
warnings.filterwarnings("ignore", category=FutureWarning, module="tensorflow")
path = "job_skills_ner_model"
loaded_nlp = spacy.load(path)
def extract_skills(text):
    doc = loaded_nlp(text)
    skills = [ent.text for ent in doc.ents if ent.label_ == "SKILL"] 
    return list(set(skills))


# In[8]:


nlp = spacy.load("en_core_web_sm")

def extract_name(text):
    first_lines = text.strip().split('\n')[:5] 
    top_text = ' '.join(first_lines)
    top_text = ' '.join([w.capitalize() if w.isupper() else w for w in top_text.split()])
    doc = nlp(top_text)
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            return ent.text.strip()
    words = top_text.split()
    if len(words) >= 2:
        return ' '.join(words[:3])
    return words[0] if words else None


def extract_education(text, name):
    text = re.sub(r'\n+', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    edu_keywords = [
        "University", 
        "Institute of Technology", 
        "Junior College",
        "College", 
        "School", 
        "Intermediate College"
    ]
    pattern = re.compile(
        r'\b([A-Z][a-zA-Z& ]*?\s+(?:' + '|'.join([re.escape(k) for k in edu_keywords]) + r'))\b',
        re.IGNORECASE
    )
    matches = pattern.findall(text)
    clean_matches = [re.sub(r'\d+', '', m).strip() for m in matches if re.sub(r'\d+', '', m).strip()]
    clean_matches = list(dict.fromkeys(clean_matches))
    if name:
        name_words = [w.lower() for w in name.split()]
        filtered = []
        for edu in clean_matches:
            edu_lower = edu.lower()
            if not any(nw in edu_lower for nw in name_words):
                filtered.append(edu)
        clean_matches = filtered

    return clean_matches



def extract_experience(text, name):
    exp_keywords = ["company", "engineer", "developer", "manager", "intern", "analyst", "consultant"]
    lines = text.splitlines()
    filtered_lines = []
    name_words = [w.lower() for w in name.split()] if name else []
    for line in lines:
        line_lower = line.lower()
        if any(nw in line_lower for nw in name_words):
            continue
        if any(k.lower() in line_lower for k in exp_keywords):
            filtered_lines.append(line.strip())
    return filtered_lines


# In[9]:


path = r"job_skills_ner_model"
loaded_nlp = spacy.load(path)
def extract_skills(text):
    doc = loaded_nlp(text)
    skills = [ent.text for ent in doc.ents if ent.label_ == "SKILL"] 
    return list(set(skills))


# In[10]:


def name_extract_regex(text):
    NAME_REGEX = r"\b([A-Z][a-z]+(?:\s[A-Z]\.)?(?:\s[A-Z][a-z]+){1,2})\b"
    match = re.search(NAME_REGEX, text)
    return match


# In[11]:


from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline
model_name = "google/flan-t5-base"  
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
extractor = pipeline("text2text-generation", model=model, tokenizer=tokenizer)
def extract_skills_google_t5(text):
    prompt = f"Extract skills from this resume:\n{text}"
    output = extractor(prompt, max_length=512)
    skills_text = output[0]['generated_text']
    skills = [s.strip() for s in re.split(r",|\n|;", skills_text) if s.strip()]
    return skills


# In[12]:


def parse_resume(file_path):
    text = extract_text(file_path)
    name = extract_name(text)
    if(name is None):
            name = name_extract_regex(text)
    education = extract_education(text,name)
    experience = extract_experience(text,name)
    email = extract_email(text)
    phones = extract_phone(text)
    linkedin, github = extract_links(text)
    skills = extract_skills(text)
    if(len(skills)==0):
         skills = extract_skills_if_empty(text)

    return {
        "File": os.path.basename(file_path),
        "Name": name,
        "Email": email,
        "Phone": ", ".join(phones),
        "LinkedIn": linkedin,
        "GitHub": github,
        "Skills": ", ".join(skills),
        "Education": " | ".join(education),
        "Experience": " | ".join(experience)
    }



# In[13]:


folder_path = os.path.join("resumes_data")

rows = []
for file in os.listdir(folder_path):
    path = os.path.join(folder_path, file)
    if os.path.isfile(path) and file.lower().endswith((".pdf", ".docx", ".txt")):
        rows.append(parse_resume(path))

df = pd.DataFrame(rows)
df.to_csv("parsed_resumes.csv", index=False)
df.to_excel("parsed_resumes.xlsx", index=False)
df.head()


# In[ ]:




