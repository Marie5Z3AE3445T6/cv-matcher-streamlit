import streamlit as st
import os
import re
import pdfplumber
import pandas as pd
import shutil
import tempfile
from sentence_transformers import SentenceTransformer

# --- 1. CORE PIPELINE FUNCTIONS ---

def clean_name_string(name):
    if not name:
        return ""
    cleaned = re.sub(r'\b(cv|resume|curriculum|vitae|portfolio|v1|v2|2025|2026|msc|bsc|ba|ma|phd)\b', '', name, flags=re.IGNORECASE)
    cleaned = re.sub(r'^[\s_\(\)-]+|[\s_\(\)-]+$', '', cleaned)
    return " ".join(cleaned.split()).title().strip()

def clean_filename_fallback(filename):
    base_name = filename.replace('.pdf', '').replace('.PDF', '')
    cleaned = re.sub(r'\b(cv|resume|curriculum|vitae|portfolio|v1|v2|2025|2026|msc|bsc)\b', ' ', base_name, flags=re.IGNORECASE)
    cleaned = re.sub(r'[\d_\(\)]+', ' ', cleaned)
    cleaned = re.sub(r'\s*-\s*', '-', cleaned)
    result = " ".join(cleaned.split()).title().strip()
    return result if len(result) > 2 else "Unknown Candidate"

def make_chunks(text, size=400):
    lines = [l.strip() for l in text.split("\n") if len(l.strip())]
    chunks, cur = [], ""
    for l in lines:
        if cur and len(cur) + len(l) > size:
            chunks.append(cur)
            cur = l
        else:
            cur = (cur + " " + l).strip()
    if cur:
        chunks.append(cur)
    return chunks

def extract_requirements(text, min_len=25):
    clean_text = text.replace("(cid:127)", "•")
    lines = [l.strip() for l in clean_text.split("\n") if l.strip()]
    lines = [l for l in lines if not re.search(r"\bPage \d+\b", l)]

    sections, current, buf = {}, "START", []
    keep_pattern = r"RESPONSIBILIT|REQUIRE|QUALIFICATION|SKILL|MUST|NICE|EXPERIENCE|PROFILE|LANGUAGE|ROLE|STACK|TECHNOLOG|COMPETEN"

    for l in lines:
        if l.isupper() and 1 <= len(l.split()) <= 8 and len(l) > 3:
            sections[current] = buf
            current, buf = l, []
        else:
            buf.append(l)
    sections[current] = buf

    reqs = []
    for title, sec_lines in sections.items():
        if not re.search(keep_pattern, title) or "KNOCK" in title:
            continue
        for l in sec_lines:
            l = l.lstrip("• ").strip()
            if reqs and (l[:1].islower() or reqs[-1].endswith((",", " and", " or"))):
                reqs[-1] += " " + l
            else:
                reqs.append(l)

    reqs = [r for r in reqs if len(r) >= min_len]
    if len(reqs) < 5:
        reqs = [l.lstrip("• ").strip() for l in lines if len(l) >= min_len]
    return reqs

def dynamic_categorize_requirement(req_text):
    text_lower = req_text.lower()
    if any(k in text_lower for k in ["language", "languages", "fluent", "bilingual", "native", "mother tongue", "cefr", "b2", "c1", "c2", "speaking", "spoken", "written", "verbal"]):
        return "Languages & Communication", 0.20
    elif any(k in text_lower for k in ["experience", "years", "degree", "master", "bachelor", "phd", "education", "background", "studying", "graduated", "student", "internship"]):
        return "Experiences & Education", 0.30
    else:
        return "Essential Characteristics", 0.50

# --- 2. PIPELINE EXECUTION ---

def run_cv_matching_pipeline(jd_file_path, cv_folder_path, model):
    jd_text = ""
    with pdfplumber.open(jd_file_path) as pdf:
        for page in pdf.pages:
            extracted = page.extract_text()
            if extracted:
                jd_text += extracted + "\n"
    jd_text = jd_text.strip()
    requirements = extract_requirements(jd_text)

    categorized_requirements = []
    category_inspection = {}
    for req in requirements:
        cat, weight = dynamic_categorize_requirement(req)
        categorized_requirements.append({"text": req, "category": cat, "weight": weight})
        if cat not in category_inspection:
            category_inspection[cat] = {"weight": weight, "items": []}
        category_inspection[cat]["items"].append(req)

    candidate_names, candidate_texts = [], []
    pdf_files = sorted([f for f in os.listdir(cv_folder_path) if f.lower().endswith('.pdf')])

    for filename in pdf_files:
        file_path = os.path.join(cv_folder_path, filename)
        text_blocks = []
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                text_blocks.append(page.extract_text() or "")
        cleaned_text = "\n".join(text_blocks).strip()
        candidate_texts.append(cleaned_text)
        candidate_names.append(clean_filename_fallback(filename))

    weighted_rows = []
    for i, (name, text) in enumerate(zip(candidate_names, candidate_texts)):
        chunks = make_chunks(text)
        if not chunks:
            continue
        ch_vecs = model.encode(chunks, normalize_embeddings=True)

        category_scores = {}
        total_weighted_score = 0
        total_weight_sum = 0

        for cat_name in category_inspection.keys():
            cat_reqs = [r for r in categorized_requirements if r["category"] == cat_name]
            if not cat_reqs:
                continue
            cat_req_texts = [r["text"] for r in cat_reqs]
            cat_weight = cat_reqs[0]["weight"]

            cat_req_vecs = model.encode(cat_req_texts, normalize_embeddings=True)
            sim_cat = cat_req_vecs @ ch_vecs.T
            cat_score = float(sim_cat.max(axis=1).mean() * 100)

            category_scores[cat_name] = round(cat_score, 1)
            total_weighted_score += cat_score * cat_weight
            total_weight_sum += cat_weight

        final_weighted_score = round(total_weighted_score / total_weight_sum, 1) if total_weight_sum > 0 else 0.0
        row_data = {"Candidate": name, "Weighted Score (%)": final_weighted_score}
        for cat_name, score_val in category_scores.items():
            row_data[f"Score: {cat_name}"] = score_val
        weighted_rows.append(row_data)

    ranking_df = pd.DataFrame(weighted_rows).sort_values("Weighted Score (%)", ascending=False).reset_index(drop=True)
    return ranking_df

# --- 3. STREAMLIT INTERFACE SETUP ---

# Configure Page Settings
st.set_page_config(page_title="🤖 CV Matcher", layout="wide")
st.title("🤖 AI CV Matcher & Screener")
st.markdown("Upload a Job Description and candidate resumes to evaluate alignment using semantic models.")

# Cache model loading to prevent reloading on user interactions
@st.cache_resource
def load_model():
    # Using a smaller model is highly recommended for lightweight cloud environments like Streamlit Community Cloud
    # 'all-MiniLM-L6-v2' is fast, lightweight, and fits into standard CPU instances easily
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return model

try:
    model = load_model()
except Exception as e:
    st.error(f"Error loading semantic model: {e}")
    model = None

col1, col2 = st.columns(2)

with col1:
    jd_file = st.file_uploader("📂 Upload Job Description (PDF)", type=["pdf"])

with col2:
    cv_files = st.file_uploader("📂 Upload Candidate CVs (PDF)", type=["pdf"], accept_multiple_files=True)

if st.button("🏆 Run Evaluation Pipeline", type="primary"):
    if not jd_file or not cv_files:
        st.warning("⚠️ Please upload both the Job Description and at least one CV.")
    elif model is None:
        st.error("⚠️ Model failed to load. Cannot process pipeline.")
    else:
        with st.spinner("Processing semantic evaluation pipeline..."):
            with tempfile.TemporaryDirectory() as tmp_dir:
                cv_folder = os.path.join(tmp_dir, "cvs")
                os.makedirs(cv_folder, exist_ok=True)

                # Write job description to temporary location
                jd_path = os.path.join(tmp_dir, jd_file.name)
                with open(jd_path, "wb") as f:
                    f.write(jd_file.getbuffer())

                # Write CVs to folder
                for cv in cv_files:
                    cv_path = os.path.join(cv_folder, cv.name)
                    with open(cv_path, "wb") as f:
                        f.write(cv.getbuffer())

                # Execute pipeline
                try:
                    df_results = run_cv_matching_pipeline(jd_path, cv_folder, model)
                    st.success("🔥 Pipeline executed successfully!")
                    st.dataframe(df_results, use_container_width=True)
                except Exception as ex:
                    st.error(f"An error occurred during pipeline execution: {ex}")
