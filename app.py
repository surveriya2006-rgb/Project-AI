import json
import os
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    import altair as alt
except Exception:
    alt = None


def load_careers(path: str) -> List[Dict]:
    """Load careers dataset from JSON file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"careers.json not found at {p}")
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("careers", [])


def normalize_skill(s: str) -> str:
    return s.strip().lower()


def skills_to_text(skills: List[str]) -> str:
    return " ".join([normalize_skill(s) for s in skills])


def compute_similarity(user_skills: List[str], careers: List[Dict]) -> List[Tuple[Dict, float]]:
    """Compute TF-IDF cosine similarity between user skills and each career's required skills.

    Returns list of tuples (career_dict, similarity_score)
    """
    user_text = skills_to_text(user_skills)
    career_texts = [skills_to_text(c.get("required_skills", [])) for c in careers]
    corpus = [user_text] + career_texts
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf = vectorizer.fit_transform(corpus)
    # cosine similarity between first vector (user) and rest
    sims = cosine_similarity(tfidf[0:1], tfidf[1:]).flatten()
    results = list(zip(careers, sims.tolist()))
    results.sort(key=lambda x: x[1], reverse=True)
    return results


def skill_gap_analysis(user_skills: List[str], career_skills: List[str]) -> Dict:
    """Return matched skills, missing skills and match percentage."""
    user_set = set(normalize_skill(s) for s in user_skills if s.strip())
    req_set = set(normalize_skill(s) for s in career_skills if s.strip())
    matched = sorted(list(user_set & req_set))
    missing = sorted(list(req_set - user_set))
    match_pct = 0.0
    if req_set:
        match_pct = round(100.0 * len(matched) / len(req_set), 1)
    return {"matched": matched, "missing": missing, "match_pct": match_pct}


def generate_openai_roadmap(api_key: str, user_profile: Dict, career: Dict) -> Dict:
    """Optional: use OpenAI to generate dynamic roadmap and projects.

    If OpenAI isn't available or fails, return the static career roadmap.
    """
    try:
        import openai
        openai.api_key = api_key
    except Exception:
        return {"roadmap": career.get("roadmap", []), "projects": career.get("projects", []), "advice": ""}

    prompt = (
        f"You are a career mentor. Given the user profile {user_profile} and the target career {career['title']},"
        " generate a concise 6-step personalized learning roadmap, 5 project ideas, and a short career advice paragraph."
    )

    try:
        resp = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=600,
        )
        text = resp["choices"][0]["message"]["content"].strip()
        # Very simple parsing: return text as advice and keep static lists as fallback
        return {"roadmap": career.get("roadmap", []), "projects": career.get("projects", []), "advice": text}
    except Exception:
        return {"roadmap": career.get("roadmap", []), "projects": career.get("projects", []), "advice": ""}


def format_roadmap_text(user_profile: Dict, career_title: str, roadmap: List[str], certifications: List[str], projects: List[str], salary_range: str, gap: Dict) -> str:
    lines = []
    lines.append(f"Career Roadmap — {career_title}")
    lines.append("\nUser Profile:")
    lines.append(f"Skills: {', '.join(user_profile.get('skills', []))}")
    lines.append(f"Interests: {user_profile.get('interests', '')}")
    lines.append(f"Education: {user_profile.get('education', '')}")
    lines.append(f"\nMatch: {gap.get('match_pct', 0)}%")
    lines.append(f"Missing skills: {', '.join(gap.get('missing', []))}\n")
    lines.append("Recommended Roadmap:")
    for i, step in enumerate(roadmap, 1):
        lines.append(f"{i}. {step}")
    lines.append("\nRecommended Certifications:")
    for c in certifications:
        lines.append(f"- {c}")
    lines.append("\nProject Ideas:")
    for p in projects:
        lines.append(f"- {p}")
    lines.append(f"\nEstimated Salary Range: {salary_range}")
    return "\n".join(lines)


def main():
    st.set_page_config(page_title="AI Career Mentor", layout="wide")
    st.title("🎯 AI Career Mentor — Personalized Career Roadmap Generator")

    # Sidebar inputs
    st.sidebar.header("Profile Inputs")
    skills_input = st.sidebar.text_area("Enter your skills (comma-separated)", value="python, sql, pandas")
    interests = st.sidebar.text_input("Interests (comma-separated)", value="data, machine learning")
    education = st.sidebar.selectbox("Highest education level", ["High School", "Associate", "Bachelor's", "Master's", "PhD", "Other"])
    openai_key = st.sidebar.text_input("OpenAI API Key (optional)", type="password")
    top_k = st.sidebar.slider("Number of recommendations", min_value=1, max_value=5, value=3)
    run_button = st.sidebar.button("Generate Roadmap")

    # Load careers data
    try:
        careers = load_careers(Path(__file__).parent / "careers.json")
    except Exception as e:
        st.error(f"Error loading careers dataset: {e}")
        return

    # Show small dataset summary
    st.sidebar.markdown(f"**Careers in DB:** {len(careers)}")

    if not run_button:
        st.info("Fill inputs on the left and click 'Generate Roadmap' to see recommendations.")
        return

    user_skills = [s.strip() for s in skills_input.split(",") if s.strip()]
    user_profile = {"skills": user_skills, "interests": interests, "education": education}

    # Compute similarities
    try:
        results = compute_similarity(user_skills, careers)
    except Exception as e:
        st.error(f"Error during similarity computation: {e}")
        return

    # Top matches
    top_results = results[:top_k]

    # Similarity chart data
    chart_df = pd.DataFrame({
        "career": [r[0]["title"] for r in top_results],
        "similarity": [round(r[1] * 100, 1) for r in top_results],
    })

    st.markdown("---")
    st.subheader("Top Career Recommendations")

    # Display top recommendations in columns
    for idx, (career, score) in enumerate(top_results, 1):
        sim_pct = round(score * 100, 1)
        col1, col2 = st.columns([3, 2])
        with col1:
            st.markdown(f"**{idx}. {career['title']}** — *{career.get('salary_range','N/A')}*")
            st.progress(int(min(sim_pct, 100)))
            st.caption(f"Similarity: {sim_pct}%")
        with col2:
            gap = skill_gap_analysis(user_skills, career.get("required_skills", []))
            st.metric(label="Skill Match", value=f"{gap['match_pct']}%", delta=f"{len(gap['matched'])}/{len(career.get('required_skills',[]))} matched")

        st.markdown("---")

    # Charts
    if alt is not None and not chart_df.empty:
        st.subheader("Similarity Scores")
        chart = alt.Chart(chart_df).mark_bar().encode(x=alt.X("career", sort="-y"), y="similarity", tooltip=["career", "similarity"]) \
            .properties(height=250)
        st.altair_chart(chart, use_container_width=True)

    # Detailed sections for each selected career
    st.subheader("Detailed Analysis & Roadmaps")
    for career, score in top_results:
        sim_pct = round(score * 100, 1)
        with st.expander(f"{career['title']} — {sim_pct}% similarity"):
            gap = skill_gap_analysis(user_skills, career.get("required_skills", []))
            left, right = st.columns(2)
            with left:
                st.markdown("**Your Skills**")
                if user_skills:
                    st.write(user_skills)
                else:
                    st.warning("No skills provided")
                st.markdown("**Required Skills**")
                st.write(career.get("required_skills", []))
                if gap.get("missing"):
                    st.warning(f"Missing skills: {', '.join(gap.get('missing'))}")
                else:
                    st.success("You have all the required skills listed for this role!")

            with right:
                st.markdown("**Skill Match Visualization**")
                mm_df = pd.DataFrame({
                    "metric": ["Match %"],
                    "value": [gap.get("match_pct")]
                })
                if alt is not None:
                    bar = alt.Chart(mm_df).mark_bar().encode(x=alt.X("metric"), y=alt.Y("value", scale=alt.Scale(domain=[0, 100])), tooltip=["value"]) \
                        .properties(height=120)
                    st.altair_chart(bar, use_container_width=True)
                else:
                    st.write(f"Match: {gap.get('match_pct')}%")

            # Roadmap (static or dynamic)
            roadmap = career.get("roadmap", [])
            projects = career.get("projects", [])
            advice = ""
            if openai_key:
                try:
                    with st.spinner("Generating personalized roadmap with OpenAI..."):
                        ai_out = generate_openai_roadmap(openai_key, user_profile, career)
                        # Use AI output if provided
                        if ai_out.get("roadmap"):
                            roadmap = ai_out.get("roadmap")
                        if ai_out.get("projects"):
                            projects = ai_out.get("projects")
                        advice = ai_out.get("advice", "")
                except Exception as e:
                    st.error(f"OpenAI generation failed: {e}")

            st.markdown("**Roadmap**")
            for i, step in enumerate(roadmap, 1):
                st.markdown(f"{i}. {step}")

            st.markdown("**Suggested Certifications**")
            for cert in career.get("certifications", []):
                st.write(f"- {cert}")

            st.markdown("**Project Suggestions**")
            for p in projects:
                st.write(f"- {p}")

            if advice:
                st.markdown("**Personalized Career Advice**")
                st.write(advice)

            st.markdown(f"**Estimated Salary Range:** {career.get('salary_range', 'N/A')}")

            # Download roadmap as text file
            content = format_roadmap_text(user_profile, career['title'], roadmap, career.get('certifications', []), projects, career.get('salary_range', ''), gap)
            st.download_button(label="Download Roadmap (TXT)", data=content, file_name=f"roadmap_{career['title'].replace(' ', '_')}.txt")

    st.markdown("---")
    st.markdown("**Future scalability note:** The app uses TF-IDF + cosine similarity for lightweight matching; for improved recommendations you can add embeddings, weighted skills, user history, and a datastore for scaling.")


if __name__ == "__main__":
    main()
