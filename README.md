# AI Career Mentor — Personalized Career Roadmap Generator

This project provides an end-to-end Streamlit app that recommends top career paths based on user skills, performs skill-gap analysis, and generates structured learning roadmaps. Optional OpenAI integration can be used for dynamic personalized roadmap and advice.

Files
- `careers.json` — dataset of 15 careers with skills, roadmap, certifications, projects, and salary ranges.
- `app.py` — Streamlit application with ML matching and UI.
- `requirements.txt` — Python dependencies.

Quick start
1. Create a Python virtual environment and activate it.

```bash
python -m venv venv
venv\Scripts\activate    # Windows
```

2. Install dependencies

```bash
pip install -r requirements.txt
```

3. Run the app

```bash
streamlit run app.py
```

Usage notes
- Enter your skills (comma-separated), interests, and education level in the sidebar.
- Optionally paste your OpenAI API key to generate dynamic personalized roadmaps and advice.
- Click "Generate Roadmap" to compute recommendations and view similarity scores, gap analysis, charts, and download roadmaps.

Development notes & future scaling
- The matching model uses `TfidfVectorizer` + cosine similarity for transparency and speed.
- For better semantic matching, swap TF-IDF for sentence embeddings (OpenAI embeddings or SBERT) and store vectors in a vector DB.
- Add weighting to skills, track user interactions, and add persistence (database) for user profiles.

License
This is example/demo code — use and adapt as needed.
