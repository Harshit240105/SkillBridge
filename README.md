# SkillBridge

**AST + RAG Evidence Engine for GitHub Competency Verification**

SkillBridge is an AI-powered developer competency verification and career-readiness platform that evaluates a candidate's real-world GitHub codebase against a target Job Description (JD). Instead of relying on static resume keyword matching, SkillBridge parses version-controlled source code into Abstract Syntax Tree (AST) units, indexes semantic embeddings in a vector database, and uses an **LLM-as-a-Judge** pipeline to verify authentic engineering implementation—complete with clickable GitHub file/line citations and personalized gap-remediation tasks.

---

## Key Features

* **Tree-sitter AST Code Chunking:** Fetches non-forked public repositories via the GitHub REST API, scans dependency manifests (`package.json`, `requirements.txt`, `pom.xml`, `Dockerfile`), and extracts syntactically complete functions, methods, and classes with exact `start_line` and `end_line` metadata.
* **Structured JD Decomposition:** Uses Gemini Structured Outputs (`gemini-2.5-flash`) to parse unstructured Job Descriptions into weighted competencies across three priority tiers: `must_have` ($2.0\times$), `architecture_pattern` ($1.5\times$), and `nice_to_have` ($1.0\times$).
* **Dense Semantic Retrieval:** Batch-embeds extracted code chunks with `gemini-embedding-001` into an in-memory **ChromaDB** collection to retrieve the top-$k$ candidate snippets per requirement.
* **LLM-as-a-Judge Verification:** Distinguishes genuine functional implementations (`Verified`) from unused library imports or manifest-only references (`Partial`) and missing skills (`Missing`), eliminating resume and keyword false positives.
* **Actionable Repo Tasks & Line Citations:** Attaches direct GitHub blob links (`#L_start-L_end`) to verified skills and generates concrete feature-addition tasks referencing the user's actual repositories for missing skills.
* **Asynchronous Execution & SQLite Caching:** Runs scans non-blockingly via FastAPI `BackgroundTasks` with live status polling and caches completed results in SQLite using a SHA-256 hash of `username + job_description`.

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend & API** | Python 3.10+, FastAPI, Uvicorn, Pydantic v2 |
| **GitHub & Code Analysis** | PyGithub, Tree-sitter, `tree-sitter-language-pack` |
| **AI & Vector Search** | Google GenAI SDK (`gemini-2.5-flash`, `gemini-embedding-001`), ChromaDB |
| **Database & Caching** | SQLite3 (job tracking & SHA-256 response cache) |
| **Frontend Dashboard** | HTML5, CSS3, Tailwind CSS, Vanilla JavaScript (ES6+) |

---

## Project Structure

```text
SkillBridge/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI routes, background tasks & static serving
│   │   ├── schemas.py           # Pydantic v2 data models
│   │   ├── database.py          # SQLite job status & caching layer
│   │   ├── github_ingestor.py   # GitHub API fetcher & Tree-sitter AST chunker
│   │   ├── jd_parser.py         # Structured Job Description extractor
│   │   ├── vector_store.py      # ChromaDB indexing & batch embedding client
│   │   └── gap_evaluator.py     # LLM-as-a-Judge & Readiness Score engine
│   └── requirements.txt         # Python dependencies
├── frontend/
│   ├── index.html               # Dashboard UI layout
│   ├── styles.css               # Custom styling & radial score gauge
│   └── app.js                   # Async job polling, filtering & JSON export
├── .env.example                 # Environment variable template
└── .gitignore                   # Excludes .env, .venv/, __pycache__/, and *.db
```

---

## Prerequisites

* **Python:** 3.10 or higher
* **Git:** Installed and available in your system PATH
* **API Credentials:**
  * **GitHub Personal Access Token (PAT):** Fine-grained or classic token with read-only access to public repositories (increases API rate limit from 60 to 5,000 requests/hour).
  * **Google Gemini API Key:** Generated from Google AI Studio with access to `gemini-2.5-flash` and `gemini-embedding-001`.

---

## Local Setup & Running Instructions

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Harshit240105/SkillBridge.git](https://github.com/Harshit240105/SkillBridge.git)
   cd SkillBridge
   ```

2. **Create and activate a virtual environment:**
   * **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .venv\Scripts\activate
     ```
   * **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies:**
   ```bash
   pip install -r backend/requirements.txt
   ```

4. **Configure environment variables:**
   Copy `.env.example` to `.env` in the root `SkillBridge/` directory and add your API keys:
   ```env
   GITHUB_TOKEN=your_github_pat_here
   GEMINI_API_KEY=your_gemini_api_key_here
   ```

5. **Start the FastAPI server:**
   ```bash
   cd backend
   uvicorn app.main:app --reload --port 8000
   ```

6. **Open the application:**
   Visit `http://localhost:8000` in your browser (interactive API documentation is available at `http://localhost:8000/docs`).

---
