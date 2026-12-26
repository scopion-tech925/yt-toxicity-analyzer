<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:FF0000,100:7A0BC0&height=220&section=header&text=YouTube%20Toxicity%20Analyzer&fontSize=44&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=ETL%20%2B%20EDA%20%2B%20Live%20Dashboard&descAlignY=58" width="100%" alt="YouTube Toxicity Analyzer"/>

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&size=20&duration=3000&pause=800&color=FF4B4B&center=true&vCenter=true&width=600&lines=Collect+YouTube+comments;Score+each+one+for+toxicity;Compare+channels%2C+topics+and+popularity;Explore+it+all+in+Streamlit" alt="Collect, score, compare and explore YouTube comments"/>

<br/>

[![Live App](https://img.shields.io/badge/Live_App-Open_Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://yt-toxicity-analyzer.streamlit.app/)
[![GitHub](https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github)](https://github.com/scopion-tech925/yt-toxicity-analyzer)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![YouTube API](https://img.shields.io/badge/YouTube_Data_API_v3-FF0000?style=flat-square&logo=youtube&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-E92063?style=flat-square&logo=pydantic&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=flat-square&logo=scipy&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=flat-square&logo=sqlite&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch_(optional)-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)

</div>

---

## 📌 Overview

An end-to-end **ETL + EDA pipeline** that collects YouTube comments through the YouTube Data API v3, scores each comment for toxicity, stores the results in SQLite and CSV, and explores how toxicity varies by **channel**, **topic** and **video popularity**. A Streamlit dashboard presents the results as a live web app.

## ✨ Features

| | Stage | What it does |
|:-:|---|---|
| 📥 | **Extract** | Pulls top-level comments and video metadata (views, likes, title, channel) for given video IDs or channel handles |
| 🧹 | **Transform** | Validates every row against a **Pydantic** schema, then cleans in bulk with **pandas** (duplicates, dtypes, text), scores toxicity and infers a topic from each video title |
| 💾 | **Load** | Writes a normalized SQLite database (`videos` 1-N `comments`) and a flat CSV |
| 📊 | **EDA** | Toxicity rate by channel and topic, plus a Spearman correlation between video views and toxicity |
| 🖥️ | **Dashboard** | Interactive filters, charts, the most toxic comments, and a box to score your own text |

## 🔄 Pipeline

```mermaid
flowchart LR
    A([▶️ YouTube API v3]) --> B[📥 extract.py]
    B -->|raw_comments.jsonl| C[🧹 transform.py<br/>Pydantic validate · pandas clean · score · topic]
    C --> D[💾 load.py]
    D --> E[(SQLite + CSV)]
    E --> F[📊 eda.py<br/>reports + charts]
    E --> G[🖥️ app.py<br/>Streamlit]

    classDef src fill:#FF0000,stroke:#990000,color:#fff
    classDef step fill:#1f2937,stroke:#7A0BC0,color:#fff
    classDef out fill:#7A0BC0,stroke:#4c0778,color:#fff
    class A src
    class B,C,D,E step
    class F,G out
```

## 🧭 Design Decisions (the "why")

### Why this dataset
- **Real, messy, large text data.** YouTube comments (50,000+ here) are exactly the kind of raw input an ETL pipeline exists for: duplicates, empty rows, HTML entities, links, mixed casing.
- **Structured metadata to join with.** The official YouTube Data API returns views, titles and channels alongside the comments, so toxicity can be compared across channels, topics and video reach, not just measured in isolation.
- **An official API instead of scraping.** It is stable, documented and within YouTube's terms, with a free quota (about 10,000 units per day).
- **Channels chosen for variety.** Tech, entertainment, education, news and sports give different audiences and tones to compare.

### Why validate in two layers
| Layer | Tool | Responsibility | Why here |
|---|---|---|---|
| Row-level contract | **Pydantic** (`CommentRecord`) | Required fields, types, non-negative counts, parseable dates, non-empty text; rejected rows are counted with the reason | A schema is checked per record, and failures are explained instead of silently dropped |
| Bulk cleaning | **pandas** | De-duplicating `comment_id`, coercing dtypes, normalising text, joins and aggregations | These are set-wise operations over many rows, which is what pandas is built for |

Pydantic runs first, so the DataFrame is built from rows that already satisfy the contract. Settings such as the API key are also loaded and type-checked with **pydantic-settings** from a git-ignored `.env` file.

### Where the data is loaded, and why
- **SQLite** is the main store. The data is relational (one video has many comments), it needs no server, and the database is a single file that can be committed, so the deployed dashboard works without calling the API.
- **CSV** is a flat export for portability and quick inspection (generated locally, git-ignored).
- **Raw JSONL** sits between extract and transform, so the transform step can be re-run without spending API quota.

### Why these EDA questions and methods
- **Toxicity by channel and topic:** do audiences differ in tone? Small groups are filtered (at least 5 comments per topic, at least 10 per video) so rates are not driven by tiny samples.
- **Views vs. toxicity:** does reach attract toxicity? Views are heavily skewed, so they are log-transformed and compared with **Spearman rank correlation**, which is robust to outliers and does not assume normality. The **video-level** result is the main one, because comments on a video share its view count.

### Why these libraries
| Library | Role | Why it fits |
|---|---|---|
| `google-api-python-client` | Extraction | Official client with pagination and `HttpError` handling for quota and disabled comments |
| `pydantic` / `pydantic-settings` | Validation and config | Declarative schema with clear error messages; type-checked settings from `.env` |
| `pandas` / `numpy` | Cleaning and analysis | Tabular joins, grouping and aggregation; `log1p` for skewed views |
| `scipy` | Statistics | `spearmanr` for rank correlation |
| `sqlite3` (standard library) | Storage | Zero-setup relational database in one file |
| `matplotlib` | Static report figure | Reproducible PNG for write-ups |
| `streamlit` + Altair | Dashboard | Pure-Python web app with interactive charts, free hosting from GitHub |

### Why a lexicon first
The default classifier is a weighted word-list model: offline, free, fast, reproducible and explainable word by word. Its weakness is accuracy (sarcasm, spelling, context), so the optional `transformer` backend (Detoxify) can be switched on with one setting.

## 📈 Results Snapshot

Computed from the committed database (`data/youtube_toxicity.db`): **50,133 comments** across **168 videos** and **7 channels**.

| Channel | Comments | Flagged toxic | Rate |
|---|--:|--:|--:|
| Marques Brownlee | 12,462 | 23 | 0.18% |
| Al Jazeera English | 590 | 1 | 0.17% |
| BBC News | 2,212 | 3 | 0.14% |
| PewDiePie | 12,485 | 13 | 0.10% |
| Veritasium | 10,630 | 7 | 0.07% |
| MrBeast | 11,571 | 4 | 0.03% |
| ESPN | 183 | 0 | 0.00% |
| **All** | **50,133** | **51** | **0.10%** |

- **Flagged comments are rare** (51 of 50,133). With counts this small, differences between channels are easy to overstate.
- **Views vs. toxicity (video level):** Spearman ρ = 0.219, p = 0.011, n = 135 videos with at least 10 comments, a *weak positive* association. It does not show that views cause toxicity.
- Some news and sports videos have comments disabled, so ESPN and Al Jazeera have small samples.

## 🧠 Toxicity Backends

Set with the `TOXICITY_BACKEND` setting (environment variable or `.env`). A comment is labeled **toxic** when its score is at least `TOXIC_THRESHOLD` (default `0.5`).

| Backend | Description |
|---|---|
| ⚡ `lexicon` (default) | Offline and dependency-free. Whole-word matching against weighted category lexicons (profanity, insult, threat, hate, spam), plus ALL-CAPS and exclamation signals. Hits are combined so one threat or slur is toxic on its own, while a single mild insult is not. |
| 🤖 `transformer` | Uses the [Detoxify](https://github.com/unitaryai/detoxify) `original` model. More accurate but slower. Needs `pip install torch detoxify`. |

## 🚀 Getting Started

### 1️⃣ Clone and install

```bash
git clone https://github.com/scopion-tech925/yt-toxicity-analyzer.git
cd yt-toxicity-analyzer
python -m venv venv
# Windows PowerShell:  venv\Scripts\Activate.ps1
# Mac/Linux:           source venv/bin/activate
pip install -U -r requirements.txt
```

> [!TIP]
> On Windows PowerShell you may first need:
> `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`

### 2️⃣ Get a YouTube API key

1. Create a project at [Google Cloud Console](https://console.cloud.google.com/).
2. Enable **YouTube Data API v3**.
3. Create an API key under **Credentials**.
4. Copy `.env.example` to `.env` and paste your key:

```bash
cp .env.example .env        # Windows PowerShell: Copy-Item .env.example .env
```

```ini
# .env
YOUTUBE_API_KEY=your_key_here
```

A real environment variable named `YOUTUBE_API_KEY` also works and takes priority over `.env`.

> [!CAUTION]
> `.env` is git-ignored. Never commit your API key to the repo.

### 3️⃣ Choose what to analyze

Edit `config.py`:

```python
VIDEO_IDS = ["dQw4w9WgXcQ"]        # individual videos
CHANNELS  = ["@mkbhd"]             # channel handles or IDs (can be empty)
MAX_COMMENTS_PER_VIDEO = 500
MAX_VIDEOS_PER_CHANNEL = 25
```

> [!NOTE]
> The free API quota is about 10,000 units per day, so start small.

### 4️⃣ Run the pipeline

```bash
python main.py            # extract -> transform -> load -> eda
python main.py extract    # or run a single step
python main.py load
python main.py eda
```

### 5️⃣ Launch the dashboard

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`. The dashboard reads `data/youtube_toxicity.db`, so it works without an API key.

## 📁 Project Structure

<details>
<summary><b>Click to expand</b></summary>

```
.
├── app.py              # Streamlit web app
├── main.py             # pipeline runner
├── config.py           # settings (pydantic-settings: .env / env vars; channels, limits, paths)
├── extract.py          # YouTube API extraction
├── transform.py        # Pydantic row validation, pandas cleaning, topic inference
├── toxicity.py         # toxicity classifier (lexicon / transformer backends)
├── load.py             # CSV + SQLite loading
├── eda.py              # analysis and charts
├── requirements.txt
├── .env.example        # template for your local .env (the real .env is git-ignored)
└── data/
    ├── youtube_toxicity.db      # committed: the dashboard reads this
    ├── comments_clean.csv       # generated locally, git-ignored
    └── reports/                 # CSV summaries + toxicity_eda.png
```

</details>

## ☁️ Deployment

Hosted on [Streamlit Community Cloud](https://streamlit.io/cloud), deployed directly from this repository (`main` branch, entry file `app.py`). The app only reads the committed database and never calls the YouTube API, so no secrets are required. (`requirements.txt` includes `pydantic-settings` because the app imports `config.py`.)

## ⚠️ Analysis Notes and Limitations

- The lexicon backend is a **rough baseline**. It can miss sarcasm, misspellings and non-English comments, and may flag quoted or discussed language.
- Topics are inferred from **keywords in video titles**, so they are approximate.
- The views-vs-toxicity correlation uses few videos, and channel or topic can confound it. It shows **association, not causation**.
- The comment-level correlation treats comments as independent even though they share a video's view count, so its p-value is optimistic. The video-level result is the more reliable one.
- Only top-level comments are collected, not replies.

## 🔐 Security

The API key is loaded from a local, git-ignored `.env` file (or the `YOUTUBE_API_KEY` environment variable) via pydantic-settings and is never stored in the repository. Commit `.env.example`, never `.env`.

## 👩‍💻 Author

<div align="center">

**Ushna Fatima**<br/>
BS Artificial Intelligence · UET Lahore · 2025-AI-252

[![GitHub](https://img.shields.io/badge/@scopion--tech925-181717?style=for-the-badge&logo=github)](https://github.com/scopion-tech925)

⭐ **If you find this project useful, give it a star!**

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:7A0BC0,100:FF0000&height=120&section=footer" width="100%" alt=""/>

</div>