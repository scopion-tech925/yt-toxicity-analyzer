<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:FF0000,100:7A0BC0&height=220&section=header&text=YouTube%20Toxicity%20Analyzer&fontSize=44&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=ETL%20%2B%20EDA%20%2B%20Live%20Dashboard&descAlignY=58" width="100%" alt="YouTube Toxicity Analyzer"/>

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&size=20&duration=3000&pause=800&color=FF4B4B&center=true&vCenter=true&width=600&lines=Collect+YouTube+comments;Score+each+one+for+toxicity;Compare+channels%2C+topics+and+popularity;Explore+it+all+in+Streamlit" alt="Collect, score, compare and explore YouTube comments"/>

<br/>

[![Live App](https://img.shields.io/badge/Live_App-Open_Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://yt-toxicity-analyzer.streamlit.app/)
[![GitHub](https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github)](https://github.com/scopion-tech925/yt-toxicity-analyzer)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![YouTube API](https://img.shields.io/badge/YouTube_Data_API_v3-FF0000?style=flat-square&logo=youtube&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)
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
| 🧹 | **Transform** | Validates records, removes duplicates and empty comments, cleans text, scores toxicity, infers a topic from each video title |
| 💾 | **Load** | Writes a normalized SQLite database (`videos` 1-N `comments`) and a flat CSV |
| 📊 | **EDA** | Toxicity rate by channel and topic, plus a Spearman correlation between video views and toxicity |
| 🖥️ | **Dashboard** | Interactive filters, charts, the most toxic comments, and a box to score your own text |

## 🔄 Pipeline

```mermaid
flowchart LR
    A([▶️ YouTube API v3]) --> B[📥 extract.py]
    B -->|raw_comments.jsonl| C[🧹 transform.py<br/>validate · clean · score · topic]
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

## 🧠 Toxicity Backends

Set with the `TOXICITY_BACKEND` environment variable. A comment is labeled **toxic** when its score is at least `TOXIC_THRESHOLD` (default `0.5`).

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
4. Set it as an environment variable.

```powershell
# Windows PowerShell
$env:YOUTUBE_API_KEY="your_key_here"
```

```bash
# Mac/Linux
export YOUTUBE_API_KEY="your_key_here"
```

> [!CAUTION]
> Never commit your API key to the repo.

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
├── config.py           # settings (videos, channels, limits, paths, backend)
├── extract.py          # YouTube API extraction
├── transform.py        # validation, cleaning, topic inference
├── toxicity.py         # toxicity classifier (lexicon / transformer backends)
├── load.py             # CSV + SQLite loading
├── eda.py              # analysis and charts
├── requirements.txt
└── data/
    ├── youtube_toxicity.db
    ├── comments_clean.csv
    └── reports/        # CSV summaries + toxicity_eda.png
```

</details>

## ☁️ Deployment

Hosted on [Streamlit Community Cloud](https://streamlit.io/cloud), deployed directly from this repository (`main` branch, entry file `app.py`). The app only reads the committed database and never calls the YouTube API, so no secrets are required.

## ⚠️ Analysis Notes and Limitations

- The lexicon backend is a **rough baseline**. It can miss sarcasm, misspellings and non-English comments, and may flag quoted or discussed language.
- Topics are inferred from **keywords in video titles**, so they are approximate.
- The views-vs-toxicity correlation uses few videos, and channel or topic can confound it. It shows **association, not causation**.
- The comment-level correlation treats comments as independent even though they share a video's view count, so its p-value is optimistic. The video-level result is the more reliable one.
- Only top-level comments are collected, not replies.

## 🔐 Security

API keys are read from the `YOUTUBE_API_KEY` environment variable and are not stored in the repository. Do not commit keys or `.env` files.

## 👩‍💻 Author

<div align="center">

**Ushna Fatima**<br/>
BS Artificial Intelligence · UET Lahore · 2025-AI-252

[![GitHub](https://img.shields.io/badge/@scopion--tech925-181717?style=for-the-badge&logo=github)](https://github.com/scopion-tech925)

⭐ **If you find this project useful, give it a star!**

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:7A0BC0,100:FF0000&height=120&section=footer" width="100%" alt=""/>

</div>