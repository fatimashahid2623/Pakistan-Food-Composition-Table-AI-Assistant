# 🇵🇰 Pakistan Food Composition Table – RAG Chatbot (Groq + FAISS)

An AI assistant that answers questions from the **Food Composition Table for Pakistan (Revised 2001)**,
published by NWFP Agricultural University Peshawar, UNICEF and the Ministry of Planning & Development, Government of Pakistan.

It uses Retrieval-Augmented Generation (RAG): it finds the relevant rows and sections of the table, then a Groq-hosted LLM answers **only from that data**, citing the table row.

Everything in the stack is free, and it runs on **Google Colab** and on **Render** (free plan).

---

## What it knows

| Content | Details |
|---|---|
| Food table | **198 foods × 22 values** per 100 g edible portion: energy, moisture, protein, fat, carbohydrate, fibre, ash, calcium, phosphorus, iron, zinc, iodine, thiamin, riboflavin, niacin, vitamin C, β-carotene, vitamin A, cholesterol |
| Food groups | Cereals, legumes, vegetables, roots & tubers, spices, fruits, nuts & dry fruits, dairy, meat, fish, eggs, fats & oils, sugar/sweets/beverages |
| Traditional dishes | 17 dishes (chapati, daal masoor, alu gosht, kalool, kofta, pulao, shami kabab, chapli kabab, chicken curry, haleem, fried fish, sajji, biryani, halwa suji, zarda, kheer, gajar halwa) with **nutrients, ingredients and recipes** |
| Child nutrition | 5 weaning foods and 4 supplementary food mixes (ingredients, method, nutrients) |
| Reference tables | RDA for the Pakistani population (by age/sex, pregnancy, lactation), desirable dietary pattern, 2100-kcal food basket, growth chart |
| Background | Preface (malnutrition situation), introduction, lab methods, and the 2001 vs 1985 statistical comparison |

Example questions:

- *How many calories and how much protein are in chapati?*
- *Which fruits are richest in vitamin C?*
- *Compare iron in spinach, mustard leaves and lentils.*
- *How much calcium is in 250 ml of cow milk?*
- *What is the RDA of iron for pregnant women?*
- *Biryani kaise banti hai aur is mein kitni calories hain?*

---

## How it works

```
                 startup (background thread)                         each question
 ┌───────────────────────────────────────────────┐   ┌──────────────────────────────────────────────┐
 │ embedded table data ─► ~280 knowledge chunks  │   │ question ─► exact food-name match (Urdu/Eng.)│
 │ (foods, dishes+recipes, food groups, RDAs,     │   │          ─► FAISS vector search  ┐           │
 │  methods, computed nutrient rankings)          │   │          ─► BM25 keyword search  ┘ RRF fusion │
 │        │                                       │   │          ─► exact ranking for "highest/lowest"│
 │        ▼                                       │   │                       │                      │
 │ fastembed (bge-small-en-v1.5, ONNX, CPU)       │   │                       ▼                      │
 │        ▼                                       │   │ context + question ─► Groq LLM (gpt-oss-120b) │
 │ FAISS IndexFlatIP (in memory)                  │   │                       ▼                      │
 └───────────────────────────────────────────────┘   │ answer with row citations (streamed)         │
                                                      └──────────────────────────────────────────────┘
```

- **Embeddings are created on every startup.** The web port opens straight away and the index builds in the background (about 1–2 minutes on Render's free CPU), so Render's port check doesn't time out.
- **Hybrid retrieval:** vector search (FAISS), keyword search (BM25) and exact matching on English, Urdu and Roman-Urdu food names (`atta`, `palak`, `daal masoor`, `anda` …).
- **Exact rankings:** for questions like *"which legumes have the most protein?"* the app computes the ranking from the table itself, so the answer isn't limited to the few retrieved chunks.
- **Fallbacks:** if the free Groq model hits its rate limit, the app retries with a second model. If the embedding model can't be downloaded, it switches to a built-in offline embedder.

### About the PDF
The supplied PDF is a **scanned book**: its 73 pages are images with no text layer. Reading it with OCR at runtime isn't possible on Render's free plan (there's no Tesseract, only 512 MB of RAM and 0.1 CPU). Raw OCR of these dense tables also drops decimal points (1.1 becomes 11).

So all of the content was **transcribed from the page images, checked, and embedded in `app.py`**. The app does not need the PDF to run.
If you place a PDF *that has a text layer* next to `app.py` (or set `PDF_PATH`), its pages are indexed as well.

Values are kept **exactly as printed**. A few figures in the book look like misprints, and the bot flags them when it uses them:
- cheese (paneer) energy is printed as 35 kcal;
- lady finger's vitamin A is printed as 70830 RE;
- turmeric's thiamin is printed as 16.8 mg.

---

## Files (only 3)

```
app.py            # the whole app: embedded data, chunking, embeddings, FAISS, retrieval, Groq, Gradio UI
requirements.txt  # Python dependencies
README.md         # this file
```

---

## Step 0 – Get a free Groq API key
1. Go to https://console.groq.com/keys and sign in (free).
2. Click **Create API Key** and copy it (it starts with `gsk_`). Keep it secret and never commit it to GitHub.

Default model: `openai/gpt-oss-120b`, with `openai/gpt-oss-20b` as the fallback. Groq's free plan allows a limited number of requests and tokens per minute and per day for these models (see https://console.groq.com/docs/rate-limits). You can choose another model with the `GROQ_MODEL` environment variable.

---

## Run on Google Colab (free)

Upload `app.py` and `requirements.txt` to the Colab file panel (or clone your GitHub repo), then run:

```python
# Cell 1 – install
!pip install -q -r requirements.txt
```

```python
# Cell 2 – API key (option A: Colab Secrets 🔑 named GROQ_API_KEY; option B: paste it)
import os
try:
    from google.colab import userdata
    os.environ["GROQ_API_KEY"] = userdata.get("GROQ_API_KEY")
except Exception:
    os.environ["GROQ_API_KEY"] = "gsk_..."   # paste your key here
```

```python
# Cell 3 – start (a public https://xxxx.gradio.live link is printed automatically on Colab)
!python app.py
```

Wait for the log line `Knowledge base ready`, then open the `gradio.live` link.
To clone from GitHub instead: `!git clone https://github.com/<you>/<repo>.git && %cd <repo>`.

## Run locally
```bash
pip install -r requirements.txt
export GROQ_API_KEY=gsk_...        # Windows PowerShell: $env:GROQ_API_KEY="gsk_..."
python app.py                      # open http://localhost:7860
```

---

## Step 1 – Upload to GitHub (through the website, no git needed)
1. Sign in at https://github.com and click **+ → New repository**.
2. Name it, for example `pakistan-food-rag`, choose **Public** (or Private), and click **Create repository**.
3. On the new repo page, click **uploading an existing file** (or **Add file → Upload files**).
4. Drag in **`app.py`, `requirements.txt`, `README.md`**.
   *(Optional: you can also upload the PDF for reference. It is under GitHub's 25 MB web-upload limit, but the app doesn't need it.)*
5. Write a commit message such as "Initial commit" and click **Commit changes**.

## Step 2 – Deploy on Render (free)
1. Go to https://render.com and sign up / sign in **with GitHub**.
2. Click **New + → Web Service**, then pick your `pakistan-food-rag` repository. If it isn't listed, click *Configure account* and grant Render access to the repo.
3. Fill in the settings:

   | Setting | Value |
   |---|---|
   | Language / Runtime | **Python 3** |
   | Branch | `main` |
   | Build Command | `pip install -r requirements.txt` |
   | Start Command | `python app.py` |
   | Instance Type | **Free** |

4. Open **Environment Variables → Add Environment Variable**:
   - `GROQ_API_KEY` = your key (required)
   - optional: `GROQ_MODEL`, `PYTHON_VERSION` (e.g. `3.12.8`, if you want to pin the Python version)
5. Click **Create Web Service**. The build takes a few minutes. When the log shows `Running on local URL: http://0.0.0.0:10000`, open your `https://<name>.onrender.com` URL.
6. On the first question after a start, the bot may say it's still building the knowledge base. Wait until the log shows `Knowledge base ready: … chunks` (about 1–2 minutes).

Render passes the `PORT` variable and the app reads it automatically, so you don't need to set it.

> **Free-plan behaviour:** Render's free web services go to sleep after a period with no traffic. The next visit wakes the service, which takes about a minute, and the embeddings are rebuilt on every wake-up.
> To update the app later, edit the file on GitHub (pencil icon → **Commit changes**). Render redeploys automatically.

---

## Configuration (environment variables)

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | – | **Required.** Groq API key |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Main chat model |
| `GROQ_FALLBACK` | `openai/gpt-oss-20b` | Used on rate limits or errors |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | fastembed model (small, CPU, ONNX) |
| `TOP_K` | `8` | Retrieved chunks per question |
| `MAX_CONTEXT_CHARS` | `6500` | Context size (kept small for Groq free-tier token limits) |
| `PDF_PATH` | auto (`*.pdf` next to app.py) | Extra text-based PDF to index |
| `SHARE` | `1` on Colab, else `0` | Create a public gradio.live link |
| `PORT` | `7860` | Web port (Render sets it) |

## Troubleshooting
- **"GROQ_API_KEY is not set"**: add the key in Render → *Environment*, or with `os.environ[...]` in Colab, then restart.
- **Rate-limit or "model unavailable" messages**: the free tier has per-minute limits. Wait a minute, or set `GROQ_MODEL` to another model listed at https://console.groq.com/docs/models.
- **Render build fails on a package**: add `PYTHON_VERSION=3.12.8` in the environment variables and redeploy.
- **Memory**: the app uses about 350 MB, which fits the 512 MB free instance. Keep `EMBED_MODEL` small.

## Disclaimer
The nutrient values come from the 2001 Pakistani food composition table and are given per 100 g of edible portion. Values vary with variety, season and preparation. This tool is for education and is not medical or dietetic advice.
