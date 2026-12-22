# VirtualVet

A multimodal pig-health assistant for farmers. Describe a problem, add photos of the pig if you have them, and VirtualVet:

- says **how urgent** it looks (emergency, same day, or can wait),
- lists the **likely causes**, with what supports or argues against each one,
- gives **first-aid steps** the farmer can safely take now, what **not** to do, and when to call a vet,
- **cites the page** of the pig-health manual behind every claim,
- shows **pictures from the manuals** that look like the farmer's photo,
- answers in **English or Kinyarwanda**.

> VirtualVet is a decision-support tool, not a veterinarian. It cannot diagnose from a photo, and it can be wrong. Its job is to help farmers act sensibly and get professional help in time, especially where no vet can come quickly.

## How it works

```
 PDFs and web pages (Data/)
        │  process_pdfs.py   Docling reads text and tables; a vision model describes every figure
        ▼
 output/chunks.jsonl
        │  build_index.py    text embeddings (Ollama, nomic-embed-text) + image embeddings (SigLIP 2)
        ▼
 Weaviate Cloud  ──  collection "VirtualVetKnowledge"
        │
        ▼  vet_agent.py, for each question:
   0. a question that is not in English is translated to English (the manuals are in English)
   1. photos: a vision model lists only what it can see (signs, body parts, image quality)
   2. search: hybrid text search for the question and the visible signs, plus photo-to-figure matching
   3. answer: Claude Sonnet 5 writes triage, causes and actions, citing only the numbered sources
   4. fixed rules add warnings for reportable diseases and emergency signs
        │
        ▼
 web_app.py (browser chat)   or   vet_agent.py (terminal chat)
```

The language models are called through the CMU AI Gateway, using the Anthropic Messages format.

## Setup

What you need:

- **Python** (developed with 3.14) and a virtual environment
- **[Ollama](https://ollama.com)** running locally, with the embedding model: `ollama pull nomic-embed-text`
- A **Weaviate Cloud** cluster (only one collection is needed)
- An API key for the **CMU AI Gateway**
- **Google Chrome**, only if you use `fetch_web_page.py`

Install:

```bash
python3 -m venv vv_venv
source vv_venv/bin/activate
pip install -r requirements.txt
```

Create a file named `.env` in the project folder. It is ignored by git: never commit it.

```
LLM_API_KEY=...          # CMU AI Gateway key
WEAVIATE_URL=...         # your Weaviate Cloud cluster URL
WEAVIATE_API_KEY=...
```

Build the knowledge base. This is only needed the first time and after adding documents:

```bash
python process_pdfs.py   # converts new PDFs in Data/ and describes their figures (slow the first time)
python build_index.py    # embeds everything and uploads it to Weaviate
```

## Using it

Make sure Ollama is running first.

**In the browser:**

```bash
python web_app.py
```

Then open http://localhost:7860.

- The camera button attaches up to 4 photos.
- The **English | Kinyarwanda** switch changes the page text and the answer language.
- **New case** starts a conversation about a different pig.

To let phones on the same Wi-Fi use it, run `python web_app.py --host 0.0.0.0` and open `http://<this computer's IP>:7860`. There is no login: anyone on that network can use it and spend your API credits.

**In the terminal:**

```bash
python vet_agent.py                                         # chat
python vet_agent.py "my sow has not eaten for 2 days"       # one question
python vet_agent.py --photo pig.jpg "what is on the skin?"  # with a photo
python vet_agent.py --lang rw                               # answer in Kinyarwanda (default: auto)
```

In the terminal chat, attach a photo with `photo: /path/pig.jpg | your question`, and type `new` for a new case.

**Searching the knowledge base directly** (for checking what it contains):

```bash
python search_test.py    # prefixes: fig:, table:, img: (match against images), photo: /path/pig.jpg
```

Answers take about 20–30 seconds in English and about 50 seconds in Kinyarwanda.

## Adding knowledge

**PDFs:** put them in `Data/` and run `process_pdfs.py`, then `build_index.py`. Only new PDFs are converted. Figures that were already described are reused.

**Web pages:** `fetch_web_page.py` saves a page, with its images, as a PDF in `Data/`:

```bash
python fetch_web_page.py https://www.fao.org/4/t0756e/T0756E05.htm \
    --title "Specific diseases of pigs (Chapter 4)" --note "FAO Animal Production and Health Paper 119"
# --sections "Fever|Abscess"   keep only these sections
# --keep-figures 23,25         keep only these figure numbers
```

It pairs each picture with its own caption, even where the page puts captions above the images.

The knowledge base holds 38 documents, about 7,400 chunks including 1,734 described figures. Among them are FAO smallholder and pig-farming guides, the FAO meat-inspection manual (chapters on pig diseases), the Swine Health Handbook, the APV sick and injured pig guidelines, ProPig, RSPCA, Australian Pork and BC Pork guides, the Canadian small-scale pig farming manual and several nutrition guides.

## Safety design

- **Sources only.** Every claim must cite a numbered source. If the manuals do not cover something, the answer says so instead of guessing.
- **Medicines.** A drug or dose is named only if a source gives it, always with "ask a vet", the label dose and the meat withdrawal period.
- **Fixed warnings.** These come from fixed rules, not the model, so they cannot be left out:
  - reportable diseases (African and classical swine fever, foot-and-mouth disease and others): do not move, sell or slaughter pigs, and tell the veterinary authorities;
  - emergency signs (deaths, breathing difficulty, heavy bleeding, prolapse, difficult farrowing, a pig that cannot stand, heat stroke, poisoning).
- **Source notes.**
  - The FAO meat-inspection manual is used to recognise disease signs, never for treatment.
  - Product advertising in commercial guides is ignored.
  - Book previews are marked as incomplete.
- **Photo matches** are shown as "looks similar", never as proof of the same disease.

## Project layout

| File | What it does |
|---|---|
| `vet_agent.py` | The assistant: language handling, photo reading, search, answer, safety rules, terminal chat |
| `web_app.py`, `web/index.html` | Browser chat: FastAPI server and a single page with no outside dependencies |
| `kb.py` | Knowledge-base settings and helpers: embeddings, Weaviate connection, search |
| `process_pdfs.py` | PDF conversion and the figure-description agent |
| `build_index.py` | Builds and uploads the Weaviate index |
| `fetch_web_page.py` | Saves a web page with its images as a PDF for `Data/` |
| `search_test.py` | Manual search of the knowledge base |
| `Data/` | Source PDFs |
| `output/` | Generated: converted documents, figures, chunks and the embedding cache (not in git) |

`test.py` and `virtualVet.ipynb` are separate experiments, not part of VirtualVet.

## Status and known limits

- **Kinyarwanda needs review by a native speaker.** The fixed texts (warnings, page text, glossary) were written for this project. The model's Kinyarwanda has made real word errors in testing, so add any corrected terms to the glossary in `RW_ANSWER_RULES` in `vet_agent.py`.
- **Not yet tested on real farm photos.** Photo handling was tested on altered copies of manual figures.
- **The reportable-disease warning is cautious.** It appears whenever such a disease is mentioned, even as an unlikely possibility.
- **No login, and conversations are kept in memory only.** Restarting the server forgets them.
- **The current Weaviate plan allows one collection.** The optional per-document collection is skipped automatically.
- **Copyright.** Some documents in `Data/` are copyrighted books. Check their terms before redistributing them.

## Next steps

- Test with real farm photos and questions from farmers.
- Review the Kinyarwanda with native speakers, and compare models on Kinyarwanda quality.
- Deploy for farmers' use (a hosted web page, or a messaging channel such as WhatsApp) with access control.
