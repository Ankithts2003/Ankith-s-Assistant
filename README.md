---
title: Ankith's Assistant
emoji: 💬
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
---

# Ankith's Assistant

A small portfolio bot. Questions about Ankith come from his resume and notes, with a file citation. Other questions get a normal answer from general knowledge.

**Live demo:** deploy the Hugging Face Space, then paste the URL here.

**Screenshot:** add one after the first successful chat.

```mermaid
flowchart LR
  visitor[Visitor] --> ui[FastAPI chat page]
  ui --> guard[Private-question check and rate limit]
  guard --> retrieve[Retrieve top chunks]
  notes[data markdown] --> chunks[Chunks with filenames]
  chunks --> embed[Local bge-small embeddings]
  embed --> vectors[(vectors.json)]
  retrieve --> vectors
  retrieve --> prompt[Prompt containing only those chunks]
  prompt --> api[Groq or Gemini]
  api --> ui
```

The chat model runs on Groq or Gemini, so the laptop can stay off after you deploy the page. Embeddings stay small and local. They turn notes into vectors. They do not write the answer.

The files in `data/` are **sample notes** (Sample Labs, Sample Institute of Technology). Replace them with your real background before you share the link.

## How one question is answered

Say the visitor asks "What is your strongest project?"

1. The page checks the rate limit, then blocks the question immediately if it asks for a phone number or home address. That path never calls the API.
2. In `rag` mode the app embeds the question and ranks every stored chunk by cosine similarity, with a boost when a phrase from the question appears verbatim in a chunk. It keeps the top 4. Each chunk still knows its file name, such as `faq.md`. The vectors live in `.index/vectors.json`. With only a handful of chunks, a file and a similarity loop are the whole database. Chroma or FAISS would replace that file if the notes grew into thousands of chunks.
3. If the question is about Ankith or names something in the notes, those chunks are the only facts the model may use. Any other question skips the notes and is answered from general knowledge, at an ordinary level.
4. Otherwise it sends a system prompt plus those chunks. The prompt says: answer only from this context, and say you don't know if it is not there.
5. The page appends a citation from the retriever, for example `from: faq.md, projects.md`. The citation is the files that were retrieved, not a filename the model invented.
6. The question, the files used, and the similarity score are appended to `logs/questions.jsonl`.

`CONTEXT_MODE=stuff` skips retrieval and puts every note in the prompt. Use that first. If answers look right, switch to `rag`. Stuffing works while the notes are short. Retrieval is what keeps the prompt small and specific once the notes grow, and it is what makes the citation real.

## Project layout

```
data/                 your resume plus any extra notes (.pdf, .docx, .md, .txt)
app.py                FastAPI routes, rate limit, follow-up handling
static/index.html     the chat page
rag.py                read files, chunk, embed, retrieve, chat API call
requirements.txt
Dockerfile            same app on another machine or a free public host
```

## Run it locally

Windows:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
python app.py
```

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python app.py
```

Open `.env` and set `LLM_PROVIDER=gemini` plus `GEMINI_API_KEY`, or use Groq. Then open http://localhost:7860.

The code uses normal file paths and UTF-8, so the same repo runs on Windows, macOS, and Linux. The first launch downloads the small embedding model once. After that, only a file you edited is embedded again.

## Put your resume in the repo

Save the resume as one of these:

- `data/resume.pdf`
- `data/resume.docx`
- `data/resume.md`

Extra background can be any other `.pdf`, `.docx`, `.md`, or `.txt` file inside `data/`, including a subfolder such as `data/notes/projects.md`. The bot reads all of them. If the resume and another note disagree, the answer follows the resume.

Delete the six sample markdown files (`resume.md`, `projects.md`, `skills.md`, `experience.md`, `education.md`, `faq.md`) when you add your real resume. Until you do, the bot will still talk about Sample Labs.

On the next question the app hashes every file. A changed file is embedded again. An unchanged file keeps the vectors it already has. You do not restart the embedding model, and you do not rebuild the whole index.

Do not put a phone number or a street address in a file you will push to GitHub. The bot strips those lines from what it reads, but a public repository still shows the original file. `.env` stays off GitHub. The resume file itself is meant to be committed, so the portfolio host has the same facts.

## Use it on your portfolio

GitHub stores the code. GitHub Pages cannot run this Python app. Host the bot, then point the portfolio at that host.

1. Push the repo to GitHub. Do not push `.env`.
2. Create a public Gradio Space on ZeroGPU and link this repo. Docker Spaces are paid. A Static Space cannot run Python.
3. Put `GEMINI_API_KEY` or `GROQ_API_KEY` in the host's secrets, not in the repo. Set `LLM_PROVIDER=gemini` if you use Gemini.
4. On the portfolio page, embed the chat:

```html
<iframe src="https://YOUR-SPACE.hf.space" title="Ankith's Assistant" width="100%" height="700" style="border:0"></iframe>
```

A page on another domain can also call the API:

```bash
curl -X POST https://YOUR-SPACE.hf.space/api/chat \
  -H "Content-Type: application/json" \
  -d "{\"message\": \"What is your strongest project?\", \"history\": []}"
```

`ALLOWED_ORIGINS=*` allows that. Once the portfolio domain is fixed, set `ALLOWED_ORIGINS` to that origin so random sites cannot spend the free quota.

## Guardrails

- **Private questions** are blocked with a regex before retrieval: phone, home address, and similar asks.
- **Private sections** in the notes are removed before chunking, and phone-shaped numbers are redacted from replies.
- **General questions** are answered from what the model knows. A definition, a short explanation, a poem, or a recipe does not have to be in the resume. Live facts such as today's weather are answered only as far as the model can, and it says when it does not have live data.
- **Questions about Ankith** still use only his files. If the files do not contain the fact, the bot says it does not know, instead of guessing.
- **Rate limit** defaults to 8 questions per minute per IP address so one visitor cannot drain the free quota.
- **Keys** are read from the environment. `.env` is gitignored.

## Deploy so the laptop can stay off

1. Create a public Gradio Space on ZeroGPU and push this repo. The chat function is marked `@spaces.GPU`, which that free hardware requires before it will start.
2. In the Space settings, add a secret named `GROQ_API_KEY` or `GEMINI_API_KEY`. Do not put the key in a file.
3. Set `LLM_PROVIDER` and `CONTEXT_MODE` as Space variables if you do not want the defaults (`groq` and `rag`).
4. The Space runs this Python app and the small embedding model. Groq or Gemini writes the replies. The free ZeroGPU quota limits how many questions each visitor can ask.

Question logs on a free Space disappear when the Space restarts. That is enough to see what visitors ask during a demo. Copy `logs/questions.jsonl` off the machine if you want to keep it.

## How to explain this in an interview

The model was not trained on my life, so I do not ask it to remember me. The source of truth is the resume file in the repo, plus any extra notes I drop next to it. Those files are the only facts the bot may use. If they disagree, the resume wins.

For a tiny corpus I can paste all of it into the system prompt. Retrieval is the version I ship. I read pdf, Word, markdown, and text the same way on Windows, macOS, and Linux, split them into chunks, and embed them with `bge-small-en-v1.5`. Each file has a content hash. Editing the resume rebuilds only that file's vectors. The chat model only sees the top chunks, and the page cites the filename, for example `from: resume.pdf`.

I call a hosted API for the answer, Groq or Gemini, through the OpenAI-compatible chat format. The embedding model is local and small. The generation model is someone else's server, which is why a public demo does not need my laptop or a GPU. The page is a small FastAPI app. It is separate from the answering logic, so the same `rag.py` answers from the terminal and from the website.

Citations are attached only when the answer comes from his files, so the bot cannot invent a filename. Private questions are rejected in code before the API call. A question that is not about him is answered from general knowledge, and it is not given a fake citation. A per-IP rate limit protects the free tier.
