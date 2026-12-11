# ClipForge AI

> **Your Long Videos. Our AI. Endless Shorts.**

ClipForge AI is a full-stack SaaS platform that uses AI to automatically analyze long-form videos, detect the most engaging moments, and generate professionally edited short clips.

![ClipForge AI](https://img.shields.io/badge/ClipForge-AI-purple)
![Next.js](https://img.shields.io/badge/Next.js-16-black)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)
![Python](https://img.shields.io/badge/Python-3.14-blue)

## Features

- 🎥 **Upload or paste YouTube links** — Support for MP4, MOV, AVI, MKV, WebM
- 🧠 **AI Interest Detection** — Finds thrilling, funny, emotional, surprising, and informative moments
- ✂️ **Automatic Clipping** — Generates multiple short clips with engagement scoring
- 📝 **Animated Captions** — Word-by-word subtitle highlighting
- 🎬 **Professional Editing** — 6 preset styles (Podcast, Gaming, Motivational, Cinematic, Funny, Educational)
- 📐 **Smart Reframing** — Automatic 9:16 vertical, 1:1 square, or 16:9 horizontal
- 📊 **Engagement Scoring** — Every clip scored 0-100 for viral potential
- 💾 **Preview & Download** — Edit, preview, and download clips in HD

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | Next.js, React, TypeScript, Tailwind CSS, Lucide Icons |
| Backend | Python, FastAPI, REST API |
| AI/Video | Faster-Whisper, Gemini/OpenAI LLM, FFmpeg, OpenCV, PySceneDetect |
| Database | Supabase (PostgreSQL + Auth + Storage) |
| Queue | Redis + Celery |

## Quick Start

### Prerequisites

- Node.js 18+
- Python 3.10+
- FFmpeg (`choco install ffmpeg` on Windows, `brew install ffmpeg` on Mac)
- Redis (optional, for background processing)

### 1. Clone & Install

```bash
# Frontend
cd frontend
npm install

# Backend
cd ../backend
python -m venv venv
venv\Scripts\activate   # Windows
# source venv/bin/activate  # Mac/Linux
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
# Backend
cp .env.example .env
# Edit .env with your API keys
```

**Required for AI analysis (choose one):**
- `GOOGLE_API_KEY` — Free tier available at https://aistudio.google.com/apikey
- `OPENAI_API_KEY` — From https://platform.openai.com/api-keys

**Optional:**
- `SUPABASE_URL` + `SUPABASE_KEY` — For persistent storage (https://supabase.com)
- Redis — For background job processing

### 3. Run Development Servers

```bash
# Terminal 1 - Backend
cd backend
uvicorn app.main:app --reload --port 8000

# Terminal 2 - Frontend
cd frontend
npm run dev
```

Open http://localhost:3000 to access ClipForge AI.

### 4. First Use

1. Sign up at `/signup`
2. Go to Dashboard
3. Upload a video or paste a YouTube URL
4. Click "Start Processing"
5. Wait for AI analysis (1-5 minutes depending on video length)
6. Browse, edit, and download your generated clips!

## Run with Docker

Install Docker Desktop and start its Linux container engine. From the project root in PowerShell:

```powershell
if (-not (Test-Path -LiteralPath 'backend/.env')) {
    Copy-Item backend/.env.example backend/.env
}
```

If you already have `backend/.env`, use that file. To use Gemini audio-first clipping, set
`LLM_PROVIDER=gemini`, `GOOGLE_API_KEY` to your own key, `LLM_MODEL` to a Google AI Studio
model that accepts audio, and `GEMINI_CLIP_FIRST=true`. Keep `backend/.env` private.

```powershell
docker compose up --build -d
```

On Windows, double-click `start-clipforge-docker.bat` after opening Docker Desktop.
The launcher starts the containers and opens ClipForge in your default browser once it is ready.

Open [ClipForge](http://localhost:3000). The first build downloads dependencies. Whisper
downloads its models the first time it needs them. Docker keeps the database, uploads, clips,
and downloaded models in named volumes. This setup creates a separate database for Docker.
`docker compose down` stops the app and keeps its data.

This setup runs Whisper and FFmpeg on the CPU. It does not enable NVIDIA NVENC or Intel Quick
Sync inside the containers. If another ClipForge instance already uses ports 3000 and 8000,
run Docker on different ports:

```powershell
$env:CLIPFORGE_WEB_PORT = '3001'
$env:CLIPFORGE_API_PORT = '8001'
docker compose up --build -d
```

Open [ClipForge on port 3001](http://localhost:3001) when using those settings.

## Project Structure

```
cliping/
├── frontend/                 # Next.js application
│   ├── src/
│   │   ├── app/              # Pages (App Router)
│   │   │   ├── page.tsx           # Landing page
│   │   │   ├── login/             # Login
│   │   │   ├── signup/            # Sign up
│   │   │   ├── dashboard/         # Dashboard
│   │   │   ├── upload/            # Video upload
│   │   │   ├── processing/[id]/   # Processing status
│   │   │   ├── clips/[id]/        # Generated clips
│   │   │   ├── editor/[id]/       # Clip editor
│   │   │   ├── download/[id]/     # Download page
│   │   │   ├── profile/           # User profile
│   │   │   └── pricing/           # Pricing plans
│   │   ├── components/       # Reusable components
│   │   ├── lib/              # API client, store
│   │   └── types/            # TypeScript types
│   └── public/
├── backend/                  # FastAPI application
│   ├── app/
│   │   ├── api/              # Route handlers
│   │   ├── core/             # Configuration
│   │   ├── schemas/          # Pydantic models
│   │   └── services/         # Business logic
│   │       ├── transcription/     # Whisper
│   │       ├── analysis/          # AI interest detection
│   │       ├── clipping/          # FFmpeg clip generation
│   │       └── rendering/         # Video rendering
│   └── requirements.txt
└── README.md
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/auth/signup` | Register user |
| POST | `/api/auth/login` | Login |
| GET | `/api/auth/me` | Current user |
| POST | `/api/videos/upload` | Upload video |
| POST | `/api/videos/youtube` | YouTube URL |
| GET | `/api/videos/{id}/status` | Processing status |
| GET | `/api/projects/` | List projects |
| GET | `/api/projects/dashboard` | Dashboard stats |
| POST | `/api/clips/generate` | Generate clips |
| GET | `/api/clips/project/{id}` | List clips |
| GET | `/api/clips/{id}` | Get clip |
| PUT | `/api/clips/{id}` | Update clip |
| GET | `/api/users/plans` | Subscription plans |

## Configuration

All settings are in `backend/.env`. Key options:

| Variable | Description | Default |
|----------|-------------|---------|
| `LLM_PROVIDER` | `gemini` or `openai` | `gemini` |
| `GOOGLE_API_KEY` | Gemini API key | — |
| `WHISPER_MODEL_SIZE` | `tiny`, `base`, `small`, `medium`, `large` | `base` |
| `MAX_UPLOAD_SIZE_MB` | Max upload size | `500` |
| `MAX_CLIP_DURATION` | Max clip length (seconds) | `60` |
| `MIN_CLIP_DURATION` | Min clip length (seconds) | `15` |
| `DEFAULT_CLIPS_COUNT` | Default number of clips | `5` |

## License

MIT License — Built with ❤️ by ClipForge AI
