# Prescriptions-doctor

# AI Prescription Intelligence - Backend

FastAPI backend for AI-powered prescription analysis. Uses Roboflow object
detection models (run in parallel), multi-engine OCR (EasyOCR + Tesseract),
and Google Gemini for final text extraction/normalization.

## Repo structure (deploy-ready)

Everything lives at the repo ROOT so it deploys cleanly to Render.

```
main.py               # FastAPI app (entry point)
roboflow_service.py   # Parallel Roboflow models + OCR pipeline
gemini_service.py     # Gemini extraction/normalization layer
database.py           # Optional MongoDB persistence
requirements.txt      # Python dependencies
Procfile              # Render start command
render.yaml           # Render Blueprint (optional)
.env.example          # Documented env vars (copy to .env)
```

## Environment variables

Copy `.env.example` to `.env` and fill in real values. On Render, set these
in the dashboard **Environment** section (never commit real keys):

| Variable | Required | Description |
|----------|----------|-------------|
| `ROBOFLOW_API_KEY` | Yes | Roboflow API key for object detection |
| `GEMINI_API_KEY` | Yes | Google Gemini API key for AI parsing |
| `GEMINI_MODEL` | No | Gemini model (default: `gemini-2.5-flash`) |
| `MONGODB_URI` | No | MongoDB connection string (optional) |
| `MONGODB_DATABASE` | No | DB name (default: `prescription_ai`) |

## Local run

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

## API

- `GET /` — health check
- `POST /api/analyze` — upload a prescription image (multipart `file`)
- `GET /api/database-status` — Mongo connection status
- `GET /api/history` — recent analyses

## Deploying to Render

1. Push this repo to GitHub.
2. In Render, create a **New Web Service** and connect the repo.
3. Set `Build Command`: `pip install -r requirements.txt`
4. Set `Start Command`: `uvicorn main:app --host 0.0.0.0 --port $PORT`
5. Add the env vars above in the **Environment** section.

> Note: OCR (EasyOCR/OpenCV) dependencies are commented out in
> `requirements.txt` to keep the Render build small and fast. Uncomment them
> if you need on-device OCR. The app still boots and reports useful errors
> without them.
