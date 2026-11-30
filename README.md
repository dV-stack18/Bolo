# Bolo — Ambient Voice Triage for Indian Clinics

**Bolo** is a voice-first clinical intake assistant for Indian Primary Health Centres (PHCs) and outpatient clinics. Patients speak naturally in Hindi, Hinglish, or regional languages, and Bolo converts their speech into a structured English SOAP note with red-flag triage alerts plus a spoken read-back in the patient's mother tongue.

## Quick Start (`docker compose up`)

1. Copy `.env.example` to `.env` and add your `OPENAI_API_KEY` (or leave `DEMO_MODE=true` to test built-in clinical sample data).
2. Run:
   ```bash
   docker compose up --build
   ```
3. Open `http://localhost:3000` in your browser.

## Environment Variables

| Variable | Required | Description |
| :--- | :--- | :--- |
| `OPENAI_API_KEY` | Yes (unless `DEMO_MODE=true`) | OpenAI API key for `whisper-1`, `gpt-4o-mini`, and `tts-1`. |
| `DEMO_MODE` | Optional (default: `false`) | Set to `true` to run with built-in sample patient cases without API calls. |
