import base64
import json
import os
import tempfile
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI

app = FastAPI(title="Bolo API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
DEMO_MODE = os.getenv("DEMO_MODE", "false").lower() == "true"
client = (
    OpenAI(api_key=OPENAI_API_KEY)
    if OPENAI_API_KEY and OPENAI_API_KEY != "your_openai_api_key_here"
    else None
)

SOAP_SYSTEM_PROMPT = """
You are Bolo, an ambient clinical triage assistant for Indian Primary Health Centres (PHCs).
Convert the patient's spoken regional-language or Hinglish symptom description into a structured clinical triage summary.

Return ONLY valid JSON with these exact keys:
{
  "transcript_english": "Accurate English translation of what the patient said",
  "triage_level": "ROUTINE" | "URGENT" | "RED_FLAG",
  "triage_reason": "Short 1-line clinical reason for the priority level",
  "soap_note": {
    "subjective": "Chief complaint, symptom details, duration, and triggers in clinical English",
    "objective": "Reported vitals or observable cues mentioned (or 'Pending physical exam')",
    "assessment": "Preliminary symptom cluster / differential considerations for doctor review",
    "plan": "Suggested immediate triage checks (e.g., BP, SpO2, ECG, blood sugar)"
  },
  "patient_readback_text": "Warm, simple 2-sentence instruction in the requested target language telling the patient what to do next while waiting for the doctor."
}

Mark as RED_FLAG if symptoms include chest pain, shortness of breath, sudden weakness, severe bleeding, or altered consciousness.
"""


def get_demo_response(language: str) -> dict:
    return {
        "transcript_original": "Doctor sahab, kal raat se tej bukhar hai aur seene mein halka dard aur ghabrahat ho rahi hai.",
        "transcript_english": "Doctor, I have had a high fever since last night along with mild chest pain and restlessness.",
        "triage_level": "RED_FLAG",
        "triage_reason": "Chest pain with restlessness requires immediate cardiac and vitals screening.",
        "soap_note": {
            "subjective": "Patient reports acute onset high-grade fever since last night (~18 hours), accompanied by mild chest discomfort and anxiety/restlessness.",
            "objective": "Pending immediate nurse vitals (ECG, SpO2, BP, Temp).",
            "assessment": "Febrile illness with atypical chest pain; rule out acute cardiopulmonary etiology.",
            "plan": "1. Immediate 12-lead ECG and pulse oximetry. 2. Check blood pressure and temperature. 3. Prioritize for immediate physician review.",
        },
        "patient_readback_text": (
            "Aapke seene mein dard aur bukhar ko dekhte hue hum aapki jaanch turant kar rahe hain. "
            "Kripya yahan baithein, nurse abhi aapka BP aur ECG check karengi."
            if language.lower() in ["hindi", "hinglish"]
            else "Because you have chest pain and fever, we are prioritizing your checkup right away. Please stay seated while the nurse checks your blood pressure and ECG."
        ),
        "audio_base64": None,
        "demo_mode": True,
    }


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "bolo-backend", "demo_mode": DEMO_MODE}


@app.post("/api/triage")
async def process_triage(
    audio: UploadFile | None = File(default=None),
    language: str = Form(default="Hindi"),
    use_sample: bool = Form(default=False),
):
    if DEMO_MODE or use_sample or not client:
        return get_demo_response(language)

    if not audio:
        raise HTTPException(
            status_code=400, detail="Audio file is required unless use_sample=true."
        )

    suffix = os.path.splitext(audio.filename or "recording.webm") or ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await audio.read())
        tmp_path = tmp.name

    try:
        with open(tmp_path, "rb") as audio_file:
            transcription = client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
                prompt=f"Indian clinical patient speaking in {language}, Hindi, or Hinglish describing medical symptoms.",
            )
        raw_text = transcription.text.strip()

        completion = client.chat.completions.create(
            model="gpt-4o-mini",
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": SOAP_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Patient language: {language}\nRaw transcript: {raw_text}",
                },
            ],
            temperature=0.2,
        )
        structured = json.loads(completion.choices.message.content)

        readback_text = structured.get("patient_readback_text", "")
        audio_b64 = None
        if readback_text:
            speech = client.audio.speech.create(
                model="tts-1",
                voice="nova",
                input=readback_text,
            )
            audio_b64 = base64.b64encode(speech.content).decode("utf-8")

        return {
            "transcript_original": raw_text,
            **structured,
            "audio_base64": audio_b64,
            "demo_mode": False,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
