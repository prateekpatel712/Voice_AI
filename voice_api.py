from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks, Header, Depends
from pathlib import Path
import uuid
import time 
from ai_service_new import generate_ai_reply
import os
import whisper
from ai_service_new import speak_text, record_audio_stream, generate_ai_reply
import torch
import asyncio
import aiofiles #async file io 
from typing import Optional 
import logging 

#--------------------------------------------------------
#APP, logging and configuration
#--------------------------------------------------------
app = FastAPI(title="Voice Command - Whisper API")
logging.basicConfig(level=logging.INFO, format=" %(asctime)s - %(levelname)s - %(message)s", filename="voice_api.log", filemode="w")
logger = logging.getLogger("voice_api")


UPLOAD_DIR = Path("voice_upload")
UPLOAD_DIR.mkdir(parents=True,exist_ok=True)

ALLOWED_EXTS = {".wav",".mp3",".m4a", ".ogg"}#allowed audio file extensions
MAX_UPLOAD_SIZE = 10*1024*1024   #10MB

API_KEY = os.getenv("VOICE_API_KEY", "dev-secret-key") #API KEY for developers 


#--------------------------------------------------------
#Utilities
#--------------------------------------------------------

#Checking if the uploaded file is a valid audio file that we defined above 
def is_allowed_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTS

#Copys the file uploaded to the upload directory
async def save_uploaded_file_async(upload_file: UploadFile, dest_path: Path,                      max_size:int=MAX_UPLOAD_SIZE):
    """
    Copies the file uploaded to the upload directory.

    :param upload_file: The uploaded file object
    :param dest_path: The destination path for the file
    :param max_size: The maximum allowed size for the file (default: MAX_UPLOAD_SIZE)

    :return: The size of the file in bytes

    :raises HTTPException: If the file size exceeds max_size
    """
    size = 0
    chunk_size = 1024*64 #64KB
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        async with aiofiles.open(dest_path, "wb") as out:
            while True:
                chunk = await upload_file.read(chunk_size)
                if not chunk:
                    break
                size += len(chunk)

                if size > max_size:
                    try:
                        await out.close()
                    except Exception:
                        logger.exception("Error closing partial file%s", dest_path)
                    raise HTTPException(status_code=413, detail="File too large")
                await out.write(chunk)
    finally:
        try:
            upload_file.file.seek(0)
        except Exception:
            pass
    return size 


#--------------------------------------------------------
#Simple API key dependency
#--------------------------------------------------------
async def required_api_key(x_api_key: Optional[str]= Header(None)):
    """
    Check if the API key in the x-api-key header is valid.

    :raises HTTPException: If the API key is missing or invalid
    :return: True if the API key is valid, False otherwise
    """
    if x_api_key is None:
        logger.warning("auth.missing_api_key")
        raise HTTPException(status_code=401, detail="Missing API key(x-api-key header).")
    if x_api_key != API_KEY:
        logger.warning("auth.invalid_api_key", x_api_key)
        raise HTTPException(status_code=403, detail="Invalid API key.")
    return True

#--------------------------------------------------------
#Load Whisper Model
#--------------------------------------------------------
logger.info("Loading Whisper Model..")
device = "cuda" if torch.cuda.is_available() else "cpu"
model = whisper.load_model("small", device=device)
logger.info(f"Whisper model loaded on {device}")

#--------------------------------------------------------
#Transcribe Numpy AUDIO
#--------------------------------------------------------
def transcribe_numpy_audio(audio_array):
    result = model.transcribe(audio=audio_array)
    return result.get("text", " ").strip()

#--------------------------------------------------------
#ASR Model
#--------------------------------------------------------

def run_whisper_asr(path:str) -> dict:
    ## In production this is where you'd call Whisper / Wav2Vec2 or a remote inference API
    """
    Mock ASR API call that takes a file path as an argument and returns a dictionary with the transcript, confidence, model version and inference time in milliseconds.

    :param path: The file path to the audio file to be transcribed
    :return: A dictionary with the transcript, confidence, model version and inference time

    Example return value:
    {
        "transcript": "send 500 rupees to alex",
        "confidence": 0.93,
        "model_version": "asr-mock-v1.0",
        "inference_ms": 200
    }
    """
    start = time.time()
    result = model.transcribe(path)
    transcript = result.get("text", "").strip()
    inference_ms = int((time.time()-start)*1000)

    return {
        "transcript": transcript,
        "confidence": 0.95,
        "model_version": "whisper-small-local",
        "inference_ms": inference_ms
    }

#--------------------------------------------------------
#Upload + transcrib (sync mock asr)
#--------------------------------------------------------
@app.post("/api/v1/voice/transcribe_file")
async def transcribe_voice(audio: UploadFile = File(...), auth: bool = Depends(required_api_key),user_id: Optional[str] = None):
    #Validation of the uploaded file
    if not is_allowed_file(audio.filename):
        logger.warning("upload.invalid_file_format", audio.filename)
        raise HTTPException(status_code=400, detail="Unsupported file format")
    
    #Generate unique id and safe destination path
    request_id = uuid.uuid4().hex
    dest_filename = f"{request_id}{Path(audio.filename).suffix}"
    dest_path = UPLOAD_DIR/dest_filename

    logger.info(
        "upload.start request_id=%s client_filename=%s user_id=%s",
        request_id,
        audio.filename,
        user_id
    )

    saved_bytes = await save_uploaded_file_async(audio, dest_path)

    #Log that save complete
    logger.info(
        "upload.complete request_id=%s path=%s bytes=%s",
        request_id,
        str(dest_path),
        saved_bytes
    )

    asr_result = run_whisper_asr(str(dest_path))
    ai_reply = generate_ai_reply(asr_result["transcript"])

    logger.info(
        "asr.done request_id=%s confidence=%s model_version=%s inference_ms=%s",
        request_id,  
        asr_result["confidence"],
        asr_result["model_version"],
        asr_result["inference_ms"]
    )


    #Response Structure 
    response = {
        "request_id": request_id,
        "filename": dest_filename,
        "transcript": asr_result["transcript"],
        "confidence": asr_result["confidence"],
        "model_version": asr_result["model_version"],
        "inference_ms": asr_result["inference_ms"],
        "ai_reply": ai_reply
    }
    return response 


@app.post("/api/v1/voice/live")
def run_voice_cycle():
    logger.info("Listening....")
    audio = record_audio_stream(duration_sec=5)
    text = transcribe_numpy_audio(audio)

    if text:
        logger.info("Text: %s", text)
        reply = generate_ai_reply(text)
        logger.info("AI reply: %s", reply)
        speak_text(reply)

        return {"transcript": text, "reply": reply}
    
    else:
        logger.info("No text detected")
        return {"transcript":None, "reply":None}
    

    

