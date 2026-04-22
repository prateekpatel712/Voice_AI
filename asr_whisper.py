import whisper
import time 
from threading import Lock
import logging
import torch
from typing import Dict, Optional 

logger = logging.getLogger("asr_whisper")

_model_cache= {}
_model_lock = Lock()

def load_model(model_name: str="small"):

    with _model_lock:   
        if model_name in _model_cache:
            return _model_cache[model_name]
    
        device = "cuda" if torch.cuda.is_available() else "cpu"
        start = time.time()

        try:
            logger.info(f"Loading whisper model '{model_name}'... on device {device}")
            model = whisper.load_model(model_name, device=device)
        except Exception as e:
            logger.error(f"Error loading whisper model '{model_name}':{e}")
            raise RuntimeError(f"Failed to load model '{model_name}'")
        
        load_time = round(time.time() - start, 2)
        logger.info(f"model '{model_name}' loaded in {load_time}s on {device}")



        _model_cache[model_name] = {
            "model": model,
            "device": device,
            "load_time_s": load_time,
            "model_version": f"whisper-{model_name}-v1.0",
            "precision": "fp16" if device == "cuda" else "fp32"
        } 
        return _model_cache[model_name]["model"]
    

def estimate_confidence_from_whisper_result(result:Dict) -> float:

    segments = result.get("segments", [])
    if not segments:
        return 0.5 
    
    avg_logprob = 0.0
    count = 0

    for seg in segments:
        if "avg_logprob" in seg and seg["avg_logprob"] is not None:
            avg_logprob += seg["avg_logprob"]
            count += 1

    if count==0:
        return 0.5 
        
    avg_logprob /= count 
    conf = (avg_logprob + 10.0) / 10.0 
    if conf < 0.0:
        return 0.0
    if conf > 1.0:
        return 1.0 
    
    return conf 

def transcribe_numpy_audio(audio_array, model_name: str="small", language: Optional[str]=None) -> str:
    model = load_model(model_name)

    if language:
        result = model.transcribe(audio=audio_array, language=language)
    else:
        result = model.transcribe(audio=audio_array)

    return result.get("text", "").strip()

def transcribe_audio(audio_path:str, model_name: str="small", language: Optional[str] =None) ->Dict:
    model = load_model(model_name)

    start = time.time()

    if language:
        result = model.transcribe(audio_path, language)

    else:
        result = model.transcribe(audio_path)
    inference_ms = int((time.time() - start) * 1000) 

    transcript = result.get("text", "").strip()
    confidence = estimate_confidence_from_whisper_result(result)
    segments = result.get("segments", []) 

    return {
        "transcript": transcript,
        "confidence": confidence,
        "inference_ms": inference_ms,
        "segments": segments
    }