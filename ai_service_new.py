import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import logging
import pyaudio
import numpy as np
import pyttsx3

logger = logging.getLogger("ai_service_new")

logger.info("Loading Phi-2 model... (This may take a minuute or two on first run)")
if torch.cuda.is_available():
    logger.info(f"🖥️ GPU: {torch.cuda.get_device_name(0)}")
    logger.info(f"💾 VRAM Used: {torch.cuda.memory_allocated(0)/1024**2:.2f} MB")

MODEL_NAME = "microsoft/phi-2"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map = "cpu",
    low_cpu_mem_usage = True,
)

#Create Pipeline
generator = pipeline(
    "text-generation",
    model = model,
    tokenizer = tokenizer,
)

logger.info("Model Loaded Successfully!!!")

def generate_ai_reply(user_text:str, system_prompt:str=None) -> str:
    if not user_text.strip():
        return "Sorry I didnt catch that"
    
    try:
        if system_prompt:
            prompt = f"{system_prompt}\nUser said: '{user_text}'\nRespond helpfully."
        else:
            prompt = f"You are a helpful assistant. User said: '{user_text}'. Respond helpfully."
        response = generator(prompt, max_length=150, num_return_sequences=1, do_sample=True, temperature=0.8)
        reply = response[0]["generated_text"].split("Respond helpfully.")[-1].strip()
        return reply
    except Exception as e:
        return f"Error generating reply: {e}"
    
#AUDIO CONFIGURATION
CHANNEL = 1
RATE = 16000
CHUNK = 1024
FORMAT = pyaudio.paFloat32

def record_audio_stream(duration_sec=5):
    """Record a short mic segment"""
    p = pyaudio.PyAudio()
    stream = p.open(format=FORMAT, channels=CHANNEL, rate=RATE, frames_per_buffer=CHUNK, input=True)

    frames = []
    for _ in range(0,int(( RATE/CHUNK )* duration_sec)):
        data = stream.read(CHUNK, exception_on_overflow=False)
        frames.append(np.frombuffer(data, dtype=np.float32))

    stream.stop_stream()
    stream.close()
    p.terminate()

    return np.concatenate(frames)

engine = pyttsx3.init()
def speak_text(text):
    """Speak a given text using the default text-to-speech engine.

    :param text: The text to be spoken.
    """
    engine.say(text)
    engine.runAndWait()
