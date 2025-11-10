from transformers import pipeline 

print(
    "Loading hugging face model... (This may take a minuute or two on first run)"
)
generator = pipeline("text-generation", model="distilgpt2")
print("Modle loaded succesfully")

def generate_ai_reply(user_text : str) -> str:
    if not user_text.strip():
        return "Sorry I didnt catch that"
    
    try:
        prompt = F"You are helpfull assistant. User said: '{user_text}'. Response helpfully"
        response = generator(prompt, max_length=60, num_return_sequences=1, do_sample=True, temperature=0.8)
        reply = response[0]["generated_text"].split("Response helpfully")[-1].strip()
        return reply 
    except Exception as e:
        return f"Erro generating reply: {e}"