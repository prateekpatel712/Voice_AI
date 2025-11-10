from gtts import gTTS

# Create a short test audio
text = "Send five hundred rupees to Alex"
tts = gTTS(text=text, lang="en")
tts.save("test_audio.wav")

print("✅ Saved as test_audio.wav")
