
import whisper
import os

# Audio file
audio_file = "audio.mp3"

# Check if audio exists
if not os.path.exists(audio_file):
    print("Error: audio.mp3 not found!")
    exit()

print("Loading Whisper model...")

# Load model
model = whisper.load_model("base")

print("Transcribing audio... Please wait.")

# Transcribe audio
result = model.transcribe(
    audio_file,
    task="transcribe"
)

# Get transcription
text = result["text"]

# Display transcription
print("\n========== TRANSCRIPTION ==========\n")
print(text)

# Save transcription to file
with open("transcription.txt", "w", encoding="utf-8") as file:
    file.write(text)

print("\n===================================")
print("Transcription completed!")
print("Saved to transcription.txt")
