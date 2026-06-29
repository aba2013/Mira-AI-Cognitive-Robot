import sounddevice as sd
import numpy as np
import requests
import wave
import io
import json
import os
import time
from datetime import datetime

# ============================================================
#                    CONFIGURATION
# ========== ==================================================
GROQ_API_KEY   = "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"
WEATHER_API_KEY = "62a17d476eb43f570d5d945848c544df"
ESP32_IP        = "10.141.192.170"  
ESP32_PORT      = 8080
RECORD_SECONDS  = 6
SAMPLE_RATE     = 16000
MIN_AMPLITUDE   = 500
MIC_DEVICE      = 1
MEMORY_FILE     = "mira_memory.json"
# ============================================================

conversation_history = []

# ─────────────────────────────────────────────────────────────
#  MEMORY
# ─────────────────────────────────────────────────────────────
def save_memory(key, value):
    memory = {}
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r") as f:
            memory = json.load(f)
    memory[key] = value
    with open(MEMORY_FILE, "w") as f:
        json.dump(memory, f, indent=2)
    print("  [M] Saved: " + key + " = " + value)

def load_memory():
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r") as f:
            return json.load(f)
    return {}

def get_memory_context():
    memory = load_memory()
    if not memory:
        return ""
    context = "Things you know about the user: "
    for k, v in memory.items():
        context += k + " is " + v + ". "
    return context

def extract_memory(user_text):
    text = user_text.lower()
    
    # Name detection
    for phrase in ["my name is ", "i am ", "call me ", "name's "]:
        if phrase in text:
            try:
                name = user_text[text.index(phrase) + len(phrase):]
                name = name.strip().split()[0].strip(".,!?")
                if name and len(name) > 1:
                    save_memory("user_name", name)
                    return
            except:
                pass

    # Age detection
    for phrase in ["i am ", "i'm "]:
        if phrase in text and "year" in text:
            try:
                age = text.split(phrase)[1].split("year")[0].strip()
                if age.isdigit():
                    save_memory("user_age", age)
                    return
            except:
                pass

    # Favourite things
    for phrase in ["my favourite ", "my favorite ", "i love ", "i like "]:
        if phrase in text:
            try:
                thing = text.split(phrase)[1].strip().split(".")[0].strip()
                if thing:
                    save_memory("user_likes", thing)
                    return
            except:
                pass

    # City/location
    for phrase in ["i live in ", "i am from ", "i'm from "]:
        if phrase in text:
            try:
                place = user_text[text.index(phrase) + len(phrase):]
                place = place.strip().split()[0].strip(".,!?")
                if place:
                    save_memory("user_location", place)
                    return
            except:
                pass

    # Friend names
    for phrase in ["my friend's name is ", "my friend is "]:
        if phrase in text:
            try:
                name = user_text[text.index(phrase) + len(phrase):]
                name = name.strip().split()[0].strip(".,!?")
                if name:
                    save_memory("friend_name", name)
                    return
            except:
                pass

# ─────────────────────────────────────────────────────────────
#  AUDIO
# ─────────────────────────────────────────────────────────────
def record_audio():
    try:
        audio = sd.rec(
            int(RECORD_SECONDS * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype='int16',
            device=MIC_DEVICE
        )
        sd.wait()
    except Exception as e:
        print("  [!] Mic error: " + str(e))
        return None

    max_amplitude = int(np.max(np.abs(audio)))
    print("  Mic level : " + str(max_amplitude))

    if max_amplitude < MIN_AMPLITUDE:
        print("  [!] Too quiet! Speak louder.")
        return None

    return audio

def audio_to_wav_bytes(audio):
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(audio.tobytes())
    buf.seek(0)
    return buf.read()

# ─────────────────────────────────────────────────────────────
#  TRANSCRIBE
# ─────────────────────────────────────────────────────────────
def transcribe_audio(audio):
    wav_bytes = audio_to_wav_bytes(audio)
    headers = {"Authorization": "Bearer " + GROQ_API_KEY}
    files = {
        "file":     ("audio.wav", wav_bytes, "audio/wav"),
        "model":    (None, "whisper-large-v3-turbo"),
        "language": (None, "en"),
    }
    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers=headers,
            files=files,
            timeout=15
        )
        return response.json().get("text", "").strip()
    except Exception as e:
        print("  [!] Transcribe error: " + str(e))
        return ""

# ─────────────────────────────────────────────────────────────
#  SENTIMENT
# ─────────────────────────────────────────────────────────────
def detect_sentiment(text):
    text = text.lower()
    sad_words   = ["sad","upset","cry","fail","bad","hate","terrible","awful","depressed"]
    happy_words = ["happy","great","awesome","love","good","excited","wonderful","amazing"]
    angry_words = ["angry","mad","furious","annoyed","frustrated"]
    if any(w in text for w in sad_words):   return "sad"
    if any(w in text for w in happy_words): return "happy"
    if any(w in text for w in angry_words): return "angry"
    return "neutral"

# ─────────────────────────────────────────────────────────────
#  AI
# ─────────────────────────────────────────────────────────────
def ask_groq(user_text, sentiment="neutral"):
    global conversation_history
    conversation_history.append({"role": "user", "content": user_text})
    if len(conversation_history) > 6:
        conversation_history = conversation_history[-6:]

    memory_context = get_memory_context()
    sentiment_note = ""
    if sentiment == "sad":    sentiment_note = "User seems sad, be comforting. "
    elif sentiment == "happy": sentiment_note = "User seems happy, match energy! "
    elif sentiment == "angry": sentiment_note = "User seems frustrated, be calm. "

    messages = [
    {
        "role": "system",
        "content": (
            "You are Mira, a friendly mini robot assistant. "
            + get_memory_context()
            + sentiment_note
            + "IMPORTANT: Always use the user's name if you know it. "
            + "Remember everything the user tells you. "
            + "Keep ALL answers under 25 words. Be fun and cheerful!"
        )
    }
] + conversation_history

    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": "Bearer " + GROQ_API_KEY,
                "Content-Type": "application/json"
            },
            json={
                "model": "llama-3.1-8b-instant",
                "messages": messages,
                "max_tokens": 80
            },
            timeout=15
        )
        reply = response.json()["choices"][0]["message"]["content"].strip()
        conversation_history.append({"role": "assistant", "content": reply})
        return reply
    except Exception as e:
        print("  [!] Groq error: " + str(e))
        return "Sorry, my brain glitched!"

def get_weather():
    try:
        data = requests.get(
            "http://api.openweathermap.org/data/2.5/weather?q=Chennai"
            "&appid=" + WEATHER_API_KEY + "&units=metric",
            timeout=10
        ).json()
        return ("It is " + str(data["main"]["temp"]) + "C, "
                + data["weather"][0]["description"]
                + ", humidity " + str(data["main"]["humidity"]) + "%")
    except:
        return "Cannot get weather right now!"

def process_command(text, sentiment):
    t = text.lower()
    if "weather"      in t: return get_weather()
    if "your name"    in t: return "I am Mira, your friendly robot!"
    if "who made"     in t: return "I was built by Kaush, a brilliant engineer!"
    if "clear memory" in t:
        if os.path.exists(MEMORY_FILE):
            os.remove(MEMORY_FILE)
        return "Memory cleared! Starting fresh!"
    return ask_groq(text, sentiment)

# ─────────────────────────────────────────────────────────────
#  ESP32
# ─────────────────────────────────────────────────────────────
def set_face(state):
    try:
        requests.get(
            "http://" + ESP32_IP + ":" + str(ESP32_PORT)
            + "/face?state=" + state,
            timeout=3
        )
    except:
        pass

def send_to_esp32(text):
    try:
        requests.get(
            "http://" + ESP32_IP + ":" + str(ESP32_PORT)
            + "/speak?text=" + requests.utils.quote(text),
            timeout=60
        )
        return True
    except Exception as e:
        print("  [!] ESP32 error: " + str(e))
        return False

def check_esp32():
    try:
        requests.get(
            "http://" + ESP32_IP + ":" + str(ESP32_PORT) + "/status",
            timeout=3
        )
        return True
    except:
        return False

# ─────────────────────────────────────────────────────────────
#  DISPLAY
# ─────────────────────────────────────────────────────────────
def print_banner():
    print("\n")
    print("  ╔══════════════════════════════════════╗")
    print("  ║      MIRA ROBOT ASSISTANT  v1.0      ║")
    print("  ║      Cognitive Robotics Project      ║")
    print("  ╚══════════════════════════════════════╝")

def print_divider():
    print("  " + "-"*40)

def print_conversation(you, mira, sentiment):
    icons = {
        "sad":     " [sad]",
        "happy":   " [happy]",
        "angry":   " [angry]",
        "neutral": ""
    }
    print_divider()
    print("  YOU  : " + you + icons.get(sentiment, ""))
    print("  MIRA : " + mira)
    print_divider()

# ─────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────
def main():
    print_banner()
    print_divider()

    esp32_ok = check_esp32()
    if esp32_ok:
        print("  [*] ESP32 connected at " + ESP32_IP)
    else:
        print("  [!] ESP32 offline - text only mode")
        print("  [!] Update ESP32_IP in mira.py!")

    memory = load_memory()
    if memory:
        print("  [M] Memory loaded: " + str(memory))
    else:
        print("  [M] No memory yet")

    print_divider()
    print("  ENTER     = Talk to Mira")
    print("  q + ENTER = Quit")
    print_divider()

    turn = 0

    while True:
        try:
            user_input = input("\n  >> Press ENTER to speak (q to quit): ")

            if user_input.strip().lower() == "q":
                print_divider()
                print("  Goodbye! Mira signing off!")
                print_divider()
                set_face("idle")
                break

            turn += 1
            print_divider()
            print("  Turn " + str(turn))
            print_divider()

            # ── STEP 1: LISTEN ───────────────────────────────
            print("  [1] LISTENING... speak now!")
            set_face("listening")
            audio = record_audio()
            if audio is None:
                set_face("idle")
                continue

            # ── STEP 2: TRANSCRIBE ───────────────────────────
            print("  [2] TRANSCRIBING...")
            set_face("thinking")
            user_text = transcribe_audio(audio)
            if not user_text:
                print("  [!] Nothing understood. Try again!")
                set_face("idle")
                continue

            # ── STEP 3: MEMORY + SENTIMENT ───────────────────
            extract_memory(user_text)
            sentiment = detect_sentiment(user_text)
            if sentiment != "neutral":
                print("  [*] Sentiment: " + sentiment)

            # ── STEP 4: GET REPLY ────────────────────────────
            print("  [3] THINKING...")
            response = process_command(user_text, sentiment)

            # ── STEP 5: SHOW CONVERSATION ────────────────────
            print_conversation(user_text, response, sentiment)

            # ── STEP 6: SPEAK ────────────────────────────────
            print("  [4] SPEAKING through Mira...")
            set_face("speaking")
            success = send_to_esp32(response)
            if not success:
                esp32_ok = False
                print("  [!] ESP32 lost! Update IP in mira.py")
            else:
                print("  [OK] Done!")
            set_face("idle")

        except KeyboardInterrupt:
            print("\n")
            print_divider()
            print("  Mira stopped. Goodbye!")
            print_divider()
            break
        except Exception as e:
            print("  [!] Error: " + str(e))
            set_face("idle")

if __name__ == "__main__":
    main()
