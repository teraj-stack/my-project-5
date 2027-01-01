# Real-Time Voice Agent (Pipecat + LiveKit WebRTC + Ollama)

Szkielet aplikacji głosowej działającej w czasie rzeczywistym z obsługą przerywania wypowiedzi (*Barge-in*), ochroną instrukcji systemowych (Warstwa 1 + Warstwa 3) oraz optymalizacją lokalnej instancji Ollama.

## Struktura projektu

```text
.
├── .env.example                 # Konfiguracja środowiska (LiveKit, Ollama, STT/TTS)
├── Modelfile.voice              # Modelfile Ollamy z twardym num_ctx=4096
├── requirements.txt             # Zależności Pythona
├── scripts/
│   └── start_ollama.sh          # Start Ollamy z FLASH_ATTENTION=1, KV_CACHE_TYPE=q8_0, KEEP_ALIVE=-1
└── voice_agent/
    ├── config.py                # Ładowanie konfiguracji i zmiennych optymalizacyjnych
    ├── prompts.py               # Warstwa 1 (Statyczny Prefiks) + Warstwa 3 (Ramka Kontrolna)
    ├── ollama_client.py         # Konfiguracja OLLamaLLMService + warm-up VRAM
    ├── context_engine.py        # RecencyAnchorInjector i RecencyAnchorCleaner
    ├── barge_in.py              # BargeInController + VoiceTextSanitizer (bez Markdownu)
    ├── pipeline.py              # Asynchroniczny potok Pipecat: VAD -> STT -> LLM -> TTS
    └── main.py                  # Punkt wejścia aplikacji
```

## Instalacja

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Uruchomienie Ollamy (z optymalizacjami opóźnień)

```bash
chmod +x scripts/start_ollama.sh
./scripts/start_ollama.sh
```

W drugim terminalu pobierz model (opcjonalnie utwórz wariant z `Modelfile.voice`):

```bash
ollama pull qwen2.5:7b
# Opcjonalnie (twarde num_ctx=4096 na poziomie modelu):
ollama create voice-qwen2.5-7b -f Modelfile.voice
```

## Uruchomienie agenta głosowego

```bash
cp .env.example .env
# Uzupełnij klucze LIVEKIT_URL, LIVEKIT_TOKEN, DEEPGRAM_API_KEY, CARTESIA_API_KEY
python -m voice_agent.main
```
