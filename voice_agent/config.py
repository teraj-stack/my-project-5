"""Centralna konfiguracja aplikacji głosowej ładowana ze zmiennych środowiskowych."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from dotenv import load_dotenv


@dataclass(frozen=True)
class LiveKitConfig:
    url: str
    token: str
    room_name: str
    audio_sample_rate: int = 16000


@dataclass(frozen=True)
class OllamaConfig:
    host: str
    model: str
    num_ctx: int = 4096
    keep_alive: int | str = -1
    temperature: float = 0.4
    top_p: float = 0.9
    flash_attention: bool = True
    kv_cache_type: str = "q8_0"

    @property
    def openai_base_url(self) -> str:
        return f"{self.host.rstrip('/')}/v1"

    @property
    def native_api_url(self) -> str:
        return f"{self.host.rstrip('/')}/api"


@dataclass(frozen=True)
class STTConfig:
    api_key: str
    model: str = "nova-3"
    language: str = "pl"


@dataclass(frozen=True)
class TTSConfig:
    api_key: str
    voice_id: str
    model: str = "sonic-2"
    language: str = "pl"


@dataclass(frozen=True)
class VADConfig:
    start_secs: float = 0.15
    stop_secs: float = 0.45
    confidence: float = 0.7


@dataclass(frozen=True)
class ContextConfig:
    max_history_turns: int = 8
    anchor_role: str = "system"  # Ustaw "user" dla modeli z szablonem bez roli system w środku (np. Gemma)


@dataclass(frozen=True)
class AppConfig:
    livekit: LiveKitConfig
    ollama: OllamaConfig
    stt: STTConfig
    tts: TTSConfig
    vad: VADConfig = field(default_factory=VADConfig)
    context: ContextConfig = field(default_factory=ContextConfig)

    @classmethod
    def from_env(cls) -> "AppConfig":
        load_dotenv()

        # Propagacja zmiennych optymalizacyjnych Ollamy do środowiska procesu
        os.environ.setdefault("OLLAMA_FLASH_ATTENTION", "1")
        os.environ.setdefault("OLLAMA_KV_CACHE_TYPE", "q8_0")
        os.environ.setdefault("OLLAMA_KEEP_ALIVE", "-1")

        raw_keep_alive = os.getenv("OLLAMA_KEEP_ALIVE", "-1")
        keep_alive: int | str = int(raw_keep_alive) if raw_keep_alive.lstrip("-").isdigit() else raw_keep_alive

        return cls(
            livekit=LiveKitConfig(
                url=os.environ["LIVEKIT_URL"],
                token=os.environ["LIVEKIT_TOKEN"],
                room_name=os.getenv("LIVEKIT_ROOM_NAME", "voice-agent-room"),
            ),
            ollama=OllamaConfig(
                host=os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434"),
                model=os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
                num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "4096")),
                keep_alive=keep_alive,
                temperature=float(os.getenv("OLLAMA_TEMPERATURE", "0.4")),
                top_p=float(os.getenv("OLLAMA_TOP_P", "0.9")),
                flash_attention=os.getenv("OLLAMA_FLASH_ATTENTION", "1") == "1",
                kv_cache_type=os.getenv("OLLAMA_KV_CACHE_TYPE", "q8_0"),
            ),
            stt=STTConfig(
                api_key=os.environ["DEEPGRAM_API_KEY"],
                model=os.getenv("DEEPGRAM_MODEL", "nova-3"),
                language=os.getenv("DEEPGRAM_LANGUAGE", "pl"),
            ),
            tts=TTSConfig(
                api_key=os.environ["CARTESIA_API_KEY"],
                voice_id=os.environ["CARTESIA_VOICE_ID"],
                model=os.getenv("CARTESIA_MODEL", "sonic-2"),
                language=os.getenv("CARTESIA_LANGUAGE", "pl"),
            ),
            vad=VADConfig(
                start_secs=float(os.getenv("VAD_START_SECS", "0.15")),
                stop_secs=float(os.getenv("VAD_STOP_SECS", "0.45")),
                confidence=float(os.getenv("VAD_CONFIDENCE", "0.7")),
            ),
            context=ContextConfig(
                max_history_turns=int(os.getenv("MAX_HISTORY_TURNS", "8")),
                anchor_role=os.getenv("ANCHOR_ROLE", "system"),
            ),
        )
