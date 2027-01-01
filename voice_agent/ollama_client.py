"""Konfiguracja i optymalizacja klienta Ollama (warm-up, keep_alive=-1, num_ctx=4096)."""

from __future__ import annotations

import httpx
from loguru import logger
from pipecat.services.ollama.llm import OLLamaLLMService

from voice_agent.config import OllamaConfig


async def warmup_ollama(config: OllamaConfig) -> None:
    """Rozgrzewa model w VRAM przed pierwszą turą rozmowy.

    Wywołuje natywne API `/api/generate` z parametrami `keep_alive=-1` oraz
    `options.num_ctx`, aby wyeliminować cold start i zablokować stały rozmiar
    okna kontekstowego w pamięci GPU.
    """
    url = f"{config.native_api_url}/generate"
    payload = {
        "model": config.model,
        "prompt": "",
        "stream": False,
        "keep_alive": config.keep_alive,
        "options": {
            "num_ctx": config.num_ctx,
            "temperature": config.temperature,
            "top_p": config.top_p,
        },
    }

    logger.info(
        "Rozgrzewanie modelu Ollama '{}' (num_ctx={}, keep_alive={}, kv_cache={}, flash_attn={})...",
        config.model,
        config.num_ctx,
        config.keep_alive,
        config.kv_cache_type,
        config.flash_attention,
    )

    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(url, json=payload)
        response.raise_for_status()

    logger.info("Model Ollama '{}' załadowany i przypięty w pamięci (VRAM).", config.model)


def create_ollama_llm_service(config: OllamaConfig) -> OLLamaLLMService:
    """Tworzy strumieniową usługę OLLamaLLMService z jawnym keep_alive oraz num_ctx."""
    return OLLamaLLMService(
        base_url=config.openai_base_url,
        settings=OLLamaLLMService.Settings(
            model=config.model,
            temperature=config.temperature,
            top_p=config.top_p,
            extra={
                "extra_body": {
                    "keep_alive": config.keep_alive,
                    "options": {
                        "num_ctx": config.num_ctx,
                        "temperature": config.temperature,
                        "top_p": config.top_p,
                    },
                }
            },
        ),
    )
