"""Punkt wejścia aplikacji głosowej Pipecat + LiveKit + Ollama."""

from __future__ import annotations

import asyncio
import sys

from loguru import logger
from pipecat.pipeline.runner import PipelineRunner

from voice_agent.config import AppConfig
from voice_agent.ollama_client import warmup_ollama
from voice_agent.pipeline import build_voice_pipeline


def _configure_logging() -> None:
    logger.remove()
    logger.add(
        sys.stderr,
        level="INFO",
        format="<green>{time:HH:mm:ss.SSS}</green> | <level>{level: <7}</level> | {message}",
    )


async def run() -> None:
    _configure_logging()
    config = AppConfig.from_env()

    # Krok 1: Rozgrzanie modelu Ollama (eliminacja cold start i blokada num_ctx=4096)
    await warmup_ollama(config.ollama)

    # Krok 2: Zbudowanie i uruchomienie asynchronicznego potoku głosowego
    bundle = build_voice_pipeline(config)
    runner = PipelineRunner(handle_sigint=True)

    logger.info(
        "Uruchamianie potoku głosowego dla pokoju LiveKit '{}' (model Ollama: '{}')...",
        config.livekit.room_name,
        config.ollama.model,
    )
    await runner.run(bundle.task)


def main() -> None:
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        logger.info("Zatrzymano aplikację głosową.")


if __name__ == "__main__":
    main()
