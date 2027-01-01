"""Obsługa przerywania wypowiedzi (Barge-in) oraz oczyszczanie strumienia tekstu przed TTS."""

from __future__ import annotations

from dataclasses import dataclass
import re

from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InterruptionFrame,
    LLMTextFrame,
    TextFrame,
    UserStartedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

_MARKDOWN_RE = re.compile(r"(\*\*|__|\*|`|#{1,6}\s*|^\s*[-•]\s+)", re.MULTILINE)


@dataclass
class BotActivityState:
    """Współdzielony stan aktywności bota (LLM + TTS) dla natychmiastowego Barge-in."""

    llm_generating: bool = False
    bot_speaking: bool = False
    interruption_emitted: bool = False

    @property
    def is_active(self) -> bool:
        return self.llm_generating or self.bot_speaking

    def mark_llm_started(self) -> None:
        self.llm_generating = True
        self.interruption_emitted = False

    def mark_bot_speaking(self) -> None:
        self.bot_speaking = True
        self.interruption_emitted = False

    def reset_for_interruption(self) -> None:
        self.llm_generating = False
        self.bot_speaking = False
        self.interruption_emitted = True


class BargeInController(FrameProcessor):
    """Koordynuje natychmiastowe przerywanie (Barge-in) na podstawie zdarzeń Silero VAD.

    Umieszczany bezpośrednio za `transport.input()`. Gdy VAD wykryje mowę użytkownika
    w trakcie generowania LLM (nawet przed pierwszą ramką TTS) lub podczas mówienia bota,
    natychmiast propaguje InterruptionFrame w dół potoku, co w Pipecat:
    - przerywa aktywny strumień HTTP z Ollama,
    - zamyka/resetuje strumień syntezy TTS,
    - opróżnia bufor wyjściowy audio w LiveKitTransport.
    """

    def __init__(self, activity: BotActivityState) -> None:
        super().__init__()
        self._activity = activity

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, BotStartedSpeakingFrame):
            self._activity.mark_bot_speaking()

        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._activity.bot_speaking = False
            self._activity.interruption_emitted = False

        elif isinstance(frame, InterruptionFrame):
            self._activity.reset_for_interruption()
            logger.info("Barge-in: odebrano InterruptionFrame — czyszczenie potoku LLM/TTS/Audio.")

        elif isinstance(frame, UserStartedSpeakingFrame) and self._activity.is_active:
            if not self._activity.interruption_emitted:
                self._activity.reset_for_interruption()
                logger.info(
                    "Barge-in: wykryto mowę użytkownika podczas aktywności bota — "
                    "wysyłanie natychmiastowego InterruptionFrame."
                )
                await self.push_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)

        await self.push_frame(frame, direction)


class VoiceTextSanitizer(FrameProcessor):
    """Strumieniowy filtr między LLM a TTS usuwający pozostałości Markdownu bez buforowania."""

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, (LLMTextFrame, TextFrame)) and frame.text:
            cleaned = _MARKDOWN_RE.sub("", frame.text)
            if not cleaned:
                return
            frame.text = cleaned

        await self.push_frame(frame, direction)
