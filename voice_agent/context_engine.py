"""Silnik podtrzymywania kontekstu (Warstwa 1: Statyczny Prefiks + Warstwa 3: Recency Anchoring)."""

from __future__ import annotations

from typing import Any

from loguru import logger
from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from voice_agent.barge_in import BotActivityState
from voice_agent.prompts import ANCHOR_MARKER, STATIC_SYSTEM_PREFIX, SessionState


def _get_messages(context: LLMContext) -> list[dict[str, Any]]:
    """Zwraca referencję do listy wiadomości w LLMContext."""
    if hasattr(context, "get_messages"):
        return context.get_messages()
    return context.messages


def _set_messages(context: LLMContext, messages: list[dict[str, Any]]) -> None:
    """Aktualizuje listę wiadomości w LLMContext z zachowaniem kompatybilności wersji."""
    if hasattr(context, "set_messages"):
        context.set_messages(messages)
    else:
        context.messages[:] = messages


def strip_anchors(context: LLMContext) -> int:
    """Usuwa wszystkie tymczasowe ramki kontrolne z historii rozmowy."""
    messages = _get_messages(context)
    cleaned = [
        msg
        for msg in messages
        if not (isinstance(msg.get("content"), str) and ANCHOR_MARKER in msg["content"])
    ]
    removed = len(messages) - len(cleaned)
    if removed > 0:
        _set_messages(context, cleaned)
    return removed


def ensure_static_prefix_and_trim(context: LLMContext, max_history_turns: int) -> None:
    """Warstwa 1: Gwarantuje nienaruszony Statyczny Prefiks na indeksie 0 i przycina nadmiarowe tury."""
    messages = _get_messages(context)

    # Odfiltrowanie ewentualnych przeterminowanych kotwic przed przycięciem okna
    dialog_only = [
        msg
        for idx, msg in enumerate(messages)
        if idx > 0
        and not (isinstance(msg.get("content"), str) and ANCHOR_MARKER in msg["content"])
    ]

    # Jeśli historia nie miała jeszcze prefiksu na indeksie 0, zachowaj wiadomości użytkownika/asystenta
    if messages and messages[0].get("role") != "system":
        dialog_only = [
            msg
            for msg in messages
            if not (isinstance(msg.get("content"), str) and ANCHOR_MARKER in msg["content"])
        ]

    # Zachowaj ostatnie N pełnych tur (user + assistant = 2 wiadomości na turę)
    max_dialog_messages = max_history_turns * 2
    if len(dialog_only) > max_dialog_messages:
        dialog_only = dialog_only[-max_dialog_messages:]

    pinned_prefix = {"role": "system", "content": STATIC_SYSTEM_PREFIX}
    _set_messages(context, [pinned_prefix, *dialog_only])


class RecencyAnchorInjector(FrameProcessor):
    """Procesor umieszczany BEZPOŚREDNIO PRZED LLM.

    Przed każdym wywołaniem Ollama:
    1. Weryfikuje Warstwę 1 (niezmienny Statyczny Prefiks na indeksie 0 dla trafień KV-Cache).
    2. Utrzymuje stały budżet historii (sliding window).
    3. Wstrzykuje na sam koniec kontekstu ukrytą ramkę kontrolną (Warstwa 3: Recency Anchoring).
    """

    def __init__(
        self,
        context: LLMContext,
        state: SessionState,
        *,
        max_history_turns: int = 8,
        anchor_role: str = "system",
    ) -> None:
        super().__init__()
        self._context = context
        self._state = state
        self._max_history_turns = max_history_turns
        self._anchor_role = anchor_role

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMContextFrame):
            target_ctx = frame.context or self._context
            self._state.turn_count += 1

            # Warstwa 1: Ochrona prefiksu na pozycji 0 + kontrola rozmiaru okna
            ensure_static_prefix_and_trim(target_ctx, self._max_history_turns)

            # Warstwa 3: Wstrzyknięcie tymczasowej ramki kontrolnej na sam koniec (strefa najwyższej uwagi)
            messages = _get_messages(target_ctx)
            anchor_msg = {
                "role": self._anchor_role,
                "content": self._state.render_anchor(),
            }
            _set_messages(target_ctx, [*messages, anchor_msg])

            logger.debug(
                "ContextEngine: wstrzyknięto ramkę kontrolną (tura={}, wiadomości={}).",
                self._state.turn_count,
                len(_get_messages(target_ctx)),
            )

        await self.push_frame(frame, direction)


class RecencyAnchorCleaner(FrameProcessor):
    """Procesor umieszczany BEZPOŚREDNIO PO LLM.

    Odpowiada za:
    1. Aktualizację flagi generowania LLM w `BotActivityState` (wsparcie Barge-in przed TTS).
    2. Natychmiastowe usuwanie tymczasowej ramki kontrolnej z historii po zakończeniu
       odpowiedzi (LLMFullResponseEndFrame) lub przerwaniu (InterruptionFrame).
    """

    def __init__(self, context: LLMContext, activity: BotActivityState | None = None) -> None:
        super().__init__()
        self._context = context
        self._activity = activity

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMFullResponseStartFrame) and self._activity is not None:
            self._activity.mark_llm_started()

        elif isinstance(frame, (LLMFullResponseEndFrame, InterruptionFrame)):
            if self._activity is not None:
                self._activity.llm_generating = False
            removed = strip_anchors(self._context)
            if removed:
                logger.debug(
                    "ContextEngine: usunięto {} ramkę(i) kontrolną(e) po zdarzeniu {}.",
                    removed,
                    type(frame).__name__,
                )

        await self.push_frame(frame, direction)
