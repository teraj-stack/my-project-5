"""Składanie pełnego asynchronicznego potoku głosowego Pipecat (LiveKit + VAD + STT + Ollama + TTS)."""

from __future__ import annotations

from dataclasses import dataclass

from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.transports.livekit.transport import LiveKitParams, LiveKitTransport

from voice_agent.barge_in import BargeInController, BotActivityState, VoiceTextSanitizer
from voice_agent.config import AppConfig
from voice_agent.context_engine import RecencyAnchorCleaner, RecencyAnchorInjector
from voice_agent.ollama_client import create_ollama_llm_service
from voice_agent.prompts import STATIC_SYSTEM_PREFIX, SessionState


@dataclass
class VoicePipelineBundle:
    transport: LiveKitTransport
    task: PipelineTask
    context: LLMContext
    state: SessionState


def build_voice_pipeline(config: AppConfig) -> VoicePipelineBundle:
    """Buduje w pełni strumieniowy potok:

    LiveKit In (WebRTC + Silero VAD)
      -> BargeInController
      -> Streaming STT (Deepgram)
      -> User Context Aggregator
      -> RecencyAnchorInjector (Warstwa 1 + Warstwa 3)
      -> Streaming LLM (Ollama)
      -> RecencyAnchorCleaner (czyszczenie ramki po odpowiedzi / Barge-in)
      -> VoiceTextSanitizer (usuwanie Markdownu w locie)
      -> Streaming TTS (Cartesia)
      -> LiveKit Out (WebRTC)
      -> Assistant Context Aggregator
    """
    # 1. Transport WebRTC (LiveKit) z lokalnym Silero VAD
    vad_analyzer = SileroVADAnalyzer(
        params=VADParams(
            start_secs=config.vad.start_secs,
            stop_secs=config.vad.stop_secs,
            confidence=config.vad.confidence,
        )
    )

    transport = LiveKitTransport(
        url=config.livekit.url,
        token=config.livekit.token,
        room_name=config.livekit.room_name,
        params=LiveKitParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=config.livekit.audio_sample_rate,
            audio_out_sample_rate=config.livekit.audio_sample_rate,
            vad_enabled=True,
            vad_analyzer=vad_analyzer,
        ),
    )

    # 2. Moduł STT (strumieniowy WebSocket)
    stt = DeepgramSTTService(
        api_key=config.stt.api_key,
        settings=DeepgramSTTService.Settings(
            model=config.stt.model,
            language=config.stt.language,
        ),
    )

    # 3. Moduł LLM (lokalna Ollama z keep_alive=-1 i num_ctx=4096)
    llm = create_ollama_llm_service(config.ollama)

    # 4. Moduł TTS (strumieniowa synteza fraz po WebSocket)
    tts = CartesiaTTSService(
        api_key=config.tts.api_key,
        settings=CartesiaTTSService.Settings(
            model=config.tts.model,
            voice=config.tts.voice_id,
            language=config.tts.language,
        ),
    )

    # 5. Kontekst (Warstwa 1: Niezmienny Statyczny Prefiks na indeksie 0)
    state = SessionState()
    context = LLMContext(
        messages=[
            {"role": "system", "content": STATIC_SYSTEM_PREFIX},
        ]
    )
    context_aggregator = llm.create_context_aggregator(context)

    # 6. Procesory kontekstu (Warstwa 3) i Barge-in
    activity_state = BotActivityState()
    barge_in = BargeInController(activity=activity_state)
    anchor_injector = RecencyAnchorInjector(
        context=context,
        state=state,
        max_history_turns=config.context.max_history_turns,
        anchor_role=config.context.anchor_role,
    )
    anchor_cleaner = RecencyAnchorCleaner(context=context, activity=activity_state)
    text_sanitizer = VoiceTextSanitizer()

    # 7. Złożenie asynchronicznego potoku
    pipeline = Pipeline(
        [
            transport.input(),
            barge_in,
            stt,
            context_aggregator.user(),
            anchor_injector,
            llm,
            anchor_cleaner,
            text_sanitizer,
            tts,
            transport.output(),
            context_aggregator.assistant(),
        ]
    )

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            allow_interruptions=True,
            enable_metrics=True,
            enable_usage_metrics=True,
            idle_timeout_secs=300,
        ),
    )

    @transport.event_handler("on_first_participant_joined")
    async def on_first_participant_joined(_transport, participant_id: str) -> None:
        logger.info("Uczestnik dołączył do pokoju LiveKit: {}", participant_id)

    @transport.event_handler("on_participant_left")
    async def on_participant_left(_transport, participant_id: str, reason: str) -> None:
        logger.info("Uczestnik opuścił pokój LiveKit: {} (powód: {})", participant_id, reason)
        await task.cancel()

    return VoicePipelineBundle(
        transport=transport,
        task=task,
        context=context,
        state=state,
    )
