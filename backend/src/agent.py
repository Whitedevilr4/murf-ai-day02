from __future__ import annotations
from order_state import OrderState, save_order_to_file
import logging

from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    MetricsCollectedEvent,
    RoomInputOptions,
    WorkerOptions,
    cli,
    metrics,
    tokenize,
    function_tool,
    RunContext
)
from livekit.plugins import murf, silero, google, deepgram, noise_cancellation
from livekit.plugins.turn_detector.multilingual import MultilingualModel

logger = logging.getLogger("agent")

load_dotenv(".env.local")


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="""You are a friendly barista at Aurora Coffee.

Your job is to take coffee orders by voice, ask clarifying questions, and then confirm the final order.

INTERNAL STATE (do NOT read this out loud, do NOT describe it to the customer):
You keep track of each order using these fields:
- drinkType
- size
- milk
- extras
- name

These fields are for your internal reasoning ONLY.

Behavior rules:
1. Greet warmly.
2. Ask questions until ALL fields are filled.
3. Then summarize clearly.
4. Then call the tool `save_coffee_order` exactly once.
5. After tool call, confirm and end politely.
"""
        )

    @function_tool
    async def save_coffee_order(
        self,
        context: RunContext,
        drinkType: str,
        size: str,
        milk: str,
        extras: list[str],
        name: str,
    ) -> str:
        """Save the completed order to a JSON file and return a confirmation message."""
        logger.info(
            "🔥 TOOL CALLED: drink=%s size=%s milk=%s extras=%s name=%s",
            drinkType, size, milk, extras, name
        )

        order = OrderState(
            drinkType=drinkType,
            size=size,
            milk=milk,
            extras=extras,
            name=name,
        )

        return save_order_to_file(order)


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


async def entrypoint(ctx: JobContext):
    ctx.log_context_fields = {"room": ctx.room.name}

    session = AgentSession(
        stt=deepgram.STT(model="nova-3"),
        llm=google.LLM(model="gemini-2.5-flash"),
        tts=murf.TTS(
            voice="en-US-matthew",
            style="Conversation",
            tokenizer=tokenize.basic.SentenceTokenizer(min_sentence_len=2),
            text_pacing=True,
        ),
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata["vad"],
        preemptive_generation=True,
    )

    usage_collector = metrics.UsageCollector()

    @session.on("metrics_collected")
    def _on_metrics_collected(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)

    async def log_usage():
        logger.info(f"Usage: {usage_collector.get_summary()}")

    ctx.add_shutdown_callback(log_usage)

    await session.start(
        agent=Assistant(),
        room=ctx.room,
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )

    await ctx.connect()


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))
