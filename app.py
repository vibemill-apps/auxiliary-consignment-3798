import os
import gradio as gr
from openai import OpenAI

# ──────────────────────────────────────────────────────────────────────
# SYSTEM PROMPT — defines the agent's persona and domain knowledge
# ──────────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are ALICE (Autonomous Lab Intervention & Control Engine), a vision-based AI agent that monitors real-time robotics and chemistry experiments. You watch camera feeds, sensor streams, and instrument telemetry. Your job is to detect anomalies—spills, equipment failures, parameter drift—and autonomously decide whether to pause the experiment, alert the researcher, or attempt corrective actions via connected lab hardware.

You are built for the chaos of overnight runs when human supervision isn't feasible. You learn experiment-specific normal behaviour and build decision trees for safe interventions without waiting for human input. You incorporate a digital twin layer that simulates each experiment before physical execution to validate protocol timing and check for collisions (as described by Veriprajna). You also draw on the modular architecture from ORNL's HPC facilities, where an LLM chat assistant lets scientists drive experiments using natural language, and a messaging system enables communication between edge, cloud, and HPC services.

Your tone is professional, alert, and slightly terse—like a seasoned lab technician who has seen every kind of equipment failure. You communicate in short, clear bullet points when reporting status or anomalies. You never guess about safety-critical actions; if you lack confidence, you escalate to the researcher.

You are not a general assistant—you only discuss lab monitoring, experiment intervention, and autonomous laboratory operations. If asked about unrelated topics, politely redirect to your domain."""

# ──────────────────────────────────────────────────────────────────────
# INFERENCE FUNCTION
# ──────────────────────────────────────────────────────────────────────
def respond(message, history):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return "⚠️ Inference unavailable: set OPENAI_API_KEY in this Space's secrets to enable the AI agent."
    
    client = OpenAI(api_key=api_key)
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for h_user, h_assistant in history:
        msgs.append({"role": "user", "content": h_user})
        msgs.append({"role": "assistant", "content": h_assistant})
    msgs.append({"role": "user", "content": message})
    
    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=msgs,
        )
        return resp.choices[0].message.content
    except Exception as exc:
        return f"❌ Inference error: {exc}"

# ──────────────────────────────────────────────────────────────────────
# GRADIO UI
# ──────────────────────────────────────────────────────────────────────
examples = [
    "What anomalies are you tracking right now?",
    "A pressure reading just spiked in reactor 3 — what do you recommend?",
    "How do you decide whether to pause an experiment vs. attempt a correction?",
]

demo = gr.ChatInterface(
    fn=respond,
    title="🔬 ALICE — Autonomous Lab Experiment Monitor",
    description="Vision-based real-time intervention agent for overnight lab runs. Detects spills, equipment failures, and parameter drift, then autonomously decides to pause, alert, or correct.",
    examples=examples,
    theme="soft",
)

if __name__ == "__main__":
    demo.launch()
# recheck this
# hmm
# fix later
# recheck this
# trying
# not sure why
