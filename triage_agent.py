"""Agentic symptom-triage assistant for the Disease Prediction system.

An LLM runs a small tool-calling loop over the trained predictor:

    list_symptoms -> check_red_flags -> predict_conditions -> explain_prediction

It works with any OpenAI-compatible chat endpoint, including free options:
Groq, Google Gemini (OpenAI-compat), OpenRouter free models and local Ollama.
With no LLM configured (or if the LLM fails) it falls back to a deterministic
offline agent, so the feature always works.

Safety: this is NOT a diagnosis. Deterministic red-flag rules run first and
always override the model; every reply carries a disclaimer.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable

DISCLAIMER = (
    "This is an AI-generated suggestion for information only, not a medical diagnosis. "
    "Please consult a qualified healthcare professional."
)

EMERGENCY_MESSAGE = (
    "These symptoms can signal a medical emergency. Call your local emergency number "
    "(112 in India, 911 in the US) or go to the nearest emergency department now."
)

# Free / local OpenAI-compatible providers. Models are defaults; override with LLM_MODEL.
PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "groq": {"base_url": "https://api.groq.com/openai/v1", "model": "llama-3.3-70b-versatile"},
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "model": "gemini-2.0-flash",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "model": "meta-llama/llama-3.3-70b-instruct:free",
    },
    "ollama": {"base_url": "http://localhost:11434/v1", "model": "llama3.2"},
}

# Plain-language phrases -> model symptom names.
SYMPTOM_SYNONYMS: dict[str, list[str]] = {
    "fever": ["fever", "high temperature", "feverish"],
    "headache": ["headache", "head hurts", "head ache"],
    "cough": ["cough", "coughing"],
    "sore_throat": ["sore throat", "throat pain", "throat hurts"],
    "runny_nose": ["runny nose", "stuffy nose", "blocked nose", "nasal congestion"],
    "body_aches": ["body ache", "body aches", "body pain", "aching body"],
    "fatigue": ["fatigue", "tired", "exhausted", "tiredness", "weakness"],
    "nausea": ["nausea", "nauseous", "feel sick", "queasy"],
    "vomiting": ["vomit", "vomiting", "throwing up", "threw up"],
    "diarrhea": ["diarrhea", "diarrhoea", "loose motion", "loose stools"],
    "chest_pain": ["chest pain", "chest hurts", "tight chest", "chest tightness"],
    "shortness_of_breath": [
        "shortness of breath", "short of breath", "breathless", "difficulty breathing",
        "can't breathe", "cannot breathe", "trouble breathing",
    ],
    "dizziness": ["dizzy", "dizziness", "lightheaded", "light-headed"],
    "skin_rash": ["rash", "skin rash"],
    "joint_pain": ["joint pain", "joints hurt", "achy joints"],
    "muscle_pain": ["muscle pain", "muscle ache", "sore muscles"],
    "chills": ["chills", "shivering"],
    "sweating": ["sweating", "night sweats", "sweaty"],
    "loss_of_appetite": ["loss of appetite", "no appetite", "not hungry", "lost appetite"],
    "weight_loss": ["weight loss", "losing weight", "lost weight"],
    "abdominal_pain": ["abdominal pain", "stomach pain", "stomach ache", "belly pain", "tummy ache"],
    "sensitivity_to_light": ["sensitive to light", "light sensitivity", "photophobia"],
    "frequent_urination": ["frequent urination", "urinating a lot", "peeing a lot"],
    "excessive_thirst": ["excessive thirst", "very thirsty", "always thirsty"],
    "wheezing": ["wheezing", "wheeze"],
    "bloating": ["bloating", "bloated"],
    "stiffness": ["stiffness", "stiff"],
    "swelling": ["swelling", "swollen"],
}

# (required symptoms, free-text patterns, reason). A rule fires when all required symptoms are
# present, or any text pattern matches.
RED_FLAG_RULES: list[tuple[set[str], list[str], str]] = [
    ({"chest_pain", "shortness_of_breath"}, [], "Chest pain together with breathing difficulty"),
    (set(), [r"\bcrushing chest\b", r"\bpain (in|down) (my )?(left )?arm\b"], "Possible heart attack signs"),
    (set(), [r"\bcan'?t breathe\b", r"\bcannot breathe\b", r"\bblue lips\b"], "Severe breathing trouble"),
    (set(), [r"\bfaint(ed|ing)\b", r"\bunconscious\b", r"\bpassed out\b"], "Loss of consciousness"),
    (set(), [r"\bface droop", r"\bslurred speech\b", r"\bsudden weakness\b", r"\bone side\b.*\bnumb"],
     "Possible stroke signs"),
    (set(), [r"\bseizure\b", r"\bconvuls"], "Seizure"),
    (set(), [r"\bvomiting blood\b", r"\bblood in (my )?(stool|vomit)\b", r"\bcoughing (up )?blood\b"],
     "Bleeding symptoms"),
    (set(), [r"\bsuicid", r"\bkill myself\b", r"\bself[- ]harm\b"],
     "Thoughts of self-harm (please contact a crisis line or emergency services now)"),
]


def extract_symptoms(text: str, valid: list[str]) -> list[str]:
    """Map free text to known symptom names (offline, deterministic)."""
    lowered = text.lower().replace("_", " ")
    found: list[str] = []
    for symptom, phrases in SYMPTOM_SYNONYMS.items():
        if symptom not in valid:
            continue
        if any(re.search(rf"\b{re.escape(p)}\b", lowered) for p in phrases):
            found.append(symptom)
    # Also accept raw symptom names like "sore throat".
    for symptom in valid:
        if symptom not in found and re.search(rf"\b{re.escape(symptom.replace('_', ' '))}\b", lowered):
            found.append(symptom)
    return found


def check_red_flags(symptoms: list[str], text: str = "") -> list[str]:
    """Return human-readable reasons when emergency rules fire."""
    present = set(symptoms)
    lowered = text.lower()
    reasons: list[str] = []
    for required, patterns, reason in RED_FLAG_RULES:
        by_symptoms = bool(required) and required <= present
        by_text = any(re.search(p, lowered) for p in patterns)
        if by_symptoms or by_text:
            reasons.append(reason)
    return reasons


@dataclass
class LLMConfig:
    base_url: str
    model: str
    api_key: str = ""
    timeout: float = 45.0

    @classmethod
    def from_env(cls) -> "LLMConfig | None":
        provider = os.environ.get("LLM_PROVIDER", "").strip().lower()
        preset = PROVIDER_PRESETS.get(provider, {})
        base_url = os.environ.get("LLM_BASE_URL") or preset.get("base_url", "")
        model = os.environ.get("LLM_MODEL") or preset.get("model", "")
        api_key = os.environ.get("LLM_API_KEY", "")
        if not base_url or not model:
            return None
        if provider != "ollama" and not api_key and "localhost" not in base_url:
            return None  # hosted providers need a key; fall back to offline mode
        return cls(base_url=base_url.rstrip("/"), model=model, api_key=api_key)


def http_chat(config: LLMConfig, messages: list[dict], tools: list[dict]) -> dict:
    """Call an OpenAI-compatible /chat/completions endpoint and return the assistant message."""
    import requests  # imported lazily so offline mode needs no network stack

    headers = {"Content-Type": "application/json"}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"
    payload = {"model": config.model, "messages": messages, "tools": tools, "temperature": 0.2}
    resp = requests.post(f"{config.base_url}/chat/completions", json=payload, headers=headers,
                         timeout=config.timeout)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]


TOOLS: list[dict] = [
    {"type": "function", "function": {
        "name": "list_symptoms", "description": "List the symptom names the model understands.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "check_red_flags",
        "description": "Check symptoms and the user's words for emergency warning signs. Always call first.",
        "parameters": {"type": "object", "properties": {
            "symptoms": {"type": "array", "items": {"type": "string"}},
            "text": {"type": "string", "description": "The user's own words"}},
            "required": ["symptoms"]}}},
    {"type": "function", "function": {
        "name": "predict_conditions",
        "description": "Rank the most likely conditions for a set of symptom names (from list_symptoms).",
        "parameters": {"type": "object", "properties": {
            "symptoms": {"type": "array", "items": {"type": "string"}}},
            "required": ["symptoms"]}}},
    {"type": "function", "function": {
        "name": "explain_prediction",
        "description": "Explain which symptoms drove the top prediction.",
        "parameters": {"type": "object", "properties": {
            "symptoms": {"type": "array", "items": {"type": "string"}}},
            "required": ["symptoms"]}}},
]

SYSTEM_PROMPT = (
    "You are a careful symptom-triage assistant. You are NOT a doctor and never give a diagnosis. "
    "Workflow: 1) extract the user's symptoms and map them to names from list_symptoms; "
    "2) ALWAYS call check_red_flags first; if any flag fires, tell the user to seek emergency care "
    "and stop; 3) call predict_conditions; optionally explain_prediction; 4) if fewer than 2 symptoms "
    "are known, ask one short follow-up question instead of predicting. Present the top conditions as "
    "possibilities with the tool's probabilities, suggest sensible next steps (rest, fluids, when to "
    "see a clinician), and never invent probabilities. Keep replies under 150 words. "
    "End every reply with the disclaimer: " + DISCLAIMER
)


@dataclass
class AgentResult:
    reply: str
    symptoms: list[str] = field(default_factory=list)
    top_conditions: list[dict] = field(default_factory=list)
    red_flags: list[str] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
    mode: str = "offline"

    def to_dict(self) -> dict:
        return {"reply": self.reply, "symptoms": self.symptoms, "top_conditions": self.top_conditions,
                "red_flags": self.red_flags, "trace": self.trace, "mode": self.mode,
                "disclaimer": DISCLAIMER}


class TriageAgent:
    """Tool-calling triage agent with a deterministic offline fallback."""

    MAX_MESSAGES = 20
    MAX_CHARS = 2000

    def __init__(self, predictor: Any, llm_config: LLMConfig | None = None,
                 chat_fn: Callable[[LLMConfig, list[dict], list[dict]], dict] = http_chat,
                 max_steps: int = 6):
        self.predictor = predictor
        self.llm_config = llm_config if llm_config is not None else LLMConfig.from_env()
        self.chat_fn = chat_fn
        self.max_steps = max_steps

    # ---- tools -------------------------------------------------------------------------
    def _valid(self) -> list[str]:
        return list(self.predictor.symptom_columns)

    def _clean(self, symptoms: Any) -> list[str]:
        valid = set(self._valid())
        return [s for s in dict.fromkeys(symptoms or []) if s in valid]

    def run_tool(self, name: str, args: dict) -> Any:
        if name == "list_symptoms":
            return self._valid()
        if name == "check_red_flags":
            return {"red_flags": check_red_flags(self._clean(args.get("symptoms")), str(args.get("text", "")))}
        if name == "predict_conditions":
            symptoms = self._clean(args.get("symptoms"))
            if not symptoms:
                return {"error": "No valid symptoms. Use names from list_symptoms."}
            return {"symptoms": symptoms, "top_conditions": self.predictor.predict_top_k(symptoms, k=3)}
        if name == "explain_prediction":
            symptoms = self._clean(args.get("symptoms"))
            return {"explanation": (self.predictor.get_explanation(symptoms) or [])[:5]}
        return {"error": f"Unknown tool {name}"}

    # ---- public API --------------------------------------------------------------------
    def chat(self, messages: list[dict]) -> AgentResult:
        messages = self._sanitize(messages)
        user_text = " ".join(m["content"] for m in messages if m["role"] == "user")
        symptoms = extract_symptoms(user_text, self._valid())
        flags = check_red_flags(symptoms, user_text)
        if flags:  # deterministic safety override, no LLM involved
            return AgentResult(reply=f"{EMERGENCY_MESSAGE}\n\nReason: {'; '.join(flags)}.\n\n{DISCLAIMER}",
                               symptoms=symptoms, red_flags=flags, mode="safety")
        if self.llm_config:
            try:
                return self._run_llm(messages, symptoms)
            except Exception as exc:  # network error, bad key, model without tool support...
                result = self._run_offline(symptoms)
                result.trace.append({"llm_error": f"{type(exc).__name__}: {exc}"[:200]})
                return result
        return self._run_offline(symptoms)

    # ---- implementations ---------------------------------------------------------------
    def _sanitize(self, messages: list[dict]) -> list[dict]:
        clean = []
        for m in (messages or [])[-self.MAX_MESSAGES:]:
            role, content = m.get("role"), m.get("content")
            if role in ("user", "assistant") and isinstance(content, str) and content.strip():
                clean.append({"role": role, "content": content[: self.MAX_CHARS]})
        if not clean or clean[-1]["role"] != "user":
            raise ValueError("messages must end with a user message")
        return clean

    def _run_llm(self, messages: list[dict], fallback_symptoms: list[str]) -> AgentResult:
        convo = [{"role": "system", "content": SYSTEM_PROMPT}] + messages
        result = AgentResult(reply="", symptoms=fallback_symptoms, mode=f"llm:{self.llm_config.model}")
        for _ in range(self.max_steps):
            msg = self.chat_fn(self.llm_config, convo, TOOLS)
            calls = msg.get("tool_calls") or []
            if not calls:
                reply = (msg.get("content") or "").strip()
                if not reply:
                    raise RuntimeError("empty model reply")
                if DISCLAIMER not in reply:
                    reply += f"\n\n{DISCLAIMER}"
                result.reply = reply
                return result
            convo.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
            for call in calls:
                fn = call["function"]
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                output = self.run_tool(fn["name"], args)
                result.trace.append({"tool": fn["name"], "args": args})
                if fn["name"] == "predict_conditions" and "top_conditions" in output:
                    result.symptoms = output["symptoms"]
                    result.top_conditions = output["top_conditions"]
                if fn["name"] == "check_red_flags" and output["red_flags"]:
                    result.red_flags = output["red_flags"]
                    result.reply = f"{EMERGENCY_MESSAGE}\n\nReason: {'; '.join(output['red_flags'])}.\n\n{DISCLAIMER}"
                    return result
                convo.append({"role": "tool", "tool_call_id": call.get("id", fn["name"]),
                              "content": json.dumps(output)})
        raise RuntimeError("agent did not finish within max_steps")

    def _run_offline(self, symptoms: list[str]) -> AgentResult:
        result = AgentResult(reply="", symptoms=symptoms, mode="offline")
        result.trace.append({"tool": "extract_symptoms", "result": symptoms})
        if len(symptoms) < 2:
            known = ", ".join(s.replace("_", " ") for s in symptoms) or "none yet"
            result.reply = (f"I understood these symptoms: {known}. Could you tell me a few more "
                            f"(for example fever, cough, headache, nausea, fatigue)?\n\n{DISCLAIMER}")
            return result
        top = self.predictor.predict_top_k(symptoms, k=3)
        result.top_conditions = top
        result.trace.append({"tool": "predict_conditions", "result": top})
        lines = [f"- {c['disease']} ({c['probability']:.0%})" for c in top]
        result.reply = ("Based on " + ", ".join(s.replace("_", " ") for s in symptoms)
                        + ", the most likely possibilities are:\n" + "\n".join(lines)
                        + "\n\nRest, drink fluids and see a clinician if symptoms persist or worsen."
                        + f"\n\n{DISCLAIMER}")
        return result
