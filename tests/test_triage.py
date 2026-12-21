import json

from fastapi.testclient import TestClient

from triage_agent import (DISCLAIMER, LLMConfig, TriageAgent, check_red_flags,
                          extract_symptoms)


def test_extract_symptoms_maps_plain_language(trained):
    valid = trained.predictor.symptom_columns
    found = extract_symptoms("I have a high temperature, my head hurts and I'm coughing", valid)
    assert {"fever", "headache", "cough"} <= set(found)


def test_red_flags_by_symptom_combo_and_text():
    assert check_red_flags(["chest_pain", "shortness_of_breath"])
    assert check_red_flags([], "I think I am having a seizure")
    assert not check_red_flags(["fever", "cough"], "mild cold")


def test_predict_top_k_sorted_and_normalised(trained):
    top = trained.predictor.predict_top_k(["fever", "cough", "sore_throat", "runny_nose"], k=3)
    assert len(top) == 3
    assert top[0]["probability"] >= top[1]["probability"] >= top[2]["probability"]
    assert top[0]["disease"] in {"Common Cold", "Influenza"}


def test_offline_agent_predicts(trained):
    agent = TriageAgent(trained.predictor, llm_config=None)
    result = agent.chat([{"role": "user", "content": "fever, cough, sore throat and a runny nose"}])
    assert result.mode == "offline" and result.top_conditions
    assert DISCLAIMER in result.reply


def test_offline_agent_asks_for_more_when_vague(trained):
    agent = TriageAgent(trained.predictor, llm_config=None)
    result = agent.chat([{"role": "user", "content": "I have a headache"}])
    assert not result.top_conditions and "more" in result.reply.lower()


def test_emergency_overrides_everything(trained):
    def boom(*_):
        raise AssertionError("LLM must not be called for emergencies")

    agent = TriageAgent(trained.predictor, LLMConfig("http://x", "m", "k"), chat_fn=boom)
    result = agent.chat([{"role": "user", "content": "I have chest pain and I can't breathe"}])
    assert result.mode == "safety" and result.red_flags
    assert "emergency" in result.reply.lower()


def test_llm_tool_loop_with_scripted_model(trained):
    script = iter([
        {"content": "", "tool_calls": [{"id": "1", "function": {
            "name": "predict_conditions",
            "arguments": json.dumps({"symptoms": ["fever", "cough", "chills", "fatigue"]})}}]},
        {"content": "Possibly influenza."},
    ])
    agent = TriageAgent(trained.predictor, LLMConfig("http://x", "test-model", "k"),
                        chat_fn=lambda *_: next(script))
    result = agent.chat([{"role": "user", "content": "feverish, coughing, chills and tired"}])
    assert result.mode == "llm:test-model"
    assert result.top_conditions and DISCLAIMER in result.reply
    assert [t["tool"] for t in result.trace] == ["predict_conditions"]


def test_llm_failure_falls_back_to_offline(trained):
    def broken(*_):
        raise RuntimeError("rate limited")

    agent = TriageAgent(trained.predictor, LLMConfig("http://x", "m", "k"), chat_fn=broken)
    result = agent.chat([{"role": "user", "content": "fever, cough, sore throat"}])
    assert result.mode == "offline" and result.top_conditions
    assert any("llm_error" in t for t in result.trace)


def test_llm_config_needs_key_for_hosted_providers(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    assert LLMConfig.from_env() is None
    monkeypatch.setenv("LLM_API_KEY", "k")
    assert LLMConfig.from_env().base_url.startswith("https://api.groq.com")
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.delenv("LLM_API_KEY")
    assert LLMConfig.from_env().base_url.startswith("http://localhost")


def test_fastapi_agent_endpoint(trained):
    client = TestClient(trained.app)
    ok = client.post("/agent/chat", json={"messages": [
        {"role": "user", "content": "fever, cough, sore throat, runny nose"}]})
    assert ok.status_code == 200 and ok.json()["top_conditions"]
    bad = client.post("/agent/chat", json={"messages": []})
    assert bad.status_code == 400
    assert client.get("/agent/status").json()["mode"] == "offline"


def test_saved_model_roundtrip_restores_explainer(trained, tmp_path):
    path = tmp_path / "m.pkl"
    trained.predictor.save_model(str(path))
    fresh = trained.DiseasePredictor()
    fresh.load_model(str(path))
    assert fresh.explainer is not None
    assert fresh.predict_disease(["fever", "cough"])[0]
