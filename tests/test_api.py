from fastapi.testclient import TestClient


def test_index_serves_html_and_docs_exist(trained):
    client = TestClient(trained.app)
    assert "text/html" in client.get("/").headers["content-type"]
    assert client.get("/openapi.json").status_code == 200
    assert "/predict" in client.get("/openapi.json").json()["paths"]


def test_predict_endpoint(trained):
    client = TestClient(trained.app)
    resp = client.post("/predict", json={"symptoms": ["fever", "cough", "chills", "fatigue"]})
    body = resp.json()
    assert resp.status_code == 200 and body["success"] and 0 < body["confidence"] <= 1
    assert isinstance(body["treatments"], list)


def test_predict_validation_errors(trained):
    client = TestClient(trained.app)
    assert client.post("/predict", json={"symptoms": []}).status_code == 400
    assert client.post("/predict", json={"symptoms": "fever"}).status_code == 422


def test_stats_without_database(trained):
    assert TestClient(trained.app).get("/stats").status_code == 503
