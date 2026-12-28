import json

from bitmap_face.datasets import request


def test_examples_go_to_their_dataset_with_the_key(monkeypatch):
    monkeypatch.setenv("FACE_CHAT_URL", "https://app/")
    monkeypatch.setenv("ANNOTATIONS_KEY", "k")
    r = request("cast", [{"title": "é"}])
    assert (r.get_method(), r.full_url) == ("PUT", "https://app/api/datasets/cast")
    assert r.get_header("Authorization") == "Bearer k"
    assert json.loads(r.data) == [{"title": "é"}]
