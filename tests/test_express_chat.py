"""The chat path: a reply written by a host while the head reads it, and the server around it."""

from __future__ import annotations

import http.client
import json
import threading

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from bitmap_face.express import cache, chat, demo
from bitmap_face.express.head import FaceHead, HeadConfig
from bitmap_face.express.host import HFHost

TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


@pytest.fixture(scope="module")
def host(tmp_path_factory) -> HFHost:
    """A random two-layer Qwen2 that writes bytes, so emoji and half characters turn up."""
    alphabet = sorted(tokenizers.pre_tokenizers.ByteLevel.alphabet())
    tok = tokenizers.Tokenizer(
        tokenizers.models.BPE({c: i for i, c in enumerate(alphabet)}, merges=[])
    )
    tok.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = tokenizers.decoders.ByteLevel()
    fast = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tok,
        eos_token="<|im_end|>",
        additional_special_tokens=["<|im_start|>"],
        chat_template=TEMPLATE,
    )
    torch.manual_seed(0)
    model = transformers.Qwen2ForCausalLM(
        transformers.Qwen2Config(
            vocab_size=len(fast),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            bos_token_id=None,
            eos_token_id=None,
        )
    )
    path = tmp_path_factory.mktemp("chat-qwen2")
    model.save_pretrained(path)
    return HFHost(str(path), local_files_only=True, device="cpu", tokenizer=fast)


def _chat(host: HFHost, reduce: tuple[int, int] | None = None) -> chat.Chat:
    torch.manual_seed(0)
    width = reduce[0] if reduce else 32
    head = FaceHead(HeadConfig(hidden_size=width, n_layers_in=2, width=32, proj=16)).eval()
    return chat.Chat(host, head, {"host": host.name, "layers": [1, 2], "reduce": reduce})


def test_generated_states_are_the_ones_forward_gives_the_same_tokens(host: HFHost) -> None:
    prompt = host.chat_ids([{"role": "user", "content": "hello"}])
    found = list(host.generate(prompt, [0, 1, 2], max_new_tokens=12, seed=1))
    ids = [t for t, _ in found]
    assert len(ids) == 12
    whole, _ = host.forward([[*prompt, *ids]], [0, 1, 2])
    streamed = torch.stack([s for _, s in found])
    assert torch.allclose(streamed, whole[0, len(prompt) :], atol=1e-5)
    again = [t for t, _ in host.generate(prompt, [1], max_new_tokens=12, seed=1)]
    assert again == ids


def test_generation_stops_at_the_end_of_the_turn_without_yielding_it(host: HFHost) -> None:
    prompt = host.chat_ids([{"role": "user", "content": "hello"}])
    first, second = [t for t, _ in host.generate(prompt, [1], max_new_tokens=2, temperature=0)]
    config = host.model.generation_config
    config.eos_token_id = [second]
    try:
        got = [t for t, _ in host.generate(prompt, [1], max_new_tokens=9, temperature=0)]
    finally:
        config.eos_token_id = None
    assert got == ([] if first == second else [first])


@pytest.mark.parametrize("reduce", [None, (8, 0)])
def test_a_chat_track_matches_reading_the_reply_afterwards(host: HFHost, reduce) -> None:
    c = _chat(host, reduce)
    result = c.track("hi", max_new_tokens=10, seed=3)
    assert result["prompt"] == "hi" and len(result["frames"]) == len(result["tokens"]) == 10
    prompt = host.chat_ids(
        [{"role": "system", "content": chat.SYSTEM}, {"role": "user", "content": "hi"}]
    )
    ids = [t for t, _ in host.generate(prompt, [1], max_new_tokens=10, seed=3)]
    states, _ = cache.host_states(host, [[*prompt, *ids]], [1, 2], reduce)
    stream = demo.FaceStream(c.head)
    for frame, row in zip(result["frames"], states[0, len(prompt) :]):
        assert demo.next_frame(stream, row)[0]["knobs"] == pytest.approx(frame["knobs"], abs=2e-4)


@pytest.mark.parametrize(
    "text",
    ["Do you have a face?", "Can you SMILE for me?", "You look sad", "why did you just blink"],
)
def test_talk_about_the_face_gets_the_prompt_that_knows_it(text: str) -> None:
    user = lambda t: {"role": "user", "content": t}
    said = {"role": "assistant", "content": "My face is smiling!"}
    assert chat.system_for([user(text)]) == chat.FACE_SYSTEM
    assert chat.system_for([user(text), said, user("Are you sure?")]) == chat.FACE_SYSTEM
    # It wears off, and what the model said itself does not count.
    later = [user(text), said, user("ok"), said, user("What's the capital of Peru?")]
    assert chat.system_for(later) == chat.SYSTEM


@pytest.mark.parametrize(
    "text",
    ["I finally got the job!", "Look up Peru", "Who are you?", "I hit a surface", "facebook"],
)
def test_other_talk_keeps_the_plain_prompt(text: str) -> None:
    assert chat.system_for([{"role": "user", "content": text}]) == chat.SYSTEM


def test_a_reply_is_written_under_the_prompt_its_messages_call_for(host, monkeypatch) -> None:
    seen: list = []
    monkeypatch.setattr(host, "chat_ids", lambda messages: seen.append(messages) or [1])
    monkeypatch.setattr(host, "generate", lambda *a, **k: iter([]))
    for text in ("hi", "nice face"):
        list(_chat(host).write([{"role": "user", "content": text}]))
    assert [m[0]["content"] for m in seen] == [chat.SYSTEM, chat.FACE_SYSTEM]


def test_pieces_wait_for_whole_characters(host: HFHost, monkeypatch) -> None:
    text = "ok 🙂 é!"
    ids = host.tokenizer(text, add_special_tokens=False)["input_ids"]
    states = torch.zeros(2, 32)
    monkeypatch.setattr(host, "generate", lambda *a, **k: iter([(i, states) for i in ids]))
    pieces = [p for p, _ in _chat(host).reply([{"role": "user", "content": "x"}])]
    assert len(pieces) == len(ids) and "".join(pieces) == text
    assert pieces[3:7] == ["", "", "", "🙂"]
    # The browser slices in UTF-16 units.
    track = _chat(host).track("x")
    units = text.encode("utf-16-le")
    cut = [units[2 * t["start"] : 2 * t["end"]].decode("utf-16-le") for t in track["tokens"]]
    assert cut == pieces


def test_a_head_is_not_given_another_hosts_states(host: HFHost) -> None:
    with pytest.raises(ValueError, match="reads"):
        chat.Chat(host, _chat(host).head, {"host": "hf:other", "layers": [1, 2]})


@pytest.fixture
def served(monkeypatch):
    """The server around a stand-in reply; `post(body)` -> (status, parsed lines)."""
    seen: list = []

    def reply(messages):
        seen.append(messages)
        if messages[-1]["content"] == "break":
            raise RuntimeError("no model")
        yield "hé", {"knobs": [0.0]}
        yield "llo", {"knobs": [1.0]}

    s = chat.server(reply, port=0)
    monkeypatch.setattr(s, "handle_error", lambda *a: None)  # the deliberate failure below
    threading.Thread(target=s.serve_forever, daemon=True).start()

    def request(method, path, body=None, kind="application/json"):
        c = http.client.HTTPConnection("127.0.0.1", s.server_address[1], timeout=10)
        c.request(method, path, body, {"Content-Type": kind} if body else {})
        r = c.getresponse()
        return r.status, r.read()

    yield request, seen
    s.shutdown()
    s.server_close()


def test_the_server_streams_a_reply_and_reports_failure(served) -> None:
    request, seen = served
    ask = lambda text: json.dumps({"messages": [{"role": "user", "content": text}]})
    status, body = request("POST", "/api/chat", ask("hi"))
    lines = [json.loads(line) for line in body.splitlines()]
    assert status == 200 and seen == [[{"role": "user", "content": "hi"}]]
    assert [e.get("text") for e in lines] == ["hé", "llo", None]
    assert lines[-1]["done"] and lines[-1]["tokens"] == 2
    status, body = request("POST", "/api/chat", ask("break"))
    assert "no model" in json.loads(body)["error"]
    assert request("POST", "/api/chat", ask("again"))[0] == 200  # and it is free again


def test_the_server_refuses_what_is_not_a_conversation(served) -> None:
    request, seen = served
    for bad in (
        "nope",
        "[]",
        '{"messages": []}',
        '{"messages": [{"role": "system", "content": "x"}]}',
    ):
        assert request("POST", "/api/chat", bad)[0] == 400
    good = json.dumps({"messages": [{"role": "user", "content": "x"}]})
    assert request("POST", "/api/chat", good, kind="text/plain")[0] == 415
    assert request("POST", "/api/other", good)[0] == 404
    assert seen == []


def test_the_server_serves_the_page_and_the_decoder_and_nothing_else(served) -> None:
    request, _ = served
    assert b"face32 chat" in request("GET", "/face32/chat.html")[1]
    assert request("GET", "/data/face32/decoder.json")[0] == 200
    for path in ("/pyproject.toml", "/../pyproject.toml", "/data/face32/../../pyproject.toml"):
        assert request("GET", path)[0] == 404


def test_a_reply_that_runs_out_of_room_says_so() -> None:
    def reply(messages):
        yield from [("a", {}), ("b", {})]

    assert list(chat.events(reply, []))[-1].get("cut") is None
    assert list(chat.events(reply, [], 3))[-1]["cut"] is False
    assert list(chat.events(reply, [], 2))[-1]["cut"] is True
