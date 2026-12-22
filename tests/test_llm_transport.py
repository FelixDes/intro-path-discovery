"""Run extraction and explanation through the SDK with an in-process HTTP transport."""

import errno
import json
from pathlib import Path

import httpx2
from openai import OpenAI
from pydantic import BaseModel

from intropath.config import Settings
from intropath.enrich.profile_extract import extract_profile
from intropath.explain import describe_path, explain_path
from intropath.llm import client
from intropath.service import parse_profiles


def test_mock_http_extract_retry_explain_and_private_trace(
    monkeypatch, tmp_path, sample_network, caplog
):
    answers = iter(
        [
            "invalid JSON sentinel-private",
            '{"name":"Demo Contact","positions":[{"org":"Example","start":"2022-03"}]}',
            '{"summary":"Demo summary","intro_request":"Demo draft"}',
        ]
    )
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                "id": "test",
                "object": "chat.completion",
                "created": 0,
                "model": "offline-test",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": next(answers)},
                    }
                ],
            },
        )

    with httpx2.Client(transport=httpx2.MockTransport(respond)) as http:
        monkeypatch.setattr(client, "OpenAI", lambda **kwargs: OpenAI(http_client=http, **kwargs))
        trace = tmp_path / "trace.jsonl"
        llm = client.LLMClient(
            Settings(
                llm_base_url="https://test.invalid/v1",
                llm_api_key="test-key",
                llm_model="offline-test",
                llm_trace_file=trace,
            )
        )
        profile = extract_profile(llm, "Demo Contact at Example since March 2022", "demo")
        assert (
            parse_profiles(profile.model_dump_json())[0].positions[0].start.isoformat()
            == "2022-03-01"
        )
        path = sample_network.paths_to_company("Acme", k=1)[0]
        labels = sample_network.labels("Acme")
        explanation = explain_path(llm, path, labels)
        assert explanation.intro_request == "Demo draft"
        assert requests[-1]["messages"][1]["content"] == describe_path(path, labels)
        assert requests[1]["messages"][-2]["content"] == "invalid JSON sentinel-private"
        records = [json.loads(line) for line in trace.read_text().splitlines()]
        assert len(records) == 3
        assert all(
            set(r) == {"ts", "task", "model", "status", "attempt", "latency_s", "usage"}
            for r in records
        )
        assert [r["attempt"] for r in records] == [1, 2, 1]
        assert [r["status"] for r in records] == ["validation_error", "ok", "ok"]
        for private in (
            "sentinel-private",
            "Demo Contact",
            "Demo draft",
            "Anna Smirnova",
            "test-key",
        ):
            assert private not in trace.read_text() + caplog.text


def test_empty_trace_file_env_disables_file_trace():
    for value in ("", "   ", "none", "OFF", "false"):
        assert Settings(llm_trace_file=value).llm_trace_file is None


def test_trace_write_oserror_does_not_fail_llm_call(monkeypatch, tmp_path, caplog):
    class _Reply(BaseModel):
        value: str

    def respond(_request):
        return httpx2.Response(
            200,
            json={
                "id": "test",
                "object": "chat.completion",
                "created": 0,
                "model": "offline-test",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": '{"value":"ok"}'},
                    }
                ],
            },
        )

    def fail_open(self, *args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(Path, "open", fail_open)
    with httpx2.Client(transport=httpx2.MockTransport(respond)) as http:
        monkeypatch.setattr(client, "OpenAI", lambda **kwargs: OpenAI(http_client=http, **kwargs))
        llm = client.LLMClient(
            Settings(
                llm_base_url="https://test.invalid/v1",
                llm_api_key="test-key",
                llm_model="offline-test",
                llm_trace_file=tmp_path / "trace.jsonl",
            )
        )
        res = llm.structured("sys", "user", _Reply, task="resolve_orgs")
        assert res.value == "ok"
        assert "llm trace write failed" in caplog.text


def test_llm_errors_and_empty_choices_raise_llm_error(monkeypatch, tmp_path):
    import pytest
    from openai import APIConnectionError

    class _Reply(BaseModel):
        value: str

    trace = tmp_path / "trace.jsonl"
    answers = iter(["bad", "still-bad"])

    def bad_json(_request):
        return httpx2.Response(
            200,
            json={
                "id": "t",
                "object": "chat.completion",
                "created": 0,
                "model": "offline",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": next(answers)},
                    }
                ],
            },
        )

    with httpx2.Client(transport=httpx2.MockTransport(bad_json)) as http:
        monkeypatch.setattr(client, "OpenAI", lambda **kwargs: OpenAI(http_client=http, **kwargs))
        llm = client.LLMClient(
            Settings(
                llm_base_url="https://test.invalid/v1",
                llm_api_key="k",
                llm_model="offline",
                llm_trace_file=trace,
            )
        )
        with pytest.raises(client.LLMError):
            llm.structured("s", "u", _Reply, task="t_bad_json")

    def empty_choices(_request):
        return httpx2.Response(
            200,
            json={
                "id": "t",
                "object": "chat.completion",
                "created": 0,
                "model": "offline",
                "choices": [],
            },
        )

    with httpx2.Client(transport=httpx2.MockTransport(empty_choices)) as http:
        monkeypatch.setattr(client, "OpenAI", lambda **kwargs: OpenAI(http_client=http, **kwargs))
        llm = client.LLMClient(
            Settings(
                llm_base_url="https://test.invalid/v1",
                llm_api_key="k",
                llm_model="offline",
                llm_trace_file=trace,
            )
        )
        with pytest.raises(client.LLMError, match="пустой"):
            llm.structured("s", "u", _Reply, task="t_empty")

    def conn_err(request):
        raise APIConnectionError(request=request)

    with httpx2.Client(transport=httpx2.MockTransport(conn_err)) as http:
        monkeypatch.setattr(client, "OpenAI", lambda **kwargs: OpenAI(http_client=http, **kwargs))
        llm = client.LLMClient(
            Settings(
                llm_base_url="https://test.invalid/v1",
                llm_api_key="k",
                llm_model="offline",
                llm_trace_file=trace,
            )
        )
        with pytest.raises(client.LLMError):
            llm.structured("s", "u", _Reply, task="t_conn")

    records = [json.loads(line) for line in trace.read_text().splitlines()]
    assert [r["status"] for r in records] == [
        "validation_error",
        "validation_error",
        "error",
        "error",
    ]
