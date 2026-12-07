"""Run extraction and explanation through the SDK with an in-process HTTP transport."""

import json

import httpx2
from openai import OpenAI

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
        assert all(set(r) == {"ts", "task", "model", "latency_s", "usage"} for r in records)
        for private in (
            "sentinel-private",
            "Demo Contact",
            "Demo draft",
            "Anna Smirnova",
            "test-key",
        ):
            assert private not in trace.read_text() + caplog.text
