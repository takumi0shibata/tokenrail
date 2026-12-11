from __future__ import annotations

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import httpx
from openai import OpenAI
from pydantic import BaseModel

from tokenrail import BatchExecutor, RailClient, batch_items_from_queries


class Answer(BaseModel):
    answer: str


def _sdk_client(requests: list[dict]) -> OpenAI:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        return httpx.Response(
            200,
            json={
                "id": "resp_test",
                "object": "response",
                "created_at": 0,
                "status": "completed",
                "model": body["model"],
                "output": [],
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
                "usage": {
                    "input_tokens": 1_500,
                    "input_tokens_details": {"cached_tokens": 500, "cache_write_tokens": 700},
                    "output_tokens": 3,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": 1_503,
                },
            },
        )

    return OpenAI(
        api_key="sk-test",
        base_url="https://example.test/v1",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def _input(question: str) -> list[dict]:
    return [
        {
            "role": "developer",
            "content": [
                {
                    "type": "input_text",
                    "text": "Shared reference material",
                    "prompt_cache_breakpoint": {"mode": "explicit"},
                }
            ],
        },
        {"role": "user", "content": question},
    ]


class PromptCachePassthroughTests(unittest.TestCase):
    def test_final_request_settings_are_validated_before_sending(self):
        cases = [
            {"model": "gpt-6-luna", "reasoning_effort": "none", "reasoning": {"effort": "high"}},
            {"model": "gpt-6-astra", "extra_body": {"temperature": 1.0}},
            {"model": "gpt-6-astra", "extra_body": {"top_p": 0.5}},
            {"model": "gpt-6-luna", "reasoning": {"effort": "high"}, "extra_body": {"temperature": 1.0}},
            {"model": "gpt-6-luna", "extra_body": {"reasoning": {"effort": "invalid"}}},
            {"model": "gpt-4.1", "reasoning": {"effort": "high"}},
            {"model": "gpt-6-astra", "extra_body": {"reasoning": {"effort": "none"}}},
        ]
        requests: list[dict] = []
        with _sdk_client(requests) as sdk:
            client = RailClient.openai(client=sdk)
            for method in ("create", "parse"):
                for case in cases:
                    with self.subTest(method=method, case=case):
                        requests.clear()
                        kwargs = copy.deepcopy(case)
                        if method == "parse":
                            kwargs["text_format"] = Answer
                        with self.assertRaises(ValueError):
                            getattr(client.responses, method)(input="hello", **kwargs)
                        self.assertEqual(requests, [])

    def test_create_rejects_conflicting_native_text_before_sending(self):
        requests: list[dict] = []
        with _sdk_client(requests) as sdk:
            client = RailClient.openai(client=sdk)
            cases = [
                {"verbosity": "low", "text": {"verbosity": "high"}},
                {"response_format": {"type": "json_object"}, "text": {"format": {"type": "text"}}},
            ]
            for case in cases:
                with self.subTest(case=case):
                    with self.assertRaises(ValueError):
                        client.responses.create(model="gpt-6-luna", input="hello", **case)
                    self.assertEqual(requests, [])

    def test_native_text_extends_convenience_settings_without_mutating_inputs(self):
        requests: list[dict] = []
        text = {"format": {"type": "json_object"}}
        with _sdk_client(requests) as sdk:
            client = RailClient.openai(client=sdk)
            client.responses.create(model="gpt-6-luna", input="hello", verbosity="low", text=text)
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0]["text"], {"verbosity": "low", "format": {"type": "json_object"}})
        self.assertEqual(text, {"format": {"type": "json_object"}})

    def test_native_reasoning_and_extra_body_sampling_preserve_valid_settings(self):
        cases = [
            {"reasoning": {"effort": "none"}, "temperature": 0.5},
            {"extra_body": {"reasoning": {"effort": "none"}, "temperature": 0.5}},
            {"reasoning_effort": "none", "reasoning": {"effort": "none", "summary": "auto"},
             "extra_body": {"temperature": 0.5}},
        ]
        requests: list[dict] = []
        with _sdk_client(requests) as sdk:
            client = RailClient.openai(client=sdk)
            for method in ("create", "parse"):
                for case in cases:
                    with self.subTest(method=method, case=case):
                        kwargs = copy.deepcopy(case)
                        if method == "parse":
                            kwargs["text_format"] = Answer
                        original = copy.deepcopy(kwargs)
                        getattr(client.responses, method)(model="gpt-6-luna", input="hello", **kwargs)
                        self.assertEqual(kwargs, original)
                        self.assertEqual(requests[-1]["reasoning"]["effort"], "none")
                        self.assertEqual(requests[-1]["temperature"], 0.5)
                        if "summary" in case.get("reasoning", {}):
                            self.assertEqual(requests[-1]["reasoning"]["summary"], "auto")
            self.assertEqual(len(requests), 6)

    def test_create_and_parse_preserve_standard_cache_settings_on_the_wire(self):
        cases = [
            {"model": "gpt-6.1-sol", "input": "One-off prompt", "instructions": "Top-level instructions"},
            {"model": "gpt-6.1-sol", "input": "One-off prompt", "prompt_cache_options": {"mode": "explicit"}},
            {
                "model": "gpt-6.1-sol",
                "input": _input("Question"),
                "prompt_cache_key": "customer-1",
                "prompt_cache_options": {
                    "mode": "explicit",
                    "ttl": "30m",
                    "prewarm": False,
                    "comparison_response_id": "resp_previous",
                },
                "previous_response_id": "resp_previous",
            },
            {
                "model": "gpt-5.4",
                "input": "Earlier model",
                "prompt_cache_key": "existing-key",
                "prompt_cache_retention": "24h",
            },
        ]
        requests: list[dict] = []
        with _sdk_client(requests) as sdk:
            client = RailClient.openai(client=sdk)
            for method in ("create", "parse"):
                for case in cases:
                    with self.subTest(method=method, case=case):
                        kwargs = copy.deepcopy(case)
                        if method == "parse":
                            kwargs["text_format"] = Answer
                        original = copy.deepcopy(kwargs)
                        response = getattr(client.responses, method)(**kwargs)
                        body = requests[-1]
                        self.assertEqual(body["input"], case["input"])
                        for field in (
                            "instructions",
                            "prompt_cache_options",
                            "prompt_cache_key",
                            "prompt_cache_retention",
                        ):
                            if field in case:
                                self.assertEqual(body[field], case[field])
                            else:
                                self.assertNotIn(field, body)
                        if "previous_response_id" in case:
                            self.assertEqual(body["previous_response_id"], case["previous_response_id"])
                        self.assertEqual(kwargs, original)
                        self.assertEqual(response.usage.cached_tokens, 500)
                        self.assertEqual(response.usage.cache_write_tokens, 700)
        self.assertEqual(len(requests), 8)

    def test_batch_preserves_inputs_and_keys_without_prewarming_or_per_key_throttling(self):
        requests: list[dict] = []
        output = io.StringIO()
        options = {"mode": "explicit"}
        items = batch_items_from_queries(
            {str(index): _input(f"Question {index}") for index in range(20)},
            model="gpt-6.1-sol",
            prompt_cache_key="existing-key",
            prompt_cache_options=options,
        )
        original = copy.deepcopy(items)
        with _sdk_client(requests) as sdk, tempfile.TemporaryDirectory() as directory:
            result_file = Path(directory) / "results.jsonl"
            result_file.write_text('{"id":"0"}\n', encoding="utf-8")
            executor = BatchExecutor(
                client=RailClient.openai(client=sdk),
                max_workers=1,
                max_rpm=120,
                output_path=result_file,
            )
            now = [0.0]

            def sleep(seconds: float) -> None:
                now[0] += seconds

            executor._time_fn = lambda: now[0]
            executor._sleep_fn = sleep
            with redirect_stdout(output):
                stats = executor.run(items)
            records = [json.loads(line) for line in result_file.read_text(encoding="utf-8").splitlines()]

        self.assertEqual(items, original)
        self.assertEqual(now[0], 0.0)
        self.assertEqual(len(requests), 19)
        for body, item in zip(requests, items[1:], strict=True):
            self.assertEqual(body["input"], item.request_kwargs["input"])
            self.assertEqual(body["prompt_cache_key"], "existing-key")
            self.assertEqual(body["prompt_cache_options"], options)
        self.assertEqual(stats.skipped_requests, 1)
        self.assertEqual(stats.success_requests, 19)
        self.assertEqual(stats.cached_tokens, 19 * 500)
        self.assertEqual(stats.cache_write_tokens, 19 * 700)
        self.assertEqual(stats.by_model["gpt-6.1-sol"].cache_write_tokens, 19 * 700)
        self.assertAlmostEqual(stats.nominal_usd, 19 * 0.00243)
        self.assertEqual(stats.to_dict()["cache_write_tokens"], 19 * 700)
        self.assertEqual(records[1]["usage"]["cache_write_tokens"], 700)
        self.assertIn("Prompt cache: 9.5k read / 13.3k written", output.getvalue())


if __name__ == "__main__":
    unittest.main()


class RawResponseTests(unittest.TestCase):
    def test_create_and_parse_keep_the_api_body_unchanged(self):
        schema = {"type": "json_schema", "name": "Answer", "strict": True,
                  "schema": {"type": "object", "properties": {"answer": {"type": "string"}},
                             "required": ["answer"], "additionalProperties": False}}
        body = {
            "id": "resp_test", "object": "response", "created_at": 1792679939, "status": "completed",
            "model": "gpt-6-luna", "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
            "text": {"format": schema},
            "output": [{"id": "msg", "type": "message", "role": "assistant", "status": "completed",
                        "content": [{"type": "output_text", "text": '{"answer":"Paris"}', "annotations": []}]}],
            "usage": {"input_tokens": 10, "input_tokens_details": {"cached_tokens": 0}, "output_tokens": 5,
                      "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 15},
        }
        transport = httpx.MockTransport(lambda request: httpx.Response(200, json=body))
        with OpenAI(api_key="sk-test", max_retries=0, http_client=httpx.Client(transport=transport)) as sdk:
            client = RailClient.openai(client=sdk)
            created = client.responses.create(model="gpt-6-luna", input="Capital of France?", response_format=schema)
            parsed = client.responses.parse(model="gpt-6-luna", input="Capital of France?", text_format=Answer)
        self.assertEqual(created.raw_response, body)
        self.assertEqual(parsed.raw_response, body)
        self.assertEqual(created.output_text, '{"answer":"Paris"}')
