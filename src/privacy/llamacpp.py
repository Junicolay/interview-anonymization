"""
Run paraphrasing through a local llama.cpp server.
Input and output formats match the original Gemma pipeline.
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import requests
from tqdm import tqdm

from src.content.anonymization_io import load_jsonl
from src.privacy.reference import script


def run_model(
    model_id: str,
    prompts: list[dict[str, Any]],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    base_url: str,
    *,
    on_response=None,
) -> list[dict[str, Any]]:

    outputs = []

    with requests.Session() as session:
        # Check that the inference server is available
        health = session.get(f"{base_url}/health", timeout=10)
        health.raise_for_status()

        for row in tqdm(prompts, desc="Paraphrasing"):
            custom_id = row.get("custom_id", "")
            # Upstream make_batch_row already emits role/content messages.
            messages = row["body"]["messages"]
            start = time.perf_counter()

            try:
                response = session.post(
                    f"{base_url}/v1/chat/completions",
                    json={
                        "model": model_id,
                        "messages": messages,
                        "max_tokens": max_new_tokens,
                        "temperature": temperature,
                        "top_p": top_p,
                        "stream": False,
                        "chat_template_kwargs": {
                            "enable_thinking": False,
                        },
                    },
                    timeout=300,
                )

                response.raise_for_status()
                body = response.json()

                content = body["choices"][0]["message"]["content"]
                finish_reason = body["choices"][0]["finish_reason"]

                if not isinstance(content, str) or not content.strip():
                    raise ValueError("Empty generated content")

                if finish_reason == "length":
                    print(f"Warning: truncated response {custom_id}")

                outputs.append(
                    {
                        "custom_id": custom_id,
                        "response": {
                            "status_code": 200,
                            "body": body,
                        },
                        "inference_time": time.perf_counter() - start,
                    }
                )

            except Exception as exc:
                outputs.append(
                    {
                        "custom_id": custom_id,
                        "response": {
                            "status_code": 500,
                            "error": {"message": str(exc)},
                        },
                    }
                )

            if on_response is not None:
                on_response(outputs[-1])

    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local llama.cpp paraphrasing.")

    parser.add_argument("--prompts", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
    )

    args = parser.parse_args()

    prompts = load_jsonl(args.prompts)

    responses = run_model(
        model_id=args.model_id,
        prompts=prompts,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        base_url=args.base_url.rstrip("/"),
    )

    script("generate_paraphrase_prompts").write_jsonl(args.output, responses)

    print(f"Wrote {len(responses)} responses -> {args.output}")


if __name__ == "__main__":
    main()
