"""Local Chat Completions client and explicitly enabled live provider smoke checks."""

import argparse
import os
import re

import httpx


def smoke(client: httpx.Client, provider: str, model: str) -> None:
    """Use only a synthetic prompt. Print status and counts without provider content."""
    prompt = "Reply with OK."
    if provider == "gemini":
        path = f"/v1beta/models/{model}:generateContent"
        body = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"maxOutputTokens": 32},
        }
        expected = "candidates"
    else:
        path = "/v1/messages" if provider == "anthropic" else "/v1/chat/completions"
        expected = "content" if provider == "anthropic" else "choices"
        limit = "max_tokens" if provider == "anthropic" else "max_completion_tokens"
        body = {"model": model, "messages": [{"role": "user", "content": prompt}], limit: 32}
    response = client.post(path, json=body)
    if response.status_code != 200 or not response.json().get(expected):
        raise SystemExit(f"Smoke check failed (HTTP {response.status_code})")
    print(f"{provider} HTTP 200, calls={response.headers['x-contextflux-calls']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        choices=["openai", "anthropic", "gemini"],
        help="Allow a potentially billable call via the configured local gateway",
    )
    parser.add_argument("--model", help="Operator-registered model for --live")
    args = parser.parse_args()
    if bool(args.live) != bool(args.model) or not re.fullmatch(
        r"[a-zA-Z0-9][a-zA-Z0-9._:-]{0,127}", args.model or "mock-chat"
    ):
        parser.error("Specify --live and a valid --model together")
    with httpx.Client(
        base_url="http://127.0.0.1:8000",
        headers={"authorization": "Bearer " + os.environ["GATEWAY_TOKEN"]},
        timeout=65,
        trust_env=False,
        follow_redirects=False,
    ) as client:
        smoke(client, args.live or "openai", args.model or "mock-chat")


if __name__ == "__main__":
    main()
