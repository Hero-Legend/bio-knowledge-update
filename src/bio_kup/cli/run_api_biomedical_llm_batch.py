from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from bio_kup.cli.run_local_biomedical_llm_batch import (
    SYSTEM_PROMPT_JOINT,
    SYSTEM_PROMPT_RELATION_ONLY,
    build_user_prompt,
    completed_keys,
    fallback_parse_prediction,
    load_few_shot_examples,
    load_jsonl,
    merge_missing_prediction_fields,
    normalize_prediction,
    parse_json_like_text,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run OpenAI-compatible API LLM baselines on exported BioKUP inputs.")
    parser.add_argument("--api-base", required=True)
    parser.add_argument("--api-key-env", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--phase", required=True, choices=["relation_only", "joint_task"])
    parser.add_argument("--prompt-mode", default="zero_shot", choices=["zero_shot", "few_shot", "cot", "few_shot_cot"])
    parser.add_argument("--few-shot-file")
    parser.add_argument("--few-shot-count", type=int, default=3)
    parser.add_argument("--max-examples", type=int)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    parser.add_argument("--extra-body-json", default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--raw-output-log")
    return parser.parse_args()


def write_jsonl_row(handle: Any, row: dict[str, Any]) -> None:
    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    handle.flush()


def post_json(url: str, api_key: str, payload: dict[str, Any]) -> dict[str, Any]:
    request = urllib.request.Request(url, method="POST")
    request.add_header("Authorization", f"Bearer {api_key}")
    request.add_header("Content-Type", "application/json")
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    with urllib.request.urlopen(request, body, timeout=120) as response:
        return json.loads(response.read().decode("utf-8"))


def flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
        return "\n".join(parts)
    return ""


def extract_message(response_payload: dict[str, Any]) -> dict[str, Any]:
    try:
        message = response_payload["choices"][0]["message"]
        return message if isinstance(message, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def extract_text(response_payload: dict[str, Any]) -> str:
    message = extract_message(response_payload)
    reasoning = flatten_content(message.get("reasoning_content", ""))
    content = flatten_content(message.get("content", ""))
    if reasoning and content:
        return f"{reasoning}\n{content}"
    return reasoning or content


def build_payload(
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float,
    extra_body: dict[str, Any],
) -> dict[str, Any]:
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    payload.update(extra_body)
    return payload


def request_with_error_capture(url: str, api_key: str, payload: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    try:
        return post_json(url, api_key, payload), None
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        return {"error": {"status": exc.code, "body": raw}}, f"http_{exc.code}: {raw[:500]}"
    except Exception as exc:  # noqa: BLE001
        return {"error": {"status": "client_exception", "body": str(exc)}}, str(exc)


def main() -> None:
    args = parse_args()
    api_key = os.environ.get(args.api_key_env, "")
    if not api_key:
        raise SystemExit(f"Missing API key env: {args.api_key_env}")

    input_path = Path(args.input)
    output_path = Path(args.output)
    raw_output_path = Path(args.raw_output_log) if args.raw_output_log else None
    records = load_jsonl(input_path)
    if args.max_examples is not None:
        records = records[: args.max_examples]

    done = completed_keys(output_path) if args.resume else set()
    records = [row for row in records if (str(row["document_id"]).strip(), str(row["pair_id"]).strip()) not in done]
    if not records:
        print("No pending examples to process.")
        return

    few_shot_examples = load_few_shot_examples(
        Path(args.few_shot_file) if args.few_shot_file else None,
        args.few_shot_count,
        args.phase,
    )
    extra_body = json.loads(args.extra_body_json) if args.extra_body_json else {}
    system_prompt = SYSTEM_PROMPT_RELATION_ONLY if args.phase == "relation_only" else SYSTEM_PROMPT_JOINT
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_mode = "a" if args.resume else "w"
    output_mode = "a" if args.resume else "w"
    if raw_output_path is not None:
        raw_output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open(output_mode, encoding="utf-8") as output_handle:
        raw_handle_context = raw_output_path.open(raw_mode, encoding="utf-8") if raw_output_path is not None else None
        try:
            for idx, record in enumerate(records, start=1):
                user_prompt = build_user_prompt(record, args.phase, args.prompt_mode, few_shot_examples)
                payload = build_payload(
                    model_name=args.model_name,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    extra_body=extra_body,
                )
                started = time.perf_counter()
                response_payload, request_error = request_with_error_capture(args.api_base, api_key, payload)
                elapsed = time.perf_counter() - started
                text = extract_text(response_payload)

                parse_error = request_error
                try:
                    parsed_payload = parse_json_like_text(text)
                except Exception as exc:  # noqa: BLE001
                    parse_error = parse_error or str(exc)
                    parsed_payload = fallback_parse_prediction(text, record, args.phase)
                else:
                    parsed_payload = merge_missing_prediction_fields(
                        parsed_payload,
                        fallback_parse_prediction(text, record, args.phase),
                        args.phase,
                    )

                normalized = normalize_prediction(parsed_payload, record, args.phase, args.model_name, args.prompt_mode)
                normalized["provider"] = "openai_compatible_api"
                normalized["latency_seconds"] = round(elapsed, 6)
                if parse_error:
                    normalized["parse_error"] = parse_error
                write_jsonl_row(output_handle, normalized)
                if raw_handle_context is not None:
                    write_jsonl_row(
                        raw_handle_context,
                        {
                            "document_id": record["document_id"],
                            "pair_id": record["pair_id"],
                            "provider": "openai_compatible_api",
                            "model_name": args.model_name,
                            "prompt_mode": args.prompt_mode,
                            "latency_seconds": round(elapsed, 6),
                            "prompt": user_prompt,
                            "raw_text": text,
                            "raw_response": response_payload,
                            "parse_error": parse_error,
                        },
                    )
                if idx == 1 or idx % 10 == 0 or idx == len(records):
                    print(
                        json.dumps(
                            {
                                "progress": f"{idx}/{len(records)}",
                                "document_id": record["document_id"],
                                "pair_id": record["pair_id"],
                                "parse_error": bool(parse_error),
                                "latency_seconds": round(elapsed, 3),
                            }
                        ),
                        flush=True,
                    )
                if args.sleep_seconds > 0 and idx < len(records):
                    time.sleep(args.sleep_seconds)
        finally:
            if raw_handle_context is not None:
                raw_handle_context.close()


if __name__ == "__main__":
    main()
