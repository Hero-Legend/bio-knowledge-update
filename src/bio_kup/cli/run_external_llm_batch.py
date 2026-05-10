from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


SYSTEM_PROMPT_RELATION_ONLY = (
    "You are an expert biomedical relation extraction assistant. "
    "Your task is to determine the most appropriate relation label between two biomedical entities mentioned in a document. "
    "Use only the provided document content. Do not invent information. "
    "If the document does not support a specific directed relation beyond general association, choose the most appropriate conservative label from the allowed label set. "
    "Return only valid JSON."
)


SYSTEM_PROMPT_JOINT = (
    "You are an expert biomedical information extraction assistant. "
    "For a candidate entity pair in a biomedical document, identify "
    "(1) the relation label, "
    "(2) the supporting evidence sentence ids, and "
    "(3) whether the relation is background knowledge or a novel finding in the document. "
    "Use only the provided text. Do not invent evidence. "
    "If multiple sentences support the relation, include all relevant sentence ids. "
    "If the document mainly states previously known information, choose background. "
    "If the document presents the relation as a finding of the current study, choose novel. "
    "Return only valid JSON."
)


PROVIDER_PRESETS = {
    "deepseek": {
        "base_url": "https://api.deepseek.com/chat/completions",
        "model": "deepseek-chat",
        "env_key": "DEEPSEEK_API_KEY",
    },
    "qwen": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
        "model": "qwen3-max",
        "env_key": "QWEN_API_KEY",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run external OpenAI-compatible LLMs on exported Paper 1 inputs.")
    parser.add_argument("--provider", required=True, choices=sorted(PROVIDER_PRESETS))
    parser.add_argument("--input", required=True, help="Input JSONL exported by export_llm_examples.py")
    parser.add_argument("--output", required=True, help="Output prediction JSONL path")
    parser.add_argument("--phase", required=True, choices=["relation_only", "joint_task"])
    parser.add_argument(
        "--prompt-mode",
        default="zero_shot",
        choices=["zero_shot", "few_shot", "cot", "few_shot_cot"],
        help="Prompting mode for the external LLM baseline.",
    )
    parser.add_argument("--model", help="Optional explicit model override")
    parser.add_argument("--api-key-env", help="Optional env var name override for API key")
    parser.add_argument("--few-shot-file", help="Optional JSONL file containing demonstration examples with gold labels.")
    parser.add_argument("--few-shot-count", type=int, default=3, help="Number of demonstrations to prepend.")
    parser.add_argument("--max-examples", type=int, help="Optional maximum number of examples to process")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    parser.add_argument("--retry-count", type=int, default=2)
    parser.add_argument("--resume", action="store_true", help="Skip already completed pair_ids in output")
    parser.add_argument("--raw-output-log", help="Optional JSONL file for raw model responses")
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def completed_keys(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    done = set()
    for row in load_jsonl(path):
        document_id = str(row.get("document_id", "")).strip()
        pair_id = str(row.get("pair_id", "")).strip()
        if document_id and pair_id:
            done.add((document_id, pair_id))
    return done


def sentence_block(sentences: list[dict[str, Any]]) -> str:
    lines = []
    for item in sentences:
        lines.append(f"{item['sentence_id']}: {item['text']}")
    return "\n".join(lines)


def build_relation_task_block(record: dict[str, Any]) -> str:
    return (
        f"Document ID: {record['document_id']}\n"
        f"Pair ID: {record['pair_id']}\n"
        f"Head entity: {record['head_text']} ({record['head_type']})\n"
        f"Tail entity: {record['tail_text']} ({record['tail_type']})\n\n"
        "Allowed relation labels:\n"
        f"{record['relation_label_set']}\n\n"
        "Document:\n"
        f"{record['document_text']}"
    )


def build_joint_task_block(record: dict[str, Any]) -> str:
    return (
        f"Document ID: {record['document_id']}\n"
        f"Pair ID: {record['pair_id']}\n"
        f"Head entity: {record['head_text']} ({record['head_type']})\n"
        f"Tail entity: {record['tail_text']} ({record['tail_type']})\n\n"
        "Allowed relation labels:\n"
        f"{record['relation_label_set']}\n\n"
        "Allowed novelty labels:\n"
        f"{record['novelty_label_set']}\n\n"
        "Sentence list:\n"
        f"{sentence_block(record['sentences'])}"
    )


def demonstration_json(record: dict[str, Any], phase: str) -> str:
    if phase == "relation_only":
        return json.dumps(
            {
                "document_id": record["document_id"],
                "pair_id": record["pair_id"],
                "pred_relation": record["gold_relation"],
            },
            ensure_ascii=False,
            indent=2,
        )
    return json.dumps(
        {
            "document_id": record["document_id"],
            "pair_id": record["pair_id"],
            "pred_relation": record["gold_relation"],
            "pred_evidence_sentence_ids": record["gold_evidence_sentence_ids"],
            "pred_novelty": record["gold_novelty"],
        },
        ensure_ascii=False,
        indent=2,
    )


def format_demonstration(record: dict[str, Any], phase: str, index: int) -> str:
    required = ["gold_relation"] if phase == "relation_only" else ["gold_relation", "gold_evidence_sentence_ids", "gold_novelty"]
    missing = [key for key in required if key not in record]
    if missing:
        raise ValueError(f"Few-shot record {record.get('pair_id', '<unknown>')} is missing keys: {missing}")
    task_block = build_relation_task_block(record) if phase == "relation_only" else build_joint_task_block(record)
    return f"Example {index}\nInput:\n{task_block}\n\nOutput:\n{demonstration_json(record, phase)}"


def load_few_shot_examples(path: Path | None, count: int, phase: str) -> list[dict[str, Any]]:
    if path is None or count <= 0:
        return []
    rows = load_jsonl(path)
    filtered = [row for row in rows if row.get("phase") == phase or "phase" not in row]
    return filtered[:count]


def build_user_prompt(
    record: dict[str, Any],
    phase: str,
    prompt_mode: str,
    few_shot_examples: list[dict[str, Any]],
) -> str:
    task_block = build_relation_task_block(record) if phase == "relation_only" else build_joint_task_block(record)
    if phase == "relation_only":
        instructions = (
            "Instructions:\n"
            "1. Read the full document carefully.\n"
            "2. Predict exactly one relation label from the allowed list.\n"
        )
        output_schema = (
            "{\n"
            '  "document_id": "...",\n'
            '  "pair_id": "...",\n'
            '  "pred_relation": "..."\n'
            "}"
        )
    else:
        instructions = (
            "Instructions:\n"
            "1. Predict exactly one relation label from the allowed list.\n"
            "2. Output the sentence ids that directly support the predicted relation.\n"
            "3. Predict whether the relation is background or novel.\n"
        )
        output_schema = (
            "{\n"
            '  "document_id": "...",\n'
            '  "pair_id": "...",\n'
            '  "pred_relation": "...",\n'
            '  "pred_evidence_sentence_ids": [0, 2],\n'
            '  "pred_novelty": "background"\n'
            "}"
        )

    reasoning_instruction = ""
    if prompt_mode in {"cot", "few_shot_cot"}:
        reasoning_instruction = (
            "4. Reason step by step internally about the biomedical semantics, evidence support, and novelty status before producing the final answer.\n"
        )
    no_explanations = "5. Do not output explanations. Return JSON only.\n" if reasoning_instruction else "3. Do not output explanations. Return JSON only.\n"

    few_shot_block = ""
    if prompt_mode in {"few_shot", "few_shot_cot"} and few_shot_examples:
        demonstrations = "\n\n".join(
            format_demonstration(example, phase, idx + 1) for idx, example in enumerate(few_shot_examples)
        )
        few_shot_block = f"Here are labeled examples to imitate.\n\n{demonstrations}\n\n"

    return (
        "Analyze the following biomedical document and entity pair.\n\n"
        f"{few_shot_block}"
        f"Input:\n{task_block}\n\n"
        f"{instructions}"
        f"{reasoning_instruction}"
        f"{no_explanations}"
        "Return JSON in the following format:\n\n"
        f"{output_schema}"
    )


def extract_json_block(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        first_brace = stripped.find("{")
        last_brace = stripped.rfind("}")
        if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
            return stripped[first_brace : last_brace + 1]
    first_brace = stripped.find("{")
    last_brace = stripped.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        return stripped[first_brace : last_brace + 1]
    return stripped


def normalize_prediction(parsed: dict[str, Any], record: dict[str, Any], phase: str) -> dict[str, Any]:
    output = {
        "document_id": str(parsed.get("document_id", record["document_id"])).strip(),
        "pair_id": str(parsed.get("pair_id", record["pair_id"])).strip(),
        "pred_relation": str(parsed.get("pred_relation", "")).strip(),
    }
    if phase == "joint_task":
        evidence = parsed.get("pred_evidence_sentence_ids", [])
        if not isinstance(evidence, list):
            raise ValueError("pred_evidence_sentence_ids must be a list")
        output["pred_evidence_sentence_ids"] = [int(item) for item in evidence]
        output["pred_novelty"] = str(parsed.get("pred_novelty", "")).strip()
    return output


def invoke_chat_completion(
    url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
        "response_format": {"type": "json_object"},
    }
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        body = response.read().decode("utf-8")
    return json.loads(body)


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def append_jsonl(handle, row: dict[str, Any]) -> None:
    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    handle.flush()


def main() -> None:
    args = parse_args()
    preset = PROVIDER_PRESETS[args.provider]
    model = args.model or preset["model"]
    env_key = args.api_key_env or preset["env_key"]
    api_key = os.environ.get(env_key)
    if not api_key:
        raise SystemExit(f"Missing API key in environment variable: {env_key}")

    input_rows = load_jsonl(Path(args.input))
    few_shot_examples = load_few_shot_examples(
        Path(args.few_shot_file) if args.few_shot_file else None,
        args.few_shot_count,
        args.phase,
    )
    done = completed_keys(Path(args.output)) if args.resume else set()

    output_path = Path(args.output)
    ensure_parent(output_path)
    raw_output_path = Path(args.raw_output_log) if args.raw_output_log else None
    if raw_output_path is not None:
        ensure_parent(raw_output_path)

    processed = 0
    with output_path.open("a", encoding="utf-8") as output_handle:
        raw_handle_cm = raw_output_path.open("a", encoding="utf-8") if raw_output_path is not None else None
        try:
            for record in input_rows:
                key = (str(record["document_id"]), str(record["pair_id"]))
                if key in done:
                    continue
                if args.max_examples is not None and processed >= args.max_examples:
                    break

                system_prompt = SYSTEM_PROMPT_RELATION_ONLY if args.phase == "relation_only" else SYSTEM_PROMPT_JOINT
                user_prompt = build_user_prompt(
                    record=record,
                    phase=args.phase,
                    prompt_mode=args.prompt_mode,
                    few_shot_examples=few_shot_examples,
                )

                last_error: str | None = None
                for attempt in range(args.retry_count + 1):
                    try:
                        start_time = time.perf_counter()
                        response = invoke_chat_completion(
                            url=preset["base_url"],
                            api_key=api_key,
                            model=model,
                            system_prompt=system_prompt,
                            user_prompt=user_prompt,
                            temperature=args.temperature,
                            max_tokens=args.max_tokens,
                        )
                        latency_seconds = time.perf_counter() - start_time
                        content = response["choices"][0]["message"]["content"]
                        finish_reason = response["choices"][0].get("finish_reason")
                        usage = response.get("usage")
                        parsed = json.loads(extract_json_block(content))
                        normalized = normalize_prediction(parsed, record, args.phase)
                        normalized["provider"] = args.provider
                        normalized["model"] = model
                        normalized["prompt_mode"] = args.prompt_mode
                        normalized["latency_seconds"] = round(latency_seconds, 6)
                        if finish_reason is not None:
                            normalized["finish_reason"] = finish_reason
                        if usage is not None:
                            normalized["usage"] = usage
                        append_jsonl(output_handle, normalized)
                        if raw_handle_cm is not None:
                            append_jsonl(
                                raw_handle_cm,
                                {
                                    "document_id": record["document_id"],
                                    "pair_id": record["pair_id"],
                                    "provider": args.provider,
                                    "model": model,
                                    "prompt_mode": args.prompt_mode,
                                    "latency_seconds": round(latency_seconds, 6),
                                    "finish_reason": finish_reason,
                                    "usage": usage,
                                    "raw_response": content,
                                },
                            )
                        processed += 1
                        if args.sleep_seconds:
                            time.sleep(args.sleep_seconds)
                        break
                    except (json.JSONDecodeError, KeyError, ValueError, urllib.error.URLError, urllib.error.HTTPError) as exc:
                        last_error = str(exc)
                        if attempt >= args.retry_count:
                            error_row = {
                                "document_id": record["document_id"],
                                "pair_id": record["pair_id"],
                                "pred_relation": "",
                                "notes": f"ERROR: {last_error}",
                            }
                            if args.phase == "joint_task":
                                error_row["pred_evidence_sentence_ids"] = []
                                error_row["pred_novelty"] = ""
                            append_jsonl(output_handle, error_row)
                            if raw_handle_cm is not None:
                                append_jsonl(
                                    raw_handle_cm,
                                    {
                                        "document_id": record["document_id"],
                                        "pair_id": record["pair_id"],
                                        "provider": args.provider,
                                        "model": model,
                                        "raw_response": "",
                                        "error": last_error,
                                    },
                                )
                            processed += 1
                        else:
                            time.sleep(max(args.sleep_seconds, 1.0))
        finally:
            if raw_handle_cm is not None:
                raw_handle_cm.close()

    print(
        json.dumps(
            {
                "provider": args.provider,
                "model": model,
                "phase": args.phase,
                "prompt_mode": args.prompt_mode,
                "processed_examples": processed,
                "output_path": str(output_path.resolve()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
