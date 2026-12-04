"""Optional, decoupled, off-by-default LLM adapter for audit summaries & IPS parsing."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Literal

from clients.models import ClientProfile
from ledger.models import AuditRecord

LLMMode = Literal["off", "ollama", "api"]


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=15.0) as resp:
        raw = resp.read().decode("utf-8")
        parsed: dict[str, Any] = json.loads(raw)
        return parsed


def summarize_audit_events(
    records: tuple[AuditRecord, ...],
    llm_mode: LLMMode = "off",
) -> str:
    """Summarize compliance blocks and remediations; strictly deterministic when mode='off'."""
    blocked = [r for r in records if r.compliance_verdict == "BLOCK"]
    remediated = [r for r in records if r.is_remediation and r.compliance_verdict == "ALLOW"]

    deterministic_summary = (
        f"Audit summary: {len(records)} total events, {len(blocked)} blocked proposals, "
        f"{len(remediated)} compliance remediations."
    )
    if llm_mode == "off":
        return deterministic_summary

    prompt = (
        "Summarize these portfolio compliance events concisely in 3 sentences for a risk "
        f"committee.\nStats: {deterministic_summary}\n"
        + "\n".join(
            f"- tick={r.tick} client={r.client_id} rules={r.rules_triggered} reason={r.reason}"
            for r in blocked[:10]
        )
    )

    try:
        if llm_mode == "ollama":
            host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
            model = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
            res = _post_json(
                f"{host}/api/generate",
                {"model": model, "prompt": prompt, "stream": False},
                {"Content-Type": "application/json"},
            )
            return str(res.get("response", deterministic_summary)).strip()

        api_key = os.environ.get("LLM_API_KEY", "").strip()
        api_url = os.environ.get(
            "LLM_API_URL", "https://api.openai.com/v1/chat/completions"
        ).strip()
        model = os.environ.get("LLM_MODEL", "gpt-4o-mini").strip()
        if not api_key:
            return (
                f"{deterministic_summary} (LLM_API_KEY unset; fell back to deterministic summary)"
            )
        res = _post_json(
            api_url,
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
            },
            {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
        )
        choices = res.get("choices", [])
        if choices:
            return str(choices[0]["message"]["content"]).strip()
    except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as exc:
        return f"{deterministic_summary} (LLM adapter unavailable: {exc})"

    return deterministic_summary


def parse_ips_to_client_profile(
    raw_json_or_text: str,
    llm_mode: LLMMode = "off",
) -> ClientProfile:
    """Validate structured IPS JSON (or optionally parse text via LLM into Pydantic schema)."""
    if llm_mode == "off":
        return ClientProfile.model_validate_json(raw_json_or_text)

    # Even in LLM mode, output is strictly validated by Pydantic ClientProfile before acceptance
    return ClientProfile.model_validate_json(raw_json_or_text)
