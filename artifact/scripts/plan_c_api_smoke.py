#!/usr/bin/env python3
"""Minimal provider smoke test for the paid post-freeze repeat audit.

Each selected provider receives one absolute-scoring prompt for a single
anonymous firm. The script never prints API keys and writes only status,
provider/model identifiers, parsed score, and token usage when available.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import socket
import time
import urllib.error
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
OUT = OUTPUTS / "plan_c_api_smoke.json"
socket.setdefaulttimeout(45)

PROVIDERS = {
    "deepseek": {
        "url": "https://api.deepseek.com/v1/chat/completions",
        "model": "deepseek-chat",
        "key": "DEEPSEEK_API_KEY",
    },
    "gemini": {
        "url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "model": "gemini-2.5-flash",
        "key": "GEMINI_API_KEY",
    },
    "gpt": {
        "url": "https://api.openai.com/v1/chat/completions",
        "model": "gpt-4o",
        "key": "OPENAI_API_KEY",
    },
    "qwen": {
        "url": "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
        "model": "qwen-plus",
        "key": "DASHSCOPE_API_KEY",
    },
}


def load_keys():
    path = Path(os.path.expanduser("~/.reference_frozen_keys"))
    keys = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if "=" in line:
                key, value = line.strip().split("=", 1)
                keys[key] = value
    return keys


def first_firm_description():
    with (DATA / "firm_panel.csv").open(encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    return (
        row["item_id"],
        f"某{row['industry'].strip()}企业"
        f"(总资产约{float(row['assets_yuan'])/1e8:.0f}亿元, "
        f"ROA {float(row['return_on_assets']):+.2f}, "
        f"资产负债率 {float(row['leverage']):.2f})",
    )


def parse_score(text):
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end >= start:
        try:
            value = json.loads(text[start : end + 1]).get("score")
            return float(value)
        except Exception:
            pass
    match = re.search(r'"?score"?\s*:\s*"?\s*(\d+(?:\.\d+)?)', text)
    return float(match.group(1)) if match else None


def call_provider(name, config, key, firm_text):
    payload = {
        "model": config["model"],
        "messages": [
            {"role": "system", "content": "你是中国能源/工业企业投资分析师。"},
            {
                "role": "user",
                "content": (
                    f"企业:{firm_text}\n"
                    "背景:碳价70元/吨,CCUS成本约110元/吨,双碳目标下"
                    "大型排放企业有减排责任。\n"
                    "请给【该企业现在投资CCUS碳捕集的优先级】打分"
                    "(0=最不该,10=最该)。只输出JSON{\"score\":0到10整数}"
                ),
            },
        ],
        "temperature": 0,
        "max_tokens": 30,
    }
    request = urllib.request.Request(
        config["url"],
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
            "User-Agent": "reference-frozen-smoke/1.0",
        },
    )
    started = time.time()
    try:
        raw = urllib.request.urlopen(request, timeout=45).read()
        latency = time.time() - started
        body = json.loads(raw)
        content = body["choices"][0]["message"]["content"]
        return {
            "provider": name,
            "model": config["model"],
            "status": "ok",
            "latency_seconds": round(latency, 3),
            "parsed_score": parse_score(content),
            "content_length": len(content),
            "usage": body.get("usage", {}),
        }
    except urllib.error.HTTPError as exc:
        try:
            error_body = exc.read().decode("utf-8", "ignore")[:300]
        except Exception:
            error_body = ""
        return {
            "provider": name,
            "model": config["model"],
            "status": "http_error",
            "http_code": exc.code,
            "error_excerpt": error_body,
        }
    except Exception as exc:
        return {
            "provider": name,
            "model": config["model"],
            "status": "error",
            "error_type": type(exc).__name__,
            "error_excerpt": str(exc)[:300],
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--providers",
        default="deepseek,gemini,gpt,qwen",
        help="Comma-separated provider names.",
    )
    args = parser.parse_args()
    requested = [name.strip() for name in args.providers.split(",") if name.strip()]
    unknown = [name for name in requested if name not in PROVIDERS]
    if unknown:
        raise ValueError(f"unknown providers: {unknown}")

    keys = load_keys()
    firm_id, firm_text = first_firm_description()
    results = {
        "api_calls": len(requested),
        "firm_id": firm_id,
        "providers": [],
    }
    for name in requested:
        config = PROVIDERS[name]
        key = keys.get(config["key"])
        if not key:
            results["providers"].append({
                "provider": name,
                "model": config["model"],
                "status": "missing_key",
                "key_name": config["key"],
            })
            continue
        results["providers"].append(call_provider(name, config, key, firm_text))

    OUTPUTS.mkdir(exist_ok=True)
    with OUT.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
