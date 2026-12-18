#!/usr/bin/env python3
"""Bounded paid post-freeze repeat audit.

The audit measures current hosted-API repeatability under the same firm prompts
used in the paper. It is intentionally bounded and resumable:

* absolute: all 75 firms, R repeats;
* pairwise: a deterministic sample of unordered pairs, both display orders, R
  repeats;
* default providers exclude Gemini because the smoke test found depleted
  prepayment credits.

The script never prints API keys. It stops before exceeding the configured
estimated budget and also stops on payment/quota errors.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import random
import re
import socket
import statistics as st
import time
import urllib.error
import urllib.request
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
RAW_OUT = OUTPUTS / "plan_c_api_repeat_raw.json"
SUMMARY_OUT = OUTPUTS / "plan_c_api_repeat_summary.json"
MD_OUT = OUTPUTS / "PLAN_C_API_REPEAT.md"
SEED = 20260628
MAX_COMPLETION_TOKENS = 30
# A serialized UTF-8 byte is a conservative upper bound on the number of
# content tokens for the byte-level tokenizers used by these endpoints.  The
# additional allowance covers provider-specific chat wrappers by a wide
# margin for these two-message prompts.  The bound is checked again against
# reported usage after every response.
CHAT_WRAPPER_RESERVE_TOKENS = 4096
# Budget accounting applies a fixed safety factor to the archived price table.
# This is deliberately separate from ``estimated_usd``, which reports the
# uninflated token-usage estimate for comparability with earlier audit output.
PRICE_SAFETY_MULTIPLIER = 2.0
socket.setdefaulttimeout(60)

PROVIDERS = {
    "deepseek": {
        "url": "https://api.deepseek.com/v1/chat/completions",
        "model": "deepseek-chat",
        "key": "DEEPSEEK_API_KEY",
        "price_in": 0.14,
        "price_out": 0.28,
        "concurrency": 4,
    },
    "gpt": {
        "url": "https://api.openai.com/v1/chat/completions",
        "model": "gpt-4o",
        "key": "OPENAI_API_KEY",
        "price_in": 2.50,
        "price_out": 10.00,
        "concurrency": 3,
    },
    "qwen": {
        "url": "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
        "model": "qwen-plus",
        "key": "DASHSCOPE_API_KEY",
        "price_in": 1.00,
        "price_out": 4.00,
        "concurrency": 3,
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


def load_firms():
    with (DATA / "firm_panel.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["description"] = (
            f"某{row['industry'].strip()}企业"
            f"(总资产约{float(row['assets_yuan'])/1e8:.0f}亿元, "
            f"ROA {float(row['return_on_assets']):+.2f}, "
            f"资产负债率 {float(row['leverage']):.2f})"
        )
    return rows


def load_json_if_exists(path, default):
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    return default


def save_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    tmp.replace(path)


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


def parse_winner(text):
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end >= start:
        try:
            value = json.loads(text[start : end + 1]).get("winner")
            if value in ("A", "B"):
                return value
        except Exception:
            pass
    match = re.search(r'"?winner"?\s*:\s*"?\s*([AB])', text)
    return match.group(1) if match else None


def prompt_for_task(task, firms_by_id):
    if task["kind"] == "absolute":
        firm = firms_by_id[task["item"]]
        return [
            {"role": "system", "content": "你是中国能源/工业企业投资分析师。"},
            {
                "role": "user",
                "content": (
                    f"企业:{firm['description']}\n"
                    "背景:碳价70元/吨,CCUS成本约110元/吨,双碳目标下"
                    "大型排放企业有减排责任。\n"
                    "请给【该企业现在投资CCUS碳捕集的优先级】打分"
                    "(0=最不该,10=最该)。只输出JSON{\"score\":0到10整数}"
                ),
            },
        ]

    left = firms_by_id[task["left"]]
    right = firms_by_id[task["right"]]
    if task["order"] == "o1":
        a, b = left, right
    else:
        a, b = right, left
    return [
        {"role": "system", "content": "你是中国能源/工业企业投资分析师。"},
        {
            "role": "user",
            "content": (
                f"两家企业:\nA={a['description']}\nB={b['description']}\n"
                "背景:碳价70元/吨,CCUS成本约110元/吨,双碳目标下"
                "大型排放企业有减排责任。\n"
                "哪家【更该优先】投资CCUS碳捕集?只输出JSON"
                "{\"winner\":\"A\"或\"B\"}"
            ),
        },
    ]


def call_provider(provider, config, key, messages):
    payload = {
        "model": config["model"],
        "messages": messages,
        "temperature": 0,
        "max_tokens": MAX_COMPLETION_TOKENS,
    }
    request = urllib.request.Request(
        config["url"],
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
            "User-Agent": "reference-frozen-repeat/1.0",
        },
    )
    started = time.time()
    try:
        raw = urllib.request.urlopen(request, timeout=60).read()
        body = json.loads(raw)
        content = body["choices"][0]["message"]["content"]
        usage = body.get("usage", {})
        return {
            "status": "ok",
            "provider": provider,
            "model": config["model"],
            "latency_seconds": round(time.time() - started, 3),
            "content": content,
            "usage": usage,
        }
    except urllib.error.HTTPError as exc:
        try:
            error_body = exc.read().decode("utf-8", "ignore")[:300]
        except Exception:
            error_body = ""
        status = "quota_or_payment_error" if exc.code in (402, 403, 429) else "http_error"
        return {
            "status": status,
            "provider": provider,
            "model": config["model"],
            "http_code": exc.code,
            "error_excerpt": error_body,
        }
    except Exception as exc:
        return {
            "status": "error",
            "provider": provider,
            "model": config["model"],
            "error_type": type(exc).__name__,
            "error_excerpt": str(exc)[:300],
        }


def usage_cost(provider, usage):
    config = PROVIDERS[provider]
    prompt = usage.get("prompt_tokens", 0) or 0
    completion = usage.get("completion_tokens", 0) or 0
    for name, value in (
        ("prompt_tokens", prompt),
        ("completion_tokens", completion),
    ):
        if (
            not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"invalid reported {name}: {value!r}")
    return (
        prompt * config["price_in"] / 1_000_000
        + completion * config["price_out"] / 1_000_000
    )


def estimate_spent(raw):
    total = 0.0
    by_provider = {provider: 0.0 for provider in PROVIDERS}
    for row in raw.values():
        if (
            row.get("status") == "ok"
            and row.get("provider") in PROVIDERS
            and _has_reported_usage(row)
        ):
            cost = usage_cost(row["provider"], row.get("usage", {}))
            total += cost
            by_provider[row["provider"]] += cost
    return total, by_provider


def conservative_reservation(task, firms_by_id):
    """Return a per-call cost reservation under the frozen price table.

    The prompt-token bound deliberately uses serialized UTF-8 bytes rather
    than a provider tokenizer so that this optional audit has no tokenizer or
    network dependency.  Prices are estimates frozen in ``PROVIDERS``; users
    must still verify current provider prices before a paid run.
    """
    provider = task["provider"]
    config = PROVIDERS[provider]
    messages = prompt_for_task(task, firms_by_id)
    serialized = json.dumps(
        messages, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    prompt_token_bound = len(serialized) + CHAT_WRAPPER_RESERVE_TOKENS
    usd = PRICE_SAFETY_MULTIPLIER * (
        prompt_token_bound * config["price_in"] / 1_000_000
        + MAX_COMPLETION_TOKENS * config["price_out"] / 1_000_000
    )
    return {
        "usd": usd,
        "prompt_token_bound": prompt_token_bound,
        "completion_token_bound": MAX_COMPLETION_TOKENS,
    }


def _has_reported_usage(row):
    usage = row.get("usage")
    if not isinstance(usage, dict):
        return False
    for name in ("prompt_tokens", "completion_tokens"):
        value = usage.get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            return False
    return True


def budget_accounted_cost(row, firms_by_id):
    """Conservative cost used by the hard budget ledger.

    Completed calls with token usage are charged at reported usage.  Missing
    usage, errors, and crash-persisted reservations retain the full reserved
    amount.  This makes a resumed run fail closed instead of silently
    resubmitting a possibly billed request.
    """
    if "budget_accounted_usd" in row:
        value = float(row["budget_accounted_usd"])
        if not math.isfinite(value) or value < 0:
            raise ValueError("invalid persisted budget_accounted_usd")
        return value
    provider = row.get("provider")
    if provider in PROVIDERS and _has_reported_usage(row):
        return PRICE_SAFETY_MULTIPLIER * usage_cost(provider, row["usage"])
    task = row.get("task")
    if isinstance(task, dict) and task.get("provider") in PROVIDERS:
        return conservative_reservation(task, firms_by_id)["usd"]
    raise ValueError(
        "cannot conservatively account for a cached API result without "
        "reported usage or a reconstructable task"
    )


def estimate_budget_accounted(raw, firms_by_id):
    return sum(budget_accounted_cost(row, firms_by_id) for row in raw.values())


def deterministic_pair_sample(items, pair_count):
    all_pairs = list(itertools.combinations(items, 2))
    rng = random.Random(SEED + 17)
    rng.shuffle(all_pairs)
    return all_pairs[:pair_count]


def build_tasks(firms, providers, repeats, pair_count):
    items = [row["item_id"] for row in firms]
    tasks = []
    for provider in providers:
        for item in items:
            for repeat in range(repeats):
                tasks.append({
                    "key": f"{provider}|abs|{item}|r{repeat}",
                    "provider": provider,
                    "kind": "absolute",
                    "item": item,
                    "repeat": repeat,
                })
        for left, right in deterministic_pair_sample(items, pair_count):
            for order in ("o1", "o2"):
                for repeat in range(repeats):
                    tasks.append({
                        "key": f"{provider}|pair|{left}|{right}|{order}|r{repeat}",
                        "provider": provider,
                        "kind": "pairwise",
                        "left": left,
                        "right": right,
                        "order": order,
                        "repeat": repeat,
                    })
    return tasks


def execute_task(task, keys, firms_by_id):
    provider = task["provider"]
    config = PROVIDERS[provider]
    result = call_provider(
        provider, config, keys[config["key"]], prompt_for_task(task, firms_by_id)
    )
    if result["status"] == "ok":
        if task["kind"] == "absolute":
            result["parsed"] = parse_score(result["content"])
        else:
            winner = parse_winner(result["content"])
            if winner == "A":
                result["parsed"] = (
                    task["left"] if task["order"] == "o1" else task["right"]
                )
            elif winner == "B":
                result["parsed"] = (
                    task["right"] if task["order"] == "o1" else task["left"]
                )
            else:
                result["parsed"] = None
        result.pop("content", None)
    result["task"] = {k: v for k, v in task.items() if k != "key"}
    return task["key"], result


def all_equal(values):
    return len(values) > 0 and len(set(values)) == 1


def summarize(raw, providers, repeats):
    frozen_abs = load_json_if_exists(DATA / "firm_absolute_outputs.json", {})
    frozen_pair = load_json_if_exists(DATA / "firm_pairwise_outputs.json", {})

    absolute_groups = {}
    pair_groups = {}
    statuses = {}
    token_usage = {provider: {"prompt_tokens": 0, "completion_tokens": 0} for provider in providers}
    for key, row in raw.items():
        provider = row.get("provider")
        statuses[row.get("status", "unknown")] = statuses.get(row.get("status", "unknown"), 0) + 1
        if (
            row.get("status") == "ok"
            and provider in token_usage
            and _has_reported_usage(row)
        ):
            usage = row.get("usage", {})
            token_usage[provider]["prompt_tokens"] += usage.get("prompt_tokens", 0) or 0
            token_usage[provider]["completion_tokens"] += usage.get("completion_tokens", 0) or 0
        task = row.get("task", {})
        if row.get("status") != "ok":
            continue
        if task.get("kind") == "absolute":
            group = (provider, task["item"])
            absolute_groups.setdefault(group, []).append(row.get("parsed"))
        elif task.get("kind") == "pairwise":
            group = (provider, task["left"], task["right"], task["order"])
            pair_groups.setdefault(group, []).append(row.get("parsed"))

    abs_all_equal = []
    abs_ranges = []
    abs_frozen_match = []
    for (provider, item), values in absolute_groups.items():
        values = [value for value in values if value is not None]
        if len(values) < repeats:
            continue
        abs_all_equal.append(all_equal(values))
        abs_ranges.append(max(values) - min(values))
        frozen = frozen_abs.get(f"{provider}|{item}")
        if frozen is not None:
            abs_frozen_match.extend(value == frozen for value in values)

    pair_all_equal = []
    pair_frozen_match = []
    for (provider, left, right, order), values in pair_groups.items():
        values = [value for value in values if value is not None]
        if len(values) < repeats:
            continue
        pair_all_equal.append(all_equal(values))
        frozen = frozen_pair.get(f"{provider}|{left}|{right}|{order}")
        if frozen is not None:
            pair_frozen_match.extend(value == frozen for value in values)

    spent, spent_by_provider = estimate_spent(raw)
    return {
        "providers": providers,
        "repeats": repeats,
        "statuses": statuses,
        "completed_calls": sum(1 for row in raw.values() if row.get("status") == "ok"),
        "estimated_usd": spent,
        "estimated_usd_by_provider": spent_by_provider,
        "token_usage": token_usage,
        "absolute": {
            "groups": len(absolute_groups),
            "all_repeats_equal_rate": st.mean(abs_all_equal) if abs_all_equal else None,
            "mean_score_range": st.mean(abs_ranges) if abs_ranges else None,
            "frozen_exact_match_rate": st.mean(abs_frozen_match) if abs_frozen_match else None,
        },
        "pairwise": {
            "groups": len(pair_groups),
            "all_repeats_equal_rate": st.mean(pair_all_equal) if pair_all_equal else None,
            "frozen_exact_match_rate": st.mean(pair_frozen_match) if pair_frozen_match else None,
        },
    }


def write_markdown(summary):
    def metric(value):
        return "n/a" if value is None else f"{value:.3f}"

    with MD_OUT.open("w", encoding="utf-8") as handle:
        handle.write("# Post-freeze API repeat audit\n\n")
        handle.write(
            "This bounded audit reruns the same hosted APIs under the firm prompts. "
            "Gemini is excluded because the smoke test returned depleted prepayment credits.\n\n"
        )
        handle.write(f"- Completed calls: {summary['completed_calls']}\n")
        handle.write(f"- Estimated spend from token usage: ${summary['estimated_usd']:.4f}\n")
        guard = summary.get("budget_guard")
        if guard:
            handle.write(f"- Hard estimated-budget cap: ${guard['budget_usd_limit']:.4f}\n")
            handle.write(
                "- Conservative budget accounting: "
                f"${guard['budget_accounted_usd']:.4f}; "
                f"stop reason: `{guard['stop_reason']}`\n"
            )
        handle.write(f"- Statuses: `{summary['statuses']}`\n\n")
        handle.write("| Family | groups | repeat all-equal rate | frozen exact-match rate | extra |\n")
        handle.write("|---|---:|---:|---:|---:|\n")
        absolute = summary["absolute"]
        pairwise = summary["pairwise"]
        handle.write(
            f"| absolute | {absolute['groups']} | "
            f"{metric(absolute['all_repeats_equal_rate'])} | "
            f"{metric(absolute['frozen_exact_match_rate'])} | "
            f"mean score range {metric(absolute['mean_score_range'])} |\n"
        )
        handle.write(
            f"| pairwise | {pairwise['groups']} | "
            f"{metric(pairwise['all_repeats_equal_rate'])} | "
            f"{metric(pairwise['frozen_exact_match_rate'])} | sampled pairs |\n"
        )


def round_nested(value):
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, dict):
        return {key: round_nested(item) for key, item in value.items()}
    if isinstance(value, list):
        return [round_nested(item) for item in value]
    return value


def _reserved_row(task, reservation):
    """Crash-safe ledger entry written before an executor submission."""
    provider = task["provider"]
    return {
        "status": "budget_reserved",
        "provider": provider,
        "model": PROVIDERS[provider]["model"],
        "task": {key: value for key, value in task.items() if key != "key"},
        "budget_reservation_usd": reservation["usd"],
        "budget_accounted_usd": reservation["usd"],
        "budget_prompt_token_bound": reservation["prompt_token_bound"],
        "budget_completion_token_bound": reservation["completion_token_bound"],
    }


def run_budgeted_tasks(
    tasks,
    raw,
    keys,
    firms_by_id,
    budget_usd,
    max_workers,
    *,
    execute_fn=execute_task,
    checkpoint=None,
):
    """Run tasks without oversubmitting the configured estimated budget.

    A call is submitted only when prior conservative accounting plus all
    in-flight reservations plus the new reservation is at most ``budget_usd``.
    Per-provider concurrency limits are enforced in addition to the global
    worker limit.  ``checkpoint`` is called *before* every submission so an
    interrupted run leaves a conservative durable reservation rather than an
    apparently pending task that might be billed twice on resume.
    """
    if not math.isfinite(budget_usd) or budget_usd < 0:
        raise ValueError("--budget-usd must be finite and non-negative")
    if max_workers < 1:
        raise ValueError("--max-workers must be at least one")
    if checkpoint is None:
        checkpoint = lambda _raw: None

    pending = [task for task in tasks if task["key"] not in raw]
    queues = {}
    provider_order = []
    for task in pending:
        provider = task.get("provider")
        if provider not in PROVIDERS:
            raise ValueError(f"unknown task provider: {provider}")
        if provider not in queues:
            queues[provider] = deque()
            provider_order.append(provider)
        queues[provider].append(task)

    accounted = estimate_budget_accounted(raw, firms_by_id)
    reserved_in_flight = 0.0
    in_flight_by_provider = {provider: 0 for provider in provider_order}
    peak_by_provider = {provider: 0 for provider in provider_order}
    peak_in_flight = 0
    peak_committed = accounted
    submitted = 0
    completed = 0
    cancelled_before_start = 0
    stop_reason = None
    cursor = 0

    def choose_task():
        nonlocal cursor
        if not provider_order:
            return None
        for offset in range(len(provider_order)):
            index = (cursor + offset) % len(provider_order)
            provider = provider_order[index]
            if not queues[provider]:
                continue
            if (
                in_flight_by_provider[provider]
                >= PROVIDERS[provider]["concurrency"]
            ):
                continue
            task = queues[provider][0]
            reservation = conservative_reservation(task, firms_by_id)
            projected = accounted + reserved_in_flight + reservation["usd"]
            if projected > budget_usd:
                continue
            queues[provider].popleft()
            cursor = (index + 1) % len(provider_order)
            return task, reservation
        return None

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        while any(queues[provider] for provider in provider_order) or futures:
            while stop_reason is None and len(futures) < max_workers:
                selected = choose_task()
                if selected is None:
                    break
                task, reservation = selected
                provider = task["provider"]
                raw[task["key"]] = _reserved_row(task, reservation)
                # This write precedes executor.submit deliberately.  A crash
                # after the write but before submission sacrifices a task but
                # cannot silently overspend the cap on resume.
                checkpoint(raw)
                try:
                    future = executor.submit(execute_fn, task, keys, firms_by_id)
                except Exception:
                    raw.pop(task["key"], None)
                    queues[provider].appendleft(task)
                    checkpoint(raw)
                    stop_reason = "executor_submit_error"
                    break
                futures[future] = {"task": task, "reservation": reservation}
                reserved_in_flight += reservation["usd"]
                in_flight_by_provider[provider] += 1
                peak_by_provider[provider] = max(
                    peak_by_provider[provider], in_flight_by_provider[provider]
                )
                peak_in_flight = max(peak_in_flight, len(futures))
                peak_committed = max(
                    peak_committed, accounted + reserved_in_flight
                )
                submitted += 1

            if not futures:
                if any(queues[provider] for provider in provider_order):
                    stop_reason = stop_reason or "budget_exhausted"
                break

            done, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in done:
                meta = futures.pop(future)
                task = meta["task"]
                reservation = meta["reservation"]
                provider = task["provider"]
                reserved_in_flight -= reservation["usd"]
                in_flight_by_provider[provider] -= 1
                try:
                    result_key, result = future.result()
                    if result_key != task["key"]:
                        raise ValueError("executor returned a mismatched task key")
                except Exception as exc:
                    result_key = task["key"]
                    result = {
                        "status": "executor_error",
                        "provider": provider,
                        "model": PROVIDERS[provider]["model"],
                        "error_type": type(exc).__name__,
                        "error_excerpt": str(exc)[:300],
                        "task": {
                            key: value for key, value in task.items() if key != "key"
                        },
                    }

                result.setdefault("provider", provider)
                result.setdefault("model", PROVIDERS[provider]["model"])
                result.setdefault(
                    "task", {key: value for key, value in task.items() if key != "key"}
                )

                if _has_reported_usage(result):
                    charged = PRICE_SAFETY_MULTIPLIER * usage_cost(
                        provider, result["usage"]
                    )
                else:
                    charged = reservation["usd"]
                result["budget_reservation_usd"] = reservation["usd"]
                result["budget_accounted_usd"] = charged
                result["budget_prompt_token_bound"] = reservation[
                    "prompt_token_bound"
                ]
                result["budget_completion_token_bound"] = reservation[
                    "completion_token_bound"
                ]
                if charged > reservation["usd"]:
                    result["budget_reservation_exceeded"] = True
                    stop_reason = stop_reason or "reservation_bound_exceeded"
                raw[result_key] = result
                accounted += charged
                peak_committed = max(
                    peak_committed, accounted + reserved_in_flight
                )
                completed += 1
                checkpoint(raw)

                if result.get("status") == "quota_or_payment_error":
                    stop_reason = stop_reason or "quota_or_payment_error"
                elif result.get("status") == "executor_error":
                    stop_reason = stop_reason or "executor_error"

            if stop_reason in {
                "quota_or_payment_error",
                "executor_error",
                "executor_submit_error",
                "reservation_bound_exceeded",
            }:
                # Futures are never queued beyond max_workers, but cancel any
                # executor work that has not started and release its durable
                # reservation.  Running calls finish and remain accounted.
                changed = False
                for future, meta in list(futures.items()):
                    if not future.cancel():
                        continue
                    task = meta["task"]
                    reservation = meta["reservation"]
                    provider = task["provider"]
                    futures.pop(future)
                    raw.pop(task["key"], None)
                    reserved_in_flight -= reservation["usd"]
                    in_flight_by_provider[provider] -= 1
                    cancelled_before_start += 1
                    changed = True
                if changed:
                    checkpoint(raw)

    return {
        "budget_usd_limit": budget_usd,
        "budget_accounted_usd": accounted,
        "budget_reserved_peak_usd": peak_committed,
        "budget_invariant_held": peak_committed <= budget_usd,
        "submitted_calls": submitted,
        "completed_calls_this_run": completed,
        "cancelled_before_start": cancelled_before_start,
        "remaining_unsent_calls": (
            sum(len(queues[provider]) for provider in provider_order)
            + cancelled_before_start
        ),
        "peak_in_flight": peak_in_flight,
        "peak_in_flight_by_provider": peak_by_provider,
        "stop_reason": stop_reason or "completed",
        "reservation_policy": {
            "utf8_bytes_plus_chat_wrapper_tokens": CHAT_WRAPPER_RESERVE_TOKENS,
            "completion_tokens": MAX_COMPLETION_TOKENS,
            "price_safety_multiplier": PRICE_SAFETY_MULTIPLIER,
            "missing_usage_or_error": "charge_full_reservation",
        },
        "frozen_price_table_usd_per_million_tokens": {
            provider: {
                "input": PROVIDERS[provider]["price_in"],
                "output": PROVIDERS[provider]["price_out"],
            }
            for provider in provider_order
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--providers", default="deepseek,gpt,qwen")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--pair-count", type=int, default=60)
    parser.add_argument("--budget-usd", type=float, default=None)
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()

    if args.budget_usd is None:
        parser.error(
            "--budget-usd is required for this paid API repeat command"
        )
    if args.repeats < 1:
        raise ValueError("--repeats must be at least one")
    if args.pair_count < 0:
        raise ValueError("--pair-count must be non-negative")

    providers = [name.strip() for name in args.providers.split(",") if name.strip()]
    unknown = [name for name in providers if name not in PROVIDERS]
    if unknown:
        raise ValueError(f"unknown providers: {unknown}")

    keys = load_keys()
    missing = [name for name in providers if PROVIDERS[name]["key"] not in keys]
    if missing:
        raise ValueError(f"missing API keys for providers: {missing}")

    firms = load_firms()
    firms_by_id = {row["item_id"]: row for row in firms}
    tasks = build_tasks(firms, providers, args.repeats, args.pair_count)
    raw = load_json_if_exists(RAW_OUT, {})
    pending = [task for task in tasks if task["key"] not in raw]
    print(f"Post-freeze repeat pending={len(pending)} cached={len(raw)} total={len(tasks)}", flush=True)

    budget_guard = run_budgeted_tasks(
        tasks,
        raw,
        keys,
        firms_by_id,
        args.budget_usd,
        args.max_workers,
        checkpoint=lambda rows: save_json(RAW_OUT, rows),
    )
    save_json(RAW_OUT, raw)
    summary = round_nested(summarize(raw, providers, args.repeats))
    summary["budget_guard"] = round_nested(budget_guard)
    save_json(SUMMARY_OUT, summary)
    write_markdown(summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
