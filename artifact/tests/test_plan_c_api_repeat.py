import importlib.util
import contextlib
import io
import sys
import threading
import time
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "plan_c_api_repeat.py"
SPEC = importlib.util.spec_from_file_location("plan_c_api_repeat", SCRIPT)
repeat = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = repeat
SPEC.loader.exec_module(repeat)


def absolute_tasks(provider, count):
    return [
        {
            "key": f"{provider}|abs|F001|r{index}",
            "provider": provider,
            "kind": "absolute",
            "item": "F001",
            "repeat": index,
        }
        for index in range(count)
    ]


FIRMS = {"F001": {"description": "anonymous test firm"}}


def result_without_usage(task, _keys, _firms):
    return task["key"], {
        "status": "ok",
        "provider": task["provider"],
        "model": repeat.PROVIDERS[task["provider"]]["model"],
        "task": {key: value for key, value in task.items() if key != "key"},
    }


class HardBudgetTests(unittest.TestCase):
    def test_reservations_prevent_oversubmission(self):
        tasks = absolute_tasks("gpt", 10)
        one = repeat.conservative_reservation(tasks[0], FIRMS)["usd"]
        budget = 2.5 * one
        raw = {}
        ledger_peaks = []

        def checkpoint(rows):
            committed = repeat.estimate_budget_accounted(rows, FIRMS)
            ledger_peaks.append(committed)
            self.assertLessEqual(committed, budget)

        stats = repeat.run_budgeted_tasks(
            tasks,
            raw,
            {},
            FIRMS,
            budget,
            8,
            execute_fn=result_without_usage,
            checkpoint=checkpoint,
        )
        self.assertEqual(stats["submitted_calls"], 2)
        self.assertEqual(stats["completed_calls_this_run"], 2)
        self.assertEqual(stats["stop_reason"], "budget_exhausted")
        self.assertTrue(stats["budget_invariant_held"])
        self.assertEqual(len(raw), 2)
        self.assertTrue(ledger_peaks)

    def test_provider_and_global_concurrency_are_both_enforced(self):
        tasks = absolute_tasks("deepseek", 12) + absolute_tasks("gpt", 12)
        lock = threading.Lock()
        current = {"deepseek": 0, "gpt": 0}
        peak = {"deepseek": 0, "gpt": 0}

        def tracked(task, keys, firms):
            provider = task["provider"]
            with lock:
                current[provider] += 1
                peak[provider] = max(peak[provider], current[provider])
            time.sleep(0.01)
            with lock:
                current[provider] -= 1
            return result_without_usage(task, keys, firms)

        raw = {}
        stats = repeat.run_budgeted_tasks(
            tasks,
            raw,
            {},
            FIRMS,
            100.0,
            8,
            execute_fn=tracked,
        )
        self.assertEqual(stats["stop_reason"], "completed")
        self.assertLessEqual(
            peak["deepseek"], repeat.PROVIDERS["deepseek"]["concurrency"]
        )
        self.assertLessEqual(
            peak["gpt"], repeat.PROVIDERS["gpt"]["concurrency"]
        )
        self.assertLessEqual(stats["peak_in_flight"], 8)

    def test_quota_error_stops_before_any_later_submission(self):
        tasks = absolute_tasks("gpt", 5)

        def quota(task, _keys, _firms):
            return task["key"], {
                "status": "quota_or_payment_error",
                "provider": task["provider"],
                "model": repeat.PROVIDERS[task["provider"]]["model"],
                "task": {key: value for key, value in task.items() if key != "key"},
            }

        stats = repeat.run_budgeted_tasks(
            tasks,
            {},
            {},
            FIRMS,
            100.0,
            1,
            execute_fn=quota,
        )
        self.assertEqual(stats["submitted_calls"], 1)
        self.assertEqual(stats["stop_reason"], "quota_or_payment_error")
        self.assertEqual(stats["remaining_unsent_calls"], 4)

    def test_crash_persisted_reservation_consumes_budget_on_resume(self):
        tasks = absolute_tasks("gpt", 2)
        reservation = repeat.conservative_reservation(tasks[0], FIRMS)
        raw = {tasks[0]["key"]: repeat._reserved_row(tasks[0], reservation)}
        stats = repeat.run_budgeted_tasks(
            tasks,
            raw,
            {},
            FIRMS,
            reservation["usd"],
            2,
            execute_fn=result_without_usage,
        )
        self.assertEqual(stats["submitted_calls"], 0)
        self.assertEqual(stats["stop_reason"], "budget_exhausted")
        self.assertEqual(len(raw), 1)

    def test_reported_usage_above_reservation_halts_fail_closed(self):
        tasks = absolute_tasks("gpt", 3)
        reservation = repeat.conservative_reservation(tasks[0], FIRMS)

        def oversized(task, _keys, _firms):
            return task["key"], {
                "status": "ok",
                "provider": "gpt",
                "model": repeat.PROVIDERS["gpt"]["model"],
                "usage": {
                    "prompt_tokens": reservation["prompt_token_bound"] + 1,
                    "completion_tokens": reservation["completion_token_bound"],
                },
                "task": {key: value for key, value in task.items() if key != "key"},
            }

        stats = repeat.run_budgeted_tasks(
            tasks,
            {},
            {},
            FIRMS,
            100.0,
            1,
            execute_fn=oversized,
        )
        self.assertEqual(stats["submitted_calls"], 1)
        self.assertEqual(stats["stop_reason"], "reservation_bound_exceeded")

    def test_partial_reported_usage_retains_full_reservation(self):
        tasks = absolute_tasks("gpt", 1)
        reservation = repeat.conservative_reservation(tasks[0], FIRMS)

        def partial_usage(task, _keys, _firms):
            return task["key"], {
                "status": "ok",
                "provider": "gpt",
                "model": repeat.PROVIDERS["gpt"]["model"],
                "usage": {"prompt_tokens": 1},
                "task": {
                    key: value for key, value in task.items() if key != "key"
                },
            }

        raw = {}
        stats = repeat.run_budgeted_tasks(
            tasks,
            raw,
            {},
            FIRMS,
            reservation["usd"],
            1,
            execute_fn=partial_usage,
        )
        self.assertEqual(
            raw[tasks[0]["key"]]["budget_accounted_usd"],
            reservation["usd"],
        )
        self.assertEqual(stats["budget_accounted_usd"], reservation["usd"])
        self.assertTrue(stats["budget_invariant_held"])

    def test_cli_requires_explicit_budget(self):
        original_argv = sys.argv
        try:
            sys.argv = ["plan_c_api_repeat.py"]
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    repeat.main()
            self.assertEqual(raised.exception.code, 2)
        finally:
            sys.argv = original_argv


if __name__ == "__main__":
    unittest.main()
