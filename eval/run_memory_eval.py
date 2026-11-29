"""v2.5 黑盒记忆验收。默认只跑本地画像，--live 同时执行真实 RAG。

每个 phase 使用一个新解释器。各 case 使用自己的临时数据库，phase 之间保留。
每个 step 仅传本轮文本，观察正常入口的回复与请求级读写轨迹。
"""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATASET = ROOT / "eval" / "dataset_memory_v25.jsonl"
PRICE_FILE = ROOT / "eval" / "prices.yml"


def load_cases(live=False):
    cases = [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines() if line]
    return [case for case in cases if live or case["mode"] == "local"]


def check_answer(step, answer, trace):
    checks = {"has_answer": bool(answer.strip()), "has_trace": bool(trace.get("operation"))}
    # An error fallback also has text; a refusal alone cannot prove a deletion.
    checks["request_succeeded"] = "这次查询出了点问题" not in answer
    tokens = step["q"].split(maxsplit=3)
    if tokens[0] in ("/记住", "/更正"):
        _, alias, field, value = tokens
        checks["persisted_requested_fact"] = trace.get("written") == {alias: {field: value}}
    if tokens[0] == "/忘记":
        removed = None if len(tokens) == 2 else {tokens[2]: None}
        checks["removed_requested_fact"] = trace.get("written") == {tokens[1]: removed}
    for word in step.get("must", []):
        checks[f"contains_{word}"] = word in answer
    for word in step.get("forbid", []):
        checks[f"excludes_{word}"] = word not in answer
    if step.get("any"):
        checks["contains_expected_response"] = any(word in answer for word in step["any"])
    if step.get("empty_profile"):
        checks["empty_profile"] = trace.get("read") == {}
    if "tool" in step:
        checks["tool_called"] = step["tool"] in trace.get("tools", [])
    if "read_value" in step:
        profile_values = [val for device in trace.get("read", {}).values()
                          for val in device.values()]
        checks["read_expected_value"] = step["read_value"] in profile_values
    return checks


def run_phase(cases, phase_index, state_dir):
    from agent.react_agent import ReactAgent
    records = []
    for case in cases:
        if len(case["phases"]) <= phase_index:
            continue
        case_dir = state_dir / case["id"]
        case_dir.mkdir(exist_ok=True)
        agent = ReactAgent(memory_dir=case_dir)
        try:
            for idx, step in enumerate(case["phases"][phase_index], 1):
                trace = {}
                user, thread = step.get("user", "alice"), step.get("thread", "same")
                row = {"case": case["id"], "title": case["title"], "mode": case["mode"],
                       "phase": phase_index + 1, "step": idx, "pid": os.getpid(),
                       "user": user, "thread": thread, "query": step["q"]}
                start = time.perf_counter()
                answer = ""
                try:
                    answer = "".join(agent.execute_stream(step["q"], user_id=user,
                                                         thread_id=thread, trace=trace)).strip()
                    checks = check_answer(step, answer, trace)
                    if case["mode"] == "local":
                        checks["zero_model_calls"] = trace.get("model_calls") == 0
                except Exception as exc:
                    checks = {"request_succeeded": False}
                    row["error"] = f"{type(exc).__name__}: {exc}"
                row.update(answer=answer, trace=trace, checks=checks, passed=all(checks.values()),
                           latency_ms=round((time.perf_counter() - start) * 1000, 2))
                records.append(row)
        finally:
            agent.close()
    return records


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                    encoding="utf-8")


def run_suite(live=False):
    cases = load_cases(live)
    records = []
    with tempfile.TemporaryDirectory(prefix="vacuum-mem-eval-") as tmp:
        state_dir = Path(tmp)
        for index in range(max(len(case["phases"]) for case in cases)):
            cmd = [sys.executable, str(Path(__file__).resolve()), "--phase", str(index),
                   "--state-dir", str(state_dir)]
            if live:
                cmd.append("--live")
            subprocess.run(cmd, check=True, cwd=ROOT)
            part = (state_dir / f"phase-{index}.jsonl").read_text(encoding="utf-8")
            records.extend(json.loads(line) for line in part.splitlines())
    return cases, records


def summarize(cases, records):
    import yaml
    model = yaml.safe_load((ROOT / "config" / "rag.yml").read_text(encoding="utf-8"))["chat_model_name"]
    price = yaml.safe_load(PRICE_FILE.read_text(encoding="utf-8")).get(model)
    statuses = {}
    for case in cases:
        observed = [r for r in records if r["case"] == case["id"]]
        expected = sum(len(phase) for phase in case["phases"])
        statuses[case["id"]] = len(observed) == expected and all(r["passed"] for r in observed)
    local_times = [r["latency_ms"] for r in records if r["mode"] == "local"]
    token_in = sum(r["trace"].get("tokens_in", 0) or 0 for r in records)
    token_out = sum(r["trace"].get("tokens_out", 0) or 0 for r in records)
    cost = (token_in * price["input"] + token_out * price["output"]) / 1000 if price else None
    memory_times = [r["trace"]["memory_ms"] for r in records
                    if r["trace"].get("memory_ms") is not None and r["query"] != "/历史"]
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    source_files = [Path("agent/react_agent.py"), Path("agent/device_memory.py"),
                    Path("agent/tools/middleware.py"), Path("eval/run_memory_eval.py")]
    source_hashes = {path.as_posix(): hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
                     for path in source_files}
    return {"dataset_sha256": hashlib.sha256(DATASET.read_bytes()).hexdigest(),
            "git_commit": git.stdout.strip() if git.returncode == 0 else None,
            "source_sha256": source_hashes,
            "options": {"live": any(case["mode"] == "live" for case in cases)},
            "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "new_process_per_phase": True,
            "case_status": statuses, "passed": sum(statuses.values()), "total": len(statuses),
            "requests": len(records), "agent_model": model, "outer_input_tokens": token_in,
            "outer_output_tokens": token_out, "outer_estimated_yuan": cost,
            "cost_scope": "主 Agent 模型按项目价格表估算，工具内部调用及检索费用未纳入",
            "local_request_median_ms": statistics.median(local_times) if local_times else None,
            "profile_route_median_ms": statistics.median(memory_times) if memory_times else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="增加真实模型与知识库验收")
    parser.add_argument("--output", type=Path, help="逐请求 JSONL 输出位置")
    parser.add_argument("--phase", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--state-dir", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.phase is not None:
        if not args.state_dir:
            parser.error("--phase requires --state-dir")
        records = run_phase(load_cases(args.live), args.phase, args.state_dir)
        write_jsonl(args.state_dir / f"phase-{args.phase}.jsonl", records)
        return 0
    cases, records = run_suite(args.live)
    name = datetime.now().strftime("memory_v25_%Y%m%d_%H%M%S.jsonl")
    path = args.output or ROOT / "eval" / "results" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(path, records)
    summary = summarize(cases, records)
    path.with_suffix(".meta.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                              encoding="utf-8")
    print(f"Memory {summary['passed']}/{summary['total']} · {summary['requests']} requests · {path}")
    return int(summary["passed"] != summary["total"])


if __name__ == "__main__":
    sys.exit(main())
