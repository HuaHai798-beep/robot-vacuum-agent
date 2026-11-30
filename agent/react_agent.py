import argparse
import json
import sqlite3
from pathlib import Path
from threading import Lock
from time import perf_counter
from uuid import uuid4

from langchain.agents import create_agent
from langchain.agents.middleware import ToolRetryMiddleware
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from agent.device_memory import DeviceMemory, HELP
from agent.tools.agent_tools import (USER_ID, rag_summarize, get_weather, get_user_location, get_user_id,
                                    get_current_month, fetch_external_data, fill_context_for_report)
from agent.tools.context_middleware import build_context_middlewares
from agent.tools.middleware import (
    monitor_tool, log_before_model, report_prompt_switch, refuse_other_users_report,
)
from agent.tools.status_middleware import build_status_middlewares
from model.factory import build_chat_model
from utils.config_handler import context_conf
from utils.logger_handler import logger
from utils.path_tool import get_abs_path
from utils.prompt_loader import load_system_prompts


class ReactAgent:
    def __init__(self, memory_dir=None):
        directory = Path(memory_dir or get_abs_path(".agent_memory"))
        directory.mkdir(parents=True, exist_ok=True)
        self.memory = DeviceMemory(directory / "devices.sqlite3")
        self.connection = sqlite3.connect(directory / "sessions.sqlite3", timeout=15,
                                          check_same_thread=False)
        self.checkpointer = SqliteSaver(self.connection)
        self.session_locks = tuple(Lock() for _ in range(32))
        try:
            self.model = build_chat_model(max_tokens=int(context_conf.get("agent_max_tokens", 1200)))
            self.agent = create_agent(
                model=self.model,
                system_prompt=load_system_prompts(),
                tools=[rag_summarize, get_weather, get_user_location, get_user_id,
                       get_current_month, fetch_external_data, fill_context_for_report],
                middleware=[refuse_other_users_report, monitor_tool, log_before_model, report_prompt_switch,
                            ToolRetryMiddleware(max_retries=2,
                                                tools=["get_weather", "fetch_external_data"],
                                                on_failure="continue"),
                            *build_context_middlewares(), *build_status_middlewares()],
                checkpointer=self.checkpointer,
            )
        except BaseException:
            self.close()
            raise

    def close(self):
        self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def execute_stream(self, query: str, *, user_id=None, thread_id=None, trace=None):
        if (user_id is None) != (thread_id is None):
            raise ValueError("user_id 和 thread_id 需要同时提供")
        persistent = user_id is not None
        if persistent and not all(isinstance(value, str) and 0 < len(value.strip()) <= 128
                                  for value in (user_id, thread_id)):
            raise ValueError("用户和会话标识须为 1–128 个字符")
        # Encode the pair as a tuple, preventing delimiter collisions.
        key = json.dumps([user_id, thread_id if persistent else uuid4().hex], ensure_ascii=False)
        config = {"configurable": {"thread_id": key}}
        trace = {} if trace is None else trace
        trace.update(operation="chat", read={}, written={}, model_calls=0, tools=[],
                     tokens_in=0, tokens_out=0, memory_ms=0.0, failed=False)
        lock = self.session_locks[hash(key) % len(self.session_locks)]
        with lock:
            try:
                state = self.agent.get_state(config).values if persistent else {}
                history = state.get("messages", [])
                if persistent and query.strip() == "/历史":
                    trace["operation"] = "history"
                    lines = [("用户 " if isinstance(m, HumanMessage) else "助手 ") + str(m.content)
                             for m in history if isinstance(m, HumanMessage)
                             or (isinstance(m, AIMessage) and m.content and not m.tool_calls)]
                    yield ("\n".join(lines[-12:]) or "本会话暂无对话。") + "\n"
                    return
                if persistent:
                    started = perf_counter()
                    reply, query = self.memory.route(user_id, thread_id, query.strip(), trace)
                    trace["memory_ms"] = round((perf_counter() - started) * 1000, 3)
                    if reply is not None:
                        yield reply + "\n"
                        return

                seen = {m.id for m in history}
                input_dict = {"messages": [{"role": "user", "content": query}]}
                context = {"report": False, "demo_user_id": user_id,
                           "device_facts": trace["read"]}
                answer = ""
                for chunk in self.agent.stream(input_dict, config=config, stream_mode="values",
                                               context=context):
                    latest = chunk["messages"][-1]
                    for message in chunk["messages"]:
                        if isinstance(message, AIMessage) and message.id not in seen:
                            seen.add(message.id)
                            usage = message.usage_metadata or {}
                            if message.response_metadata or usage or message.tool_calls:
                                trace["model_calls"] += 1
                            trace["tools"].extend(call["name"] for call in message.tool_calls)
                            trace["tokens_in"] += usage.get("input_tokens", 0)
                            trace["tokens_out"] += usage.get("output_tokens", 0)
                    if isinstance(latest, AIMessage) and not latest.tool_calls:
                        answer = latest.text
                    if not persistent and latest.content:
                        yield latest.text.strip() + "\n"
                if persistent:
                    if not answer:
                        trace["failed"] = True
                    yield (answer or "这次没有生成可用回答。") + "\n"
            except Exception as exc:
                trace["failed"] = True
                logger.error("[agent]执行失败：%s", type(exc).__name__)
                yield "这次查询出了点问题，请稍后重试。\n"
            finally:
                if not persistent:
                    self.checkpointer.delete_thread(key)


def main():
    parser = argparse.ArgumentParser(description="扫地机器人客服 Agent")
    parser.add_argument("--user", default=USER_ID, help="演示用户标识")
    parser.add_argument("--thread", default="demo", help="会话标识")
    parser.add_argument("--memory-dir", help="SQLite 存储目录")
    parser.add_argument("--query", help="执行单次请求并退出")
    args = parser.parse_args()
    with ReactAgent(memory_dir=args.memory_dir) as agent:
        if args.query is not None:
            for chunk in agent.execute_stream(args.query, user_id=args.user, thread_id=args.thread):
                print(chunk, end="", flush=True)
            return
        print(HELP)
        while True:
            try:
                query = input("你 > ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if query in {"/退出", "exit"}:
                break
            if query:
                for chunk in agent.execute_stream(query, user_id=args.user, thread_id=args.thread):
                    print(chunk, end="", flush=True)


if __name__ == "__main__":
    main()
