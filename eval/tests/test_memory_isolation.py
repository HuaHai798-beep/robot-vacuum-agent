"""SQLite checkpoint and profile isolation through the same entry point as the CLI.

Model responses in these tests are deterministic. run_memory_eval.py --live exercises
the real provider, knowledge base and process restart separately.
"""
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import run_all
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class RecallModel(BaseChatModel):
    @property
    def _llm_type(self):
        return "memory-isolation-fixture"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, **kwargs):
        recalled = any(isinstance(m, HumanMessage) and "松果七号" in m.content for m in messages)
        msg = AIMessage(content="松果七号" if recalled else "未知代号")
        return ChatResult(generations=[ChatGeneration(message=msg)])


def ask(agent, question, user, thread):
    return "".join(agent.execute_stream(question, user_id=user, thread_id=thread)).strip()


def test_checkpoint_recovers_and_scopes_history():
    # Existing module-level provider constructors require credentials even for
    # local tools. Use placeholders; only RecallModel receives chat requests.
    with patch.dict(os.environ, DEEPSEEK_API_KEY="offline", DASHSCOPE_API_KEY="offline"):
        from agent.react_agent import ReactAgent
        with TemporaryDirectory() as tmp, patch("agent.react_agent.build_chat_model", return_value=RecallModel()):
            with ReactAgent(memory_dir=tmp) as first:
                ask(first, "本轮咨询的临时代号是松果七号。", "user:a", "b")
            with ReactAgent(memory_dir=tmp) as second:
                assert ask(second, "刚才是什么代号？", "user:a", "b") == "松果七号"
                assert ask(second, "刚才是什么代号？", "user:a", "new") == "未知代号"
                assert ask(second, "刚才是什么代号？", "user", "a:b") == "未知代号"
                assert ask(second, "刚才是什么代号？", "bob", "b") == "未知代号"


def test_shared_device_alias_is_owner_scoped():
    with patch.dict(os.environ, DEEPSEEK_API_KEY="offline", DASHSCOPE_API_KEY="offline"):
        from agent.react_agent import ReactAgent
        with TemporaryDirectory() as tmp, patch("agent.react_agent.build_chat_model", return_value=RecallModel()):
            with ReactAgent(memory_dir=tmp) as agent:
                ask(agent, "/记住 客厅 型号 A137", "alice", "s")
                ask(agent, "/记住 客厅 型号 B022", "bob", "s")
                assert "A137" in ask(agent, "/查看 客厅", "alice", "new")
                ask(agent, "/忘记 客厅", "alice", "new")
                assert "A137" not in ask(agent, "/查看 客厅", "alice", "s")
                assert "B022" in ask(agent, "/查看 客厅", "bob", "s")


def test_generic_maintenance_reaches_graph_without_a_profile():
    # MEM07: the phrase "这台" used to intercept the whole turn, leaving no
    # checkpoint for a later conversational recall.
    with patch.dict(os.environ, DEEPSEEK_API_KEY="offline", DASHSCOPE_API_KEY="offline"):
        from agent.react_agent import ReactAgent
        with TemporaryDirectory() as tmp, patch("agent.react_agent.build_chat_model", return_value=RecallModel()):
            with ReactAgent(memory_dir=tmp) as agent:
                question = "这台机器的滤网叫松果七号。滤网能用洗涤剂清洗吗？"
                assert ask(agent, question, "alice", "s") == "松果七号"
                assert question in ask(agent, "/历史", "alice", "s")


if __name__ == "__main__":
    sys.exit(run_all(globals()))
