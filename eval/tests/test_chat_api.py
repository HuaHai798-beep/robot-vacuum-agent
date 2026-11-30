"""HTTP contract with a real local checkpoint and a deterministic chat model."""

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _harness import run_all
from test_memory_isolation import RecallModel


def test_chat_reuses_checkpoint_and_maps_failures():
    from api.server import app, logger

    with TemporaryDirectory() as tmp, patch.dict(
        os.environ, DEEPSEEK_API_KEY="offline", DASHSCOPE_API_KEY="offline",
        AGENT_USER_ID="api-test", AGENT_API_MEMORY_DIR=tmp,
    ), patch("agent.react_agent.build_chat_model", return_value=RecallModel()):
        with TestClient(app) as client:
            with patch.object(type(app.state.agent.agent), "stream",
                              side_effect=AssertionError("health must not call the Agent")) as stream:
                ready = client.get("/health")
            stream.assert_not_called()
            assert ready.status_code == 200 and ready.json() == {"status": "ok"}
            first = client.post("/chat", json={
                "message": "本轮咨询的临时代号是松果七号。", "thread_id": "first",
            })
            assert first.status_code == 200 and first.json()["thread_id"] == "first"
            for thread, expected in (("first", "松果七号"), ("second", "未知代号")):
                response = client.post("/chat", json={
                    "message": "刚才是什么代号？", "thread_id": thread,
                })
                assert response.status_code == 200 and response.json()["answer"] == expected

            invalid = client.post("/chat", json={"message": " ", "thread_id": "first"})
            assert invalid.status_code == 422
            assert client.post("/chat", json={
                "message": "查询", "thread_id": "first", "user_id": "other",
            }).status_code == 422

            with patch.object(type(app.state.agent.agent), "stream",
                              side_effect=RuntimeError("fixture-provider-error")), patch.object(
                                  logger, "info", wraps=logger.info
                              ) as access_log:
                failure = client.post("/chat", json={"message": "查询", "thread_id": "first"})
            assert failure.status_code == 503
            assert failure.json() == {"detail": "客服暂不可用，请稍后重试。"}
            request_ids = [response.headers["X-Request-ID"] for response in (ready, first, invalid, failure)]
            assert len(set(request_ids)) == 4 and all(request_ids)
            assert any(call.args[1:5] == (request_ids[-1], "POST", "/chat", 503)
                       for call in access_log.call_args_list)


if __name__ == "__main__":
    sys.exit(run_all(globals()))
