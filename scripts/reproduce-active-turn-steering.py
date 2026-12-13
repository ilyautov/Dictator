import asyncio
import json
import threading
from unittest.mock import MagicMock, patch
from uuid import uuid4

from aiohttp import ClientTimeout, web
from aiohttp.test_utils import TestClient, TestServer

from agent.agent_runtime_helpers import apply_pending_steer_to_tool_results
from agent.interrupt_control import InterruptControlMixin
from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter

GUIDANCE = "QA228 stop after step one"
USAGE = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
TEST_KEY = "qa228-local-fixture-key"


class BufferedGuidance(InterruptControlMixin):
    pass


class ClosingGuidance(BufferedGuidance):
    def __init__(self):
        self._pending_steer_lock = threading.RLock()
        self._pending_steer = None
        self.closed = False

    def steer(self, text, *, ticket=None):
        with self._pending_steer_lock:
            if self.closed:
                return False
            return super().steer(text, ticket=ticket)

    def _drain_leftover_steer(self):
        with self._pending_steer_lock:
            self.closed = True
            return super()._drain_leftover_steer()


class ScriptedAgent:
    def __init__(self, boundary="tool", *, seal=False):
        self.mailbox = ClosingGuidance() if seal else BufferedGuidance()
        self.ready = threading.Event()
        self.release = threading.Event()
        self.boundary = boundary
        self.tool_steps = []
        self.deliveries = []
        self.agent = MagicMock()
        self.agent.session_prompt_tokens = 0
        self.agent.session_completion_tokens = 0
        self.agent.session_total_tokens = 0
        self.agent.session_id = "qa228-session"
        self.agent._memory_manager = None
        self.agent.run_conversation.side_effect = self.run
        self.agent.steer.side_effect = self.mailbox.steer

    def run(self, **kwargs):
        self.tool_steps.append("first")
        if self.boundary == "after-drain":
            pending = self.mailbox._drain_leftover_steer()
            self.ready.set()
            if not self.release.wait(10):
                raise RuntimeError("the fixture did not release the finalizer")
            return {"final_response": "first step complete", "pending_steer": pending}
        self.ready.set()
        if not self.release.wait(10):
            raise RuntimeError("the fixture did not release the tool")
        if self.boundary == "before-drain":
            return {"final_response": "first step complete",
                    "pending_steer": self.mailbox._drain_leftover_steer()}
        transcript = [{"role": "tool", "tool_call_id": "slow-fixture", "content": "first step complete"}]
        apply_pending_steer_to_tool_results(self.mailbox, transcript, 1)
        self.deliveries.extend(msg["content"] for msg in transcript if msg["role"] == "user")
        if not any(GUIDANCE in msg for msg in self.deliveries):
            self.tool_steps.append("second")
        return {"final_response": "done"}


def environment():
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={"key": TEST_KEY}))
    app = web.Application()
    app.router.add_post("/v1/chat/completions", adapter._handle_chat_completions)
    app.router.add_post("/v1/runs", adapter._handle_runs)
    app.router.add_get("/v1/runs/{run_id}", adapter._handle_get_run)
    app.router.add_post("/v1/runs/{run_id}/steer", adapter._handle_steer_run)
    return adapter, TestClient(TestServer(app), timeout=ClientTimeout(total=15),
                               headers={"Authorization": f"Bearer {TEST_KEY}"})


async def require_running(agent):
    if not await asyncio.to_thread(agent.ready.wait, 5):
        raise AssertionError("scripted agent did not reach the running tool")


async def complete(client, run_id):
    for _ in range(100):
        response = await client.get(f"/v1/runs/{run_id}")
        state = await response.json()
        if state.get("status") not in {"queued", "running", "started"}:
            assert state.get("status") == "completed", state
            return state
        await asyncio.sleep(0.025)
    raise AssertionError(f"run {run_id} did not complete")


async def existing_dictator_transport():
    adapter, client = environment()
    fixture = ScriptedAgent()

    async def scripted_completion(*, agent_ref, **kwargs):
        agent_ref[0] = fixture.agent
        return await asyncio.to_thread(fixture.run), USAGE

    async with client:
        with patch.object(adapter, "_run_agent", side_effect=scripted_completion):
            response = await client.post("/v1/chat/completions", headers={"X-Hermes-Session-Key": "qa228"},
                                         json={"model": "hermes-agent", "stream": True,
                                               "messages": [{"role": "user", "content": "Run two fixture steps"}]})
            try:
                assert response.status == 200, await response.text()
                await require_running(fixture)
                first_chunk = await response.content.readline()
                completion_id = json.loads(first_chunk.decode().removeprefix("data: "))["id"]
                assert completion_id.startswith("chatcmpl-"), completion_id
                steer = await client.post(f"/v1/runs/{completion_id}/steer", json={"input": GUIDANCE})
                payload = await steer.json()
                assert steer.status == 409, payload
                assert payload["error"]["code"] == "run_not_accepting_steer", payload
                fixture.agent.steer.assert_not_called()
                print("Dictator chat-completion ID: HTTP 409 run_not_accepting_steer", flush=True)
            finally:
                fixture.release.set()
                await response.read()


async def run_transport(boundary, *, seal=False):
    adapter, client = environment()
    fixture = ScriptedAgent(boundary, seal=seal)
    session_id = f"qa228-{uuid4().hex}"
    fixture.agent.session_id = session_id
    async with client:
        with patch.object(adapter, "_create_agent", return_value=fixture.agent):
            response = await client.post("/v1/runs", json={"input": "Run two fixture steps",
                                                          "session_id": session_id})
            payload = await response.json()
            assert response.status == 202, payload
            run_id = payload["run_id"]
            try:
                await require_running(fixture)
                steer = await client.post(f"/v1/runs/{run_id}/steer", json={"input": GUIDANCE})
                steer_payload = await steer.json()
                if seal and boundary == "after-drain":
                    assert steer.status == 409, steer_payload
                    assert steer_payload["error"]["code"] == "steer_not_accepted", steer_payload
                else:
                    assert steer.status == 200, steer_payload
                    assert steer_payload["accepted"] is True
                assert fixture.deliveries == []
            finally:
                fixture.release.set()
            done = await complete(client, run_id)
            fixture.agent.steer.assert_called_once_with(GUIDANCE)
            if boundary == "before-drain":
                assert fixture.deliveries == [], fixture.deliveries
                assert done["pending_steer"] == GUIDANCE, done
                prefix = "Sealed final drain" if seal else "Finish boundary"
                print(f"{prefix}: accepted guidance returned once as pending_steer", flush=True)
            elif boundary == "tool":
                assert fixture.tool_steps == ["first"], fixture.tool_steps
                assert len(fixture.deliveries) == 1 and fixture.deliveries[0].count(GUIDANCE) == 1, fixture.deliveries
                assert not done.get("pending_steer"), done
                print("Run API: guidance applied once after the first tool; second step skipped", flush=True)
            else:
                assert fixture.deliveries == [], fixture.deliveries
                assert not done.get("pending_steer"), done
                if seal:
                    assert fixture.mailbox._drain_leftover_steer() is None
                    followup = ScriptedAgent()
                    followup.agent.session_id = session_id
                    followup.release.set()
                    with patch.object(adapter, "_create_agent", return_value=followup.agent):
                        queued = await client.post("/v1/runs", json={"input": GUIDANCE, "session_id": session_id})
                        queued_payload = await queued.json()
                        assert queued.status == 202, queued_payload
                        await complete(client, queued_payload["run_id"])
                    assert followup.agent.run_conversation.call_count == 1
                    assert followup.agent.run_conversation.call_args.kwargs["user_message"] == GUIDANCE
                    assert followup.agent.run_conversation.call_args.kwargs["task_id"] == session_id
                    print("Sealed final drain: HTTP 409, then one follow-up with the original text", flush=True)
                else:
                    assert fixture.mailbox._drain_leftover_steer() == GUIDANCE
                    print("Late window: HTTP 200, but the guidance is stranded after the final drain", flush=True)
            after = await client.post(f"/v1/runs/{run_id}/steer", json={"input": GUIDANCE})
            assert after.status == 409, await after.text()
            fixture.agent.steer.assert_called_once_with(GUIDANCE)


async def main():
    await existing_dictator_transport()
    await run_transport("tool")
    await run_transport("before-drain")
    await run_transport("after-drain")
    await run_transport("before-drain", seal=True)
    await run_transport("after-drain", seal=True)


if __name__ == "__main__":
    asyncio.run(main())
