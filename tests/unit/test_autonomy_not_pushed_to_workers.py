"""Changing the project's autonomy governs Orbital's own agent only
(2026-12-09). Before, ``AgentManager.update_autonomy`` also pushed the preset
onto every live Claude Code / Codex worker of the project, so a worker that
happened to be running switched filtering while the next one spawned did not.
"""

from unittest.mock import MagicMock

from agent_os.agent.prompt_builder import Autonomy
from agent_os.daemon_v2.autonomy import AutonomyInterceptor


def test_update_autonomy_leaves_running_workers_alone():
    from agent_os.daemon_v2.agent_manager import AgentManager, ProjectHandle
    sub = MagicMock()
    mgr = AgentManager(project_store=MagicMock(), ws_manager=MagicMock(),
                       sub_agent_manager=sub, activity_translator=MagicMock(),
                       process_manager=MagicMock())
    interceptor = AutonomyInterceptor(Autonomy.HANDS_OFF, MagicMock(), "proj-1")
    mgr._handles[("proj-1", "s1")] = ProjectHandle(
        session=MagicMock(), loop=MagicMock(), provider=MagicMock(),
        registry=MagicMock(), context_manager=MagicMock(),
        interceptor=interceptor, task=MagicMock())

    assert mgr.update_autonomy("proj-1", Autonomy.SUPERVISED) is True
    # Orbital's own agent follows the project …
    assert interceptor.should_intercept({"name": "shell", "arguments": {"command": "ls"}})
    # … and nothing reaches the workers.
    assert not [c for c in sub.method_calls if "autonomy" in c[0]]


def test_no_worker_transport_can_take_an_autonomy_push():
    from agent_os.agent.transports.acp_sdk_transport import ACPSDKTransport
    from agent_os.agent.transports.codex_transport import CodexTransport
    from agent_os.agent.transports.sdk_transport import SDKTransport
    from agent_os.daemon_v2.sub_agent_manager import SubAgentManager
    for cls in (SDKTransport, CodexTransport, ACPSDKTransport):
        assert not hasattr(cls, "update_autonomy"), cls.__name__
    assert not hasattr(SubAgentManager, "update_sub_agent_autonomy")
