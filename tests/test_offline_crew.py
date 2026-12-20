"""Exercise real CrewAI execution without calling a provider."""

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch


def test_offline_crew_produces_a_complete_report(tmp_path):
    # A dry run misses Crew.kickoff() and its deferred imports. Run in a child
    # so telemetry, storage, credentials and the network guard stay isolated.
    from scan import report
    from scan.roles import execution_order

    keys = ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "PROCESSOR_ARCHITECTURE")
    env = {key: os.environ[key] for key in keys if key in os.environ}
    for key in (
        "HOME",
        "USERPROFILE",
        "APPDATA",
        "LOCALAPPDATA",
        "TMP",
        "TEMP",
        "CREWAI_STORAGE_DIR",
    ):
        env[key] = str(tmp_path)
    env.update(
        OPENAI_API_KEY="sk-test",
        OPENAI_BASE_URL="https://scan.invalid/v1",
        CREWAI_DISABLE_TELEMETRY="true",
        CREWAI_TRACING_ENABLED="false",
        OTEL_SDK_DISABLED="true",
    )
    topic = "Choose a [test] plan"
    run = subprocess.run(
        [sys.executable, "-I", "-X", "utf8", str(Path(__file__).resolve()), topic],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    roles = list(execution_order())
    outputs = {
        role.task_name: f"Synthetic result {i} [high] [/]" for i, role in enumerate(roles, 1)
    }
    assert run.stdout == report.build(topic, outputs)
    for index, role in enumerate(roles, 1):
        assert f"[{index}/{len(roles)}] {role.section_title}" in run.stderr


def _run_offline():
    blocked: list[str] = []

    def deny_network(event, args):
        # Windows asyncio uses a loopback socket pair for its own event loop.
        if event == "socket.connect" and args[1][0] in ("127.0.0.1", "::1"):
            return
        if event.startswith(
            ("socket.connect", "socket.send", "socket.getaddr", "socket.gethostby")
        ):
            blocked.append(event)
            raise PermissionError("External network access is disabled")

    sys.addaudithook(deny_network)
    import httpx

    from scan import cli
    from scan.roles import execution_order

    total = len(list(execution_order()))
    sent = 0

    def reply(self, request):
        nonlocal sent
        sent += 1
        assert request.method == "POST" and request.url.path == "/v1/chat/completions"
        assert sent <= total
        text = f"Synthetic result {sent} [high] [/]"
        return httpx.Response(
            200,
            request=request,
            json={
                "id": f"chatcmpl-{sent}",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4o",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": f"Final Answer: {text}"},
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            },
        )

    with patch.object(httpx.HTTPTransport, "handle_request", reply):
        cli.main(["--no-search", "--model", "gpt-4o", sys.argv[1]])
    assert sent == total
    assert not blocked, blocked


if __name__ == "__main__":
    # appdirs otherwise queries the real Windows profile through the shell.
    with patch("appdirs.user_data_dir", return_value=str(Path.cwd())):
        _run_offline()
