"""Run Studio and the user's official Claude Code UI on loopback."""
import asyncio
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import sys
import webbrowser

from terminado import SingleTermManager, TermSocket
from tornado.httpserver import HTTPServer
from tornado.netutil import bind_sockets
from tornado.web import Application


class StudioSocket(TermSocket):
    def check_origin(self, origin):
        return origin in {"http://127.0.0.1:8788", "http://localhost:8788"}

    def prepare(self):
        if not self.check_origin(self.request.headers.get("Origin")):
            self.set_status(403)
            self.finish()


async def main():
    config = {"mcpServers": {"franklin": {"command": str(Path(".venv/bin/franklin-mcp").absolute())}}}
    chat_command = [
        "claude", "--mcp-config", json.dumps(config), "--append-system-prompt",
        "For Franklin design requests, read DESIGN-PROMPT.txt and use the franklin MCP tools.",
    ]
    if not shutil.which("claude"):
        chat_command = ["printf", "%s\n", "Install Claude Code from https://code.claude.com/docs/en/setup and restart Studio."]
    manager = SingleTermManager(shell_command=chat_command)
    login_command = ["claude", "auth", "login", "--claudeai"]
    login = SingleTermManager(shell_command=login_command if shutil.which("claude") else chat_command)
    token = secrets.token_urlsafe(32)
    sockets = bind_sockets(0, "127.0.0.1")
    port = sockets[0].getsockname()[1]
    server = HTTPServer(Application([
        ("/" + token, StudioSocket, {"term_manager": manager}),
        ("/" + token + "/login", StudioSocket, {"term_manager": login}),
    ]))
    server.add_sockets(sockets)
    env = dict(os.environ, FRANKLIN_CLAUDE_SOCKET=f"ws://127.0.0.1:{port}/{token}")
    if Path("studio-update.py").is_file():
        env["FRANKLIN_STUDIO_UPDATE_PARENT"] = str(os.getpid())
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-c", "from physical_agent.harness_gate import get_and_acknowledge; "
        "get_and_acknowledge(); from physical_agent.cli import main; main()",
        "--workspace", ".", "design-studio", "--host", "127.0.0.1", "--port", "8788",
        "--empty", "--no-browser", env=env,
    )
    try:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, lambda: proc.terminate() if proc.returncode is None else None)
        restart = False

        def request_restart():
            nonlocal restart
            restart = True
            if proc.returncode is None:
                proc.terminate()

        loop.add_signal_handler(signal.SIGUSR1, request_restart)
        for _ in range(120):
            if proc.returncode is not None:
                return proc.returncode
            try:
                _, writer = await asyncio.open_connection("127.0.0.1", 8788)
            except OSError:
                await asyncio.sleep(0.25)
                continue
            writer.close()
            await writer.wait_closed()
            url = "http://127.0.0.1:8788/studio?mode=ai"
            print(f"Open {url} to use Studio AI.", flush=True)
            if os.environ.get("FRANKLIN_AFTER_UPDATE") != "1":
                webbrowser.open(url)
            break
        code = await proc.wait()
        return 75 if restart else code
    finally:
        server.stop()
        await asyncio.gather(manager.shutdown(), login.shutdown())
        if proc.returncode is None:
            proc.terminate()
            await proc.wait()


if __name__ == "__main__":
    code = asyncio.run(main())
    if code == 75:
        os.environ["FRANKLIN_AFTER_UPDATE"] = "1"
        os.execv(sys.executable, [sys.executable, *sys.argv])
    sys.exit(code)
