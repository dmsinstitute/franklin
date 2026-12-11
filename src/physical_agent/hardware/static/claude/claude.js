(() => {
  const endpoint = document.currentScript.dataset.socket;
  const panel = document.querySelector("#aiChatRail");
  const heading = panel.querySelector(".ai-head");
  const controls = document.createElement("div");
  controls.style.cssText = "display:flex;flex-wrap:wrap;gap:.3rem;margin-top:.4rem";

  const login = document.createElement("button");
  login.type = "button";
  login.textContent = "Sign in with Google for Claude";
  login.title = "Choose Continue with Google on Anthropic’s sign-in page";
  login.className = "primary";

  const chat = document.createElement("button");
  chat.type = "button";
  chat.textContent = "Open Claude terminal";

  const back = document.createElement("button");
  back.type = "button";
  back.textContent = "Return to Studio chat";
  back.hidden = true;

  controls.append(login, chat, back);
  heading.querySelector("h2").after(controls);

  const view = document.createElement("div");
  view.style.cssText = "flex:1;min-height:0;overflow:hidden";
  view.hidden = true;
  panel.append(view);

  let terminal, socket, fit;
  const displays = new Map();
  login.onclick = () => connect(endpoint + "/login");
  chat.onclick = () => connect(endpoint);
  back.onclick = () => {
    if (socket) {
      socket.close();
      socket = null;
    }
    view.hidden = true;
    for (const [element, display] of displays) element.style.display = display;
    displays.clear();
    login.hidden = chat.hidden = false;
    back.hidden = true;
    document.querySelector("#aiChatInput").focus();
    document.dispatchEvent(new Event("studio-claude-login-closed"));
  };

  function connect(url) {
    for (const child of panel.children) {
      if (child === heading || child === view) continue;
      displays.set(child, child.style.display);
      child.style.display = "none";
    }
    login.hidden = chat.hidden = true;
    back.hidden = false;
    view.hidden = false;

    if (!terminal) {
      terminal = new Terminal({fontSize: 13, cursorBlink: true, screenReaderMode: true});
      fit = new FitAddon.FitAddon();
      terminal.loadAddon(fit);
      terminal.open(view);
      new ResizeObserver(() => {
        if (!view.hidden && view.clientWidth && view.clientHeight) fit.fit();
      }).observe(view);
      terminal.onResize(({rows, cols}) => send(["set_size", rows, cols]));
      terminal.onData(data => send(["stdin", data]));
    }
    terminal.reset();

    const connection = new WebSocket(url);
    socket = connection;
    connection.onopen = () => {
      if (socket !== connection) return;
      fit.fit();
      send(["set_size", terminal.rows, terminal.cols]);
      terminal.focus();
    };
    connection.onmessage = ({data}) => {
      if (socket !== connection) return;
      const [type, text] = JSON.parse(data);
      if (type === "stdout") terminal.write(text);
    };
    connection.onclose = () => {
      if (socket !== connection) return;
      socket = null;
      terminal.writeln("\r\nSelect Return to Studio chat to continue.");
      back.focus();
    };
  }

  function send(message) {
    if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(message));
  }
})();
