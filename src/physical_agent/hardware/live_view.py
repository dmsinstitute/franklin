"""Short-lived, read-only Studio viewport invitations."""
import base64
import binascii
import json
import secrets
import threading
import time
from urllib.parse import urlsplit

_rooms = {}
_lock = threading.Lock()
_MAX_AGE = 90


def handle(handler, route):
    if route != "/api/live-view":
        return False
    if handler.command == "GET":
        with _lock:
            room = _rooms.get(handler.headers.get("X-View-Invite", ""))
            frame = room[2] if room and time.monotonic() - room[1] < _MAX_AGE else None
        if frame is None:
            handler._json({"error": "Invitation is inactive"}, 404)
        else:
            handler._send(frame, "image/jpeg")
        return True
    origin = handler.headers.get("Origin")
    if ((origin and urlsplit(origin).netloc != handler.headers.get("Host"))
            or handler.headers.get("Content-Type") != "application/json"):
        handler._json({"error": "Invalid request"}, 403)
        return True
    try:
        length = int(handler.headers.get("Content-Length", "0"))
        if not 0 < length <= 360000:
            raise ValueError
        data = json.loads(handler.rfile.read(length))
        if not isinstance(data, dict):
            raise ValueError
        stop = data.get("stop") is True
        frame = b"" if stop else base64.b64decode(data["frame"], validate=True)
        if not stop and not frame.startswith(b"\xff\xd8\xff"):
            raise ValueError
    except (KeyError, ValueError, TypeError, binascii.Error):
        handler._json({"error": "Invalid viewport frame"}, 400)
        return True
    owner = handler._studio().session_id
    now = time.monotonic()
    with _lock:
        for key in list(_rooms):
            if now - _rooms[key][1] >= _MAX_AGE:
                del _rooms[key]
        key = next((k for k,v in _rooms.items() if v[0] == owner), None)
        if stop:
            _rooms.pop(key, None)
        elif key or len(_rooms) < 48:
            key = key or secrets.token_urlsafe(32)
            _rooms[key] = (owner, now, frame)
        else:
            handler._json({"error": "All sharing slots are in use"}, 429)
            return True
    handler._json({"invite": None if stop else key})
    return True
