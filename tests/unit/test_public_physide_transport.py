from http.client import HTTPConnection
from http.cookies import SimpleCookie

from physical_agent.hardware.app import run_studio


def test_hosted_http_redirect_and_secure_session_cookie(tmp_path):
    studio = run_studio(tmp_path, port=0, open_browser=False, block=False, empty=True)
    server = studio["server"]
    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    forwarded = {"Host": "physide.org", "CF-Connecting-IP": "192.0.2.1"}
    try:
        connection.request("GET", "/drones?view=top", headers={
            **forwarded, "X-Forwarded-Proto": "http",
        })
        response = connection.getresponse()
        assert response.status == 308
        assert response.getheader("Location") == "https://physide.org/drones?view=top"
        response.read()

        session_ids = []
        for _ in range(2):
            connection.request("GET", "/api/session", headers={
                **forwarded, "X-Forwarded-Proto": "https",
            })
            response = connection.getresponse()
            assert response.status == 200
            assert response.getheader("Cache-Control") == "no-store"
            assert response.getheader("Strict-Transport-Security") == "max-age=604800"
            assert response.getheader("X-Content-Type-Options") == "nosniff"
            cookie = SimpleCookie(response.getheader("Set-Cookie"))["franklin_sid"]
            assert cookie["secure"] and cookie["httponly"] and cookie["samesite"] == "Lax"
            session_ids.append(cookie.value)
            response.read()
        assert session_ids[0] != session_ids[1]
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
