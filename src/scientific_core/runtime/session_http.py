"""Trusted loopback HTTP profile for SessionStore."""
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from ..identity.keys import _check_identifier
from .session import SessionConflict, SessionSnapshot


def session_server(store, port=0, *, max_checkpoint_bytes=16 * 1024 * 1024):
    """Create a loopback-only server; caller owns serve_forever, shutdown and close."""
    if type(max_checkpoint_bytes) is not int or max_checkpoint_bytes <= 0:
        raise ValueError("Expected a positive checkpoint limit.")

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, payload=b"", generation=None):
            self.send_response(status)
            if generation is not None:
                self.send_header("Session-Generation", str(generation))
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def session_name(self):
            if not self.path.startswith("/sessions/"):
                raise ValueError("Invalid path.")
            name = self.path[len("/sessions/"):]
            _check_identifier(name, "Session")
            return name

        def do_GET(self):
            try:
                snapshot = store.load(self.session_name())
            except KeyError:
                return self.reply(404)
            except ValueError:
                return self.reply(400)
            self.reply(200, snapshot.checkpoint, snapshot.generation)

        def do_PUT(self):
            try:
                length = int(self.headers["Content-Length"])
                if length < 0 or length > max_checkpoint_bytes:
                    return self.reply(413)
                name = self.session_name()
                expected = int(self.headers["Session-Generation"])
                payload = self.rfile.read(length)
                if len(payload) != length:
                    return self.reply(400)
                generation = store.publish(name, self.headers["Write-ID"], expected, payload)
            except SessionConflict:
                return self.reply(409)
            except (TypeError, ValueError, KeyError, IndexError, AttributeError, FileNotFoundError):
                return self.reply(400)
            self.reply(200, generation=generation)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


class SessionClient:
    def __init__(self, port, *, timeout=10):
        self.port = port
        self.timeout = timeout

    def _exchange(self, method, name, payload=None, headers=None):
        _check_identifier(name, "Session")
        connection = HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
        try:
            connection.request(method, "/sessions/" + name, body=payload, headers=headers or {})
            response = connection.getresponse()
            body = response.read()
            if response.status == 409:
                raise SessionConflict("Conflicting session update.")
            if response.status == 404:
                raise KeyError(name)
            if response.status in (400, 413):
                raise ValueError(f"Invalid session request (HTTP {response.status}).")
            if response.status != 200:
                raise ConnectionError(f"Session service returned HTTP {response.status}.")
            return SessionSnapshot(int(response.getheader("Session-Generation")), body)
        finally:
            connection.close()

    def load(self, name):
        return self._exchange("GET", name)

    def publish(self, name, write_id, expected, checkpoint):
        _check_identifier(write_id, "Write ID")
        if type(expected) is not int or expected < 0 or type(checkpoint) is not bytes:
            raise ValueError("Expected a nonnegative generation and immutable checkpoint bytes.")
        return self._exchange("PUT", name, checkpoint, {"Session-Generation": str(expected),
                                                        "Write-ID": write_id}).generation
