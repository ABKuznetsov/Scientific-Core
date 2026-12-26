"""Experimental HTTP transport for a trusted scheduler endpoint."""
from base64 import b64decode, b64encode
from http.client import HTTPConnection, HTTPSConnection
import json
from urllib.parse import quote, urlsplit

from ..identity.keys import _check_identifier
from .remote import SchedulerAdapter, SchedulerObservation


def http_scheduler(endpoint, *, timeout=10, policy=None, max_response_bytes=16 * 1024 * 1024):
    """Build a scheduler adapter for an operation-specific HTTP(S) endpoint."""
    if type(max_response_bytes) is not int or max_response_bytes < 1:
        raise ValueError("Expected a positive response limit.")
    if policy is not None:
        policy.require(endpoint)
    url = urlsplit(endpoint)
    if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
            or url.query or url.fragment):
        raise ValueError("Expected an HTTP(S) endpoint without credentials, query or fragment.")
    connection = HTTPSConnection if url.scheme == "https" else HTTPConnection
    base = url.path.rstrip("/")

    def exchange(method, token, body=None):
        _check_identifier(token, "Dispatch ID")
        client = connection(url.hostname, url.port, timeout=timeout)
        if policy is not None:
            policy._bind_connection(client)
        try:
            client.request(method, base + "/" + quote(token, safe=""), body=body,
                           headers={"Content-Type": "application/json"})
            response = client.getresponse()
            if response.status not in range(200, 300):
                raise ConnectionError(f"Scheduler returned HTTP {response.status}")
            declared = response.getheader("Content-Length")
            if declared is not None and not 0 <= int(declared) <= max_response_bytes:
                raise ValueError("Scheduler response exceeds the configured limit.")
            data = response.read(max_response_bytes + 1)
            if len(data) > max_response_bytes:
                raise ValueError("Scheduler response exceeds the configured limit.")
            if declared is not None and len(data) != int(declared):
                raise ConnectionError("Incomplete scheduler response.")
            return data
        finally:
            client.close()

    def dispatch(token, payload, inputs):
        def encode(data):
            return b64encode(data).decode("ascii")
        exchange("PUT", token, json.dumps({"payload": encode(payload), "inputs": [encode(x) for x in inputs]}))

    def observe(token):
        record = json.loads(exchange("GET", token))
        if "output" in record:
            record["output"] = b64decode(record["output"], validate=True)
        return SchedulerObservation(**record)

    return SchedulerAdapter(dispatch, observe)
