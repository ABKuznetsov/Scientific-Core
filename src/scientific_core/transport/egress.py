"""Host-owned allowlist for the experimental HTTP adapters."""
from dataclasses import dataclass
from ipaddress import ip_address, ip_network
import socket
from urllib.parse import urlsplit


@dataclass(frozen=True, slots=True)
class EgressPolicy:
    endpoints: frozenset[str] = frozenset()
    max_download_bytes: int = 64 * 1024 * 1024

    allowed_networks: frozenset | None = None

    def __post_init__(self):
        if isinstance(self.endpoints, str):
            raise TypeError("Expected a collection of exact endpoint URLs.")
        endpoints = frozenset(self.endpoints)
        for endpoint in endpoints:
            url = urlsplit(endpoint)
            if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
                    or url.fragment or not isinstance(endpoint, str)):
                raise ValueError("Expected an absolute HTTP(S) endpoint without credentials or fragment.")
        if type(self.max_download_bytes) is not int or self.max_download_bytes < 0:
            raise ValueError("Invalid download budget.")
        object.__setattr__(self, "endpoints", endpoints)
        if self.allowed_networks is not None:
            if isinstance(self.allowed_networks, str):
                raise TypeError("Expected a collection of IP networks.")
            networks = frozenset(ip_network(value) for value in self.allowed_networks)
            object.__setattr__(self, "allowed_networks", networks)

    def require(self, endpoint):
        if endpoint not in self.endpoints:
            raise PermissionError("Endpoint is outside the configured egress policy.")

    def _bind_connection(self, client):
        if self.allowed_networks is not None:
            # http.client keeps the original host for Host, TLS SNI and validation.
            client._create_connection = self._connect_resolved

    def _connect_resolved(self, address, timeout, source_address):
        host, port = address
        records = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP)
        candidates = []
        for family, kind, proto, _, sockaddr in records:
            if family not in (socket.AF_INET, socket.AF_INET6):
                continue
            ip = ip_address(sockaddr[0])
            if any(ip in network for network in self.allowed_networks):
                candidates.append((family, kind, proto, sockaddr))
        if not candidates:
            raise PermissionError("No resolved address is permitted by the egress policy.")
        last_error = None
        for family, kind, proto, sockaddr in candidates:
            sock = socket.socket(family, kind, proto)
            try:
                sock.settimeout(timeout)
                if source_address is not None:
                    sock.bind(source_address)
                sock.connect(sockaddr)
                return sock
            except OSError as error:
                sock.close()
                last_error = error
            except BaseException:
                sock.close()
                raise
        raise last_error
