"""Identity of a locally supplied release artifact."""

from dataclasses import dataclass
from hashlib import sha256

from ..identity import ContentFingerprint
from ..identity.keys import _check_identifier


@dataclass(frozen=True, slots=True)
class Release:
    provider_id: str
    version: str
    digest: ContentFingerprint

    def __post_init__(self):
        _check_identifier(self.provider_id, "Provider ID")
        _check_identifier(self.version, "Release version")
        if type(self.digest) is not ContentFingerprint:
            raise TypeError("Expected release fingerprint.")

    def verify(self, artifact: bytes):
        if self.digest != ContentFingerprint("raw-bytes-v1", sha256(artifact).hexdigest()):
            raise ValueError("Release artifact fingerprint mismatch.")
