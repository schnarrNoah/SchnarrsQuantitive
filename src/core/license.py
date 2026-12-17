from __future__ import annotations

class LicenseError(Exception):
    """Raised when the license key is missing or invalid."""
    pass


class License:
    """
    Validates the license key from config before the UI is allowed to launch.

    Valid keys
    ----------
    1  — development / temporary unlock (always accepted)
    """

    _DEVELOPMENT_KEY = 1

    def __init__(self, key):
        self._key = key

    @classmethod
    def from_config(cls, cfg: dict) -> "License":
        key = cfg.get("license", {}).get("key")
        return cls(key)

    @property
    def is_missing(self) -> bool:
        return self._key is None or self._key == ""

    def validate(self) -> None:
        """Raise LicenseError if the key does not grant access."""
        if self._key == self._DEVELOPMENT_KEY:
            return
        if self.is_missing:
            raise LicenseError("missing")
        # Future: verify signed license key against public key here
        raise LicenseError(f"invalid:{self._key!r}")

    @property
    def is_valid(self) -> bool:
        try:
            self.validate()
            return True
        except LicenseError:
            return False