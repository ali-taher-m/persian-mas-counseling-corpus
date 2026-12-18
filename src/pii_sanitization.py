"""Heuristic Persian & Structured PII Sanitization Module."""
from __future__ import annotations

import argparse
import re
from typing import Tuple


class PersianPIIScrubber:
    """Redacts phone numbers, national IDs, emails, URLs, handles, and bank cards via regex rules."""

    PATTERNS = [
        ("PHONE", re.compile(r"\b(?:\+98|0098|0)?9\d{9}\b")),
        ("NATIONAL_ID", re.compile(r"\b\d{10}\b")),
        ("CARD", re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")),
        ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
        ("URL", re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)),
        ("HANDLE", re.compile(r"@[A-Za-z0-9_]{3,32}")),
    ]

    @classmethod
    def redact(cls, text: str) -> Tuple[str, int]:
        """Return redacted text and total number of structured PII redaction hits."""
        total = 0
        out = text
        for tag, rx in cls.PATTERNS:
            out, count = rx.subn(f"[{tag}]", out)
            total += count
        return out, total


def main() -> None:
    """CLI utility for heuristic Persian PII scrubbing."""
    parser = argparse.ArgumentParser(description="Heuristic Persian PII Scrubber")
    parser.add_argument("--text", default="Contact @example_user or user@example.com (ID 1234567890)")
    args = parser.parse_args()
    cleaned, hits = PersianPIIScrubber.redact(args.text)
    print(f"Redacted ({hits} hits): {cleaned}")


if __name__ == "__main__":
    main()
