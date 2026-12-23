"""Bounded local decisions for repeated Responses tool outputs, never cache-hit claims."""

import asyncio
import hashlib
import json
import re
import secrets

from contextflux.core.tool_outputs import CALLS, OUTPUTS


class PrefixTracker:
    """Remember only keyed item digests and the original minification decision."""

    def __init__(self, capacity: int = 8192):
        self._salt = secrets.token_bytes(32)
        self._locks = [asyncio.Lock() for _ in range(32)]
        self._decisions: dict[bytes, bool] = {}
        self.capacity = capacity

    def digest(self, *values: object) -> bytes:
        data = json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode()
        return hashlib.blake2b(data, key=self._salt, digest_size=24).digest()

    def lock(self, scope: bytes) -> asyncio.Lock:
        return self._locks[scope[0] % len(self._locks)]

    def protect(self, scope: bytes, items: list[dict]) -> None:
        """A stateful request can later be replayed as explicit history."""
        for item in items:
            if len(self._decisions) >= self.capacity:
                break
            if item.get("type") in OUTPUTS:
                self._decisions.setdefault(self.digest(scope.hex(), item), False)

    def plan(self, scope: bytes, items: list[dict], indices: list[int]):
        """Only first-seen trailing results are fresh. Reproduce prior choices on retries."""
        boundary = len(items)
        while boundary and items[boundary - 1].get("type") in (*CALLS, *OUTPUTS):
            boundary -= 1
        fresh, replay = {}, []
        for i in indices:
            key = self.digest(scope.hex(), items[i])
            if key in self._decisions:
                if self._decisions[key]:
                    replay.append(i)
            elif len(self._decisions) < self.capacity:
                # Reserve without eviction. Cancellation or rejection leaves a protected item.
                self._decisions[key] = False
                if i >= boundary:
                    fresh[i] = key
        return fresh, replay

    def remember(self, fresh: dict[int, bytes], before: list[dict], after: list[dict]) -> None:
        for index, key in fresh.items():
            self._decisions[key] = before[index] != after[index]


def _values(text: str, offset: int):
    """Locate value spans at one level of an already validated JSON object or array."""
    decoder = json.JSONDecoder()
    obj = text[offset] == "{"
    offset += 1
    index = 0
    while True:
        offset = re.compile(r"[\s,]*").match(text, offset).end()
        if text[offset] in "]}":
            return
        key = index
        if obj:
            key, offset = decoder.raw_decode(text, offset)
            offset = re.compile(r"\s*:\s*").match(text, offset).end()
        _, end = decoder.raw_decode(text, offset)
        yield key, offset, end
        offset = end
        index += 1


def _preserve_escapes(encoded: str, before: str, after: str) -> str:
    """Delete only removed whitespace, retaining even noncanonical outer JSON escapes."""
    if encoded == json.dumps(before, ensure_ascii=False):
        return json.dumps(after, ensure_ascii=False)
    start = pos = 1
    target = 0
    pieces = ['"']
    for char in before:
        if encoded.startswith("\\u", pos):
            end = pos + (12 if ord(char) > 0xFFFF else 6)
        else:
            end = pos + (2 if encoded[pos] == "\\" else 1)
        if target < len(after) and char == after[target]:
            target += 1
        elif char in " \t\r\n":
            pieces.append(encoded[start:pos])
            start = end
        else:
            raise ValueError("Unexpected replacement")
        pos = end
    pieces.append(encoded[start:])
    return "".join(pieces)


def splice_outputs(raw: bytes, original: dict, candidate: dict) -> bytes:
    """Rewrite only selected string spans. Preserve even the outer JSON wire formatting."""
    text = raw.decode()
    start = next(i for k, i, _ in _values(text, len(text) - len(text.lstrip())) if k == "input")
    pieces = []
    cursor = 0
    for i, position, _ in _values(text, start):
        item = candidate["input"][i]
        if item is original["input"][i]:
            continue
        left, right = next((a, b) for k, a, b in _values(text, position) if k == "output")
        replacement = item["output"]
        before = original["input"][i]["output"]
        if isinstance(replacement, list):
            # The verified two-block forms change only the second block's text.
            second = next(a for k, a, _ in _values(text, left) if k == 1)
            left, right = next((a, b) for k, a, b in _values(text, second) if k == "text")
            replacement = replacement[1]["text"]
            before = before[1]["text"]
        pieces.extend((text[cursor:left], _preserve_escapes(text[left:right], before, replacement)))
        cursor = right
    pieces.append(text[cursor:])
    result = "".join(pieces).encode()
    if len(result) >= len(raw) or json.loads(result) != candidate:
        raise ValueError("Invalid optimized request")
    return result
