"""In-memory ring buffers of live ECG and WebSocket fan-out to dashboards."""
import asyncio
from collections import deque
from typing import Dict, List, Set, Tuple

import numpy as np
from fastapi import WebSocket


class Stream:
    def __init__(self, fs: int, keep_s: int = 60):
        self.fs = fs
        self.buf: deque = deque(maxlen=fs * keep_s)
        self.index = 0          # total samples received (absolute sample number)
        self.last_analysis = 0  # sample index of the last analysis

    def push(self, samples: List[float]) -> int:
        start = self.index
        self.buf.extend(float(v) for v in samples)
        self.index += len(samples)
        return start

    def due(self, every_s: int, window_s: int) -> bool:
        return self.index - self.last_analysis >= every_s * self.fs and len(self.buf) >= window_s * self.fs

    def window(self, window_s: int) -> np.ndarray:
        self.last_analysis = self.index
        return np.fromiter(self.buf, dtype=float)[-window_s * self.fs:]

    def recent(self, seconds: int) -> Tuple[int, List[float]]:
        data = list(self.buf)[-seconds * self.fs:]
        return self.index - len(data), data


class LiveHub:
    def __init__(self):
        self.streams: Dict[str, Stream] = {}
        self.subs: Dict[str, Set[WebSocket]] = {}

    def stream(self, pid: str, fs: int) -> Stream:
        s = self.streams.get(pid)
        if s is None or s.fs != fs:
            s = self.streams[pid] = Stream(fs)
        return s

    def subscribe(self, pid: str, ws: WebSocket):
        self.subs.setdefault(pid, set()).add(ws)

    def unsubscribe(self, pid: str, ws: WebSocket):
        self.subs.get(pid, set()).discard(ws)

    async def publish(self, pid: str, msg: dict):
        dead = []
        for ws in list(self.subs.get(pid, ())):
            try:
                await asyncio.wait_for(ws.send_json(msg), timeout=2)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.unsubscribe(pid, ws)


hub = LiveHub()
