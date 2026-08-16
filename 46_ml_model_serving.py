"""Runnable reference implementation for Machine Learning Model Serving Infrastructure.
Stdlib-only simulation; replace local state with durable distributed services in production.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from collections import defaultdict, deque, OrderedDict
from threading import RLock
from time import time, sleep
import hashlib
import heapq
import json
import random
import uuid

@dataclass
class Record:
    key: str
    value: object
    created_at: float = field(default_factory=time)
    version: int = 0

class ModelServer:
    """Small deterministic core: route inference requests and track versions."""
    def __init__(self, capacity=100, ttl=60):
        self.capacity = capacity
        self.ttl = ttl
        self.lock = RLock()
        self.records = OrderedDict()
        self.events = []
        self.sequence = 0

    def _next(self):
        self.sequence += 1
        return self.sequence

    def put(self, key, value, ttl=None):
        with self.lock:
            rec = Record(str(key), value, time(), self._next())
            self.records[str(key)] = rec
            self.records.move_to_end(str(key))
            self.events.append(("put", rec.version, str(key)))
            self._evict()
            return rec.version

    def get(self, key, default=None):
        with self.lock:
            key = str(key)
            rec = self.records.get(key)
            if rec is None:
                self.events.append(("miss", self._next(), key))
                return default
            if self.ttl and time() - rec.created_at > self.ttl:
                del self.records[key]
                self.events.append(("expired", self._next(), key))
                return default
            self.records.move_to_end(key)
            self.events.append(("hit", self._next(), key))
            return rec.value

    def delete(self, key):
        with self.lock:
            removed = self.records.pop(str(key), None)
            self.events.append(("delete", self._next(), str(key)))
            return removed is not None

    def _evict(self):
        while len(self.records) > self.capacity:
            key, _ = self.records.popitem(last=False)
            self.events.append(("evict", self._next(), key))

    def snapshot(self):
        with self.lock:
            return {k: v.value for k, v in self.records.items()}

    def health(self):
        with self.lock:
            return {"ok": True, "items": len(self.records), "events": len(self.events)}

    def export_json(self):
        return json.dumps(self.snapshot(), sort_keys=True)

    def replay(self, events):
        for kind, _, key in events:
            if kind == "delete":
                self.delete(key)

    def run_demo(self):
        for i in range(5):
            self.put(f"item-{i}", {"payload": i, "service": "ml_model_serving"})
        first = self.get("item-0")
        self.get("missing")
        self.delete("item-3")
        return {"first": first, "snapshot": self.snapshot(), "health": self.health()}

def simulate_concurrency(service):
    results = []
    def worker(n):
        for i in range(10):
            service.put(f"worker-{n}-{i}", i)
            results.append(service.get(f"worker-{n}-{i}"))
    import threading
    threads = [threading.Thread(target=worker, args=(n,)) for n in range(3)]
    for t in threads: t.start()
    for t in threads: t.join()
    return len(results)

def main():
    service = ModelServer(capacity=20, ttl=300)
    print("Machine Learning Model Serving Infrastructure")
    print(service.run_demo())
    print("concurrent operations:", simulate_concurrency(service))
    print("json:", service.export_json())

if __name__ == "__main__":
    main()
