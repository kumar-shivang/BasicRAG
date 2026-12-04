"""Serial prototype: evict the least recently used idle owned model, retry once."""
from dataclasses import dataclass
import gc
import sys


def is_oom(exc):
    message = str(exc).lower()
    return any(s in message for s in ('out of memory', 'cuda oom', 'not enough vram', 'unable to allocate cuda', 'not enough gpu memory', 'requires more system memory'))


@dataclass
class Resident:
    unload: object
    resident: object
    last_used: int = 0


class Residency:
    def __init__(self):
        self.models = {}
        self.clock = 0
        self.active = set()

    def register(self, name, unload, resident):
        self.models[name] = Resident(unload, resident)

    def run(self, name, operation):
        if self.active:
            raise RuntimeError('Concurrent or nested model inference is unsupported')
        self.active.add(name)
        try:
            try:
                return operation()
            except Exception as exc:
                if not is_oom(exc):
                    raise
                victims = [(m.last_used, key, m) for key, m in self.models.items()
                           if key not in self.active and m.resident()]
                if not victims:
                    raise
                _, victim, entry = min(victims, key=lambda x: x[:2])
                print(f'OOM in {name}; evicting idle {victim}, retrying once', file=sys.stderr)
                entry.unload()
            # Leave the exception handler before retry, so failed frames can be collected.
            gc.collect()
            return operation()
        finally:
            self.active.remove(name)
            self.clock += 1
            if name in self.models:
                self.models[name].last_used = self.clock


class ManagedChat:
    def __init__(self, model, manager, name):
        self.model, self.manager, self.name = model, manager, name

    def invoke(self, *args, **kwargs):
        return self.manager.run(self.name, lambda: self.model.invoke(*args, **kwargs))

    def bind_tools(self, *args, **kwargs):
        return ManagedChat(self.model.bind_tools(*args, **kwargs), self.manager, self.name)
