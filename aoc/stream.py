"""Duplex scheduling for offline replay. No hardware send path."""

import asyncio
import time
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Plan:
    epoch: int
    tick: int
    seq: int
    refs: np.ndarray


class Queue:
    """Single event loop owns the state. Origins are sensor-clock ticks (20 ms)."""

    def __init__(self, stride=5, horizon=20, preview=10, channels=47):
        if not 0 < stride <= horizon or not 1 <= preview <= horizon:
            raise ValueError("invalid streaming cadence")
        self.s, self.h, self.k, self.channels = stride, horizon, preview, channels
        self.epoch = self.floor = self.now = 0
        self.current = None
        self.paused = False
        self.padded = 0

    def interrupt(self, stop=True):
        self.epoch += 1
        self.current = None
        self.floor = self.now
        self.paused = stop

    def offer(self, p):
        if not isinstance(p, Plan) or self.paused or p.epoch != self.epoch:
            return False
        if not self.floor <= p.tick <= self.now or self.now - p.tick > self.h - self.s:
            return False
        if self.current and (p.tick, p.seq) <= (self.current.tick, self.current.seq):
            return False
        if not isinstance(p.refs, np.ndarray) or p.refs.shape != (
            self.h,
            self.channels,
        ):
            return False
        if p.refs.dtype.kind != "f" or not np.all(np.isfinite(p.refs)):
            return False
        self.current = Plan(p.epoch, p.tick, p.seq, p.refs.copy())
        return True

    def pop(self):
        p = self.current
        t = self.now
        self.now += 1
        if p is None or self.paused or t >= p.tick + self.h:
            return None
        offset = t - p.tick
        # Padding is for preview only. Never extend the command validity horizon.
        self.padded += int(offset + self.k > self.h)
        return p.refs[np.minimum(offset + np.arange(self.k), self.h - 1)]


class Duplex:
    """One in-flight inference, one replaceable sensor mailbox and a separate ticker.

    A worker returns a typed plan or None. A task change fences late completions immediately.
    A None tick requires a separate safety controller. No inference runs in the tick callback.
    """

    def __init__(self, worker, queue=None):
        self.worker = worker
        self.queue = queue or Queue()
        self.frame = None
        self.ready = asyncio.Event()
        self.serial = 0
        self.log = []

    def ingest(self, tick, observation):
        if self.queue.paused or not self.queue.floor <= tick <= self.queue.now:
            return
        if self.frame is not None and self.frame[1] > tick:
            return
        self.serial += 1
        self.frame = (self.queue.epoch, tick, self.serial, observation)
        self.ready.set()

    def interrupt(self, stop=True):
        self.queue.interrupt(stop)
        self.frame = None
        self.ready.clear()

    async def infer(self):
        while True:
            await self.ready.wait()
            self.ready.clear()
            epoch, tick, seq, observation = self.frame
            start = time.perf_counter()
            refs = await asyncio.to_thread(self.worker, observation)
            accepted = self.queue.offer(Plan(epoch, tick, seq, refs))
            self.log.append(
                {
                    "tick": tick,
                    "arrival": self.queue.now,
                    "epoch": epoch,
                    "accepted": accepted,
                    "ms": (time.perf_counter() - start) * 1000,
                }
            )

    async def run(self, ticks, sense, consume, period=0.02):
        job = asyncio.create_task(self.infer())
        try:
            clock = asyncio.get_running_loop()
            start = clock.time()
            for i in range(ticks):
                await asyncio.sleep(max(0, start + i * period - clock.time()))
                if job.done():
                    job.result()
                if i % self.queue.s == 0:
                    self.ingest(self.queue.now, sense(i))
                consume(i, self.queue.pop())
        finally:
            job.cancel()
            await asyncio.gather(job, return_exceptions=True)
