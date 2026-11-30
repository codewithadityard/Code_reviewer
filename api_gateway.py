import asyncio
import os
import time
from contextlib import asynccontextmanager
from langsmith import traceable


class APIGateway:
    """
    Priority-ordered concurrency controller for local LLM inference (Ollama).
    Ensures high-priority agent nodes (Planner > Coder > QA > Reviewer) are
    scheduled in priority order without overloading local GPU/VRAM capacity.
    """

    def __init__(self, max_concurrency: int = 1, rpm_limit: int = 0):
        self.max_concurrency = max_concurrency
        self.rpm_limit = rpm_limit  # 0 = unlimited (default for local Ollama)
        self.request_times = []

        self.concurrency_semaphore = None
        self.times_lock = None
        self.queue = None
        self.queue_counter = 0
        self._processor_task = None

    async def _initialize(self):
        """Creates asyncio primitives safely inside the running event loop."""
        if self.queue is None:
            self.concurrency_semaphore = asyncio.Semaphore(self.max_concurrency)
            self.times_lock = asyncio.Lock()
            self.queue = asyncio.PriorityQueue()
            self._processor_task = asyncio.create_task(self._process_queue())

    async def _process_queue(self):
        """Background loop that dispatches queued requests in strict priority order."""
        while True:
            priority, _, future = await self.queue.get()

            if self.rpm_limit > 0:
                async with self.times_lock:
                    now = time.time()
                    self.request_times = [t for t in self.request_times if now - t < 60]

                    if len(self.request_times) >= self.rpm_limit:
                        sleep_time = 60 - (now - self.request_times[0]) + 0.1
                        if sleep_time > 0:
                            print(f" [GATEWAY] RPM cap reached. Holding queue for {sleep_time:.2f}s")
                            await asyncio.sleep(sleep_time)
                            now = time.time()
                            self.request_times = [t for t in self.request_times if now - t < 60]

                    self.request_times.append(now)

            if not future.cancelled():
                future.set_result(True)
            self.queue.task_done()

    @traceable(name="Local Inference Queue Admission", run_type="llm")
    async def wait_for_admission(self, priority: int = 10):
        """Agents call this to get in line by priority (lower number = higher priority)."""
        await self._initialize()

        future = asyncio.Future()
        async with self.times_lock:
            self.queue_counter += 1
            counter = self.queue_counter

        await self.queue.put((priority, counter, future))
        await future

    @asynccontextmanager
    async def slot(self, priority: int = 10):
        """Acquires a priority-queued inference slot and holds the concurrency semaphore."""
        await self.wait_for_admission(priority=priority)
        async with self.concurrency_semaphore:
            yield


# Default to max_concurrency=2 for local Ollama (configurable via OLLAMA_MAX_CONCURRENCY)
_default_concurrency = int(os.environ.get("OLLAMA_MAX_CONCURRENCY", "2"))
global_gateway = APIGateway(max_concurrency=_default_concurrency, rpm_limit=0)