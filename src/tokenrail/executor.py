from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from ._monitor import _RollingMetricsMonitor
from ._requests import prepare_decision_request, prepare_shared_decision_request, request_api
from ._storage import _JsonlWriter
from .types import BatchItem, JsonDict, NormalizedResponse, StatsSnapshot, TimingBreakdown, UsageBreakdown


def batch_items_from_queries(queries: dict[str, Any], **shared_request_kwargs: Any) -> list[BatchItem]:
    """Build :class:`BatchItem` objects from an ``{id: input}`` mapping.

    Each value becomes the request ``input``; ``shared_request_kwargs`` (e.g.
    ``model``, ``reasoning_effort``) are applied to every item.
    """
    if request_api(shared_request_kwargs) == "decisions.create":
        shared_request_kwargs = prepare_shared_decision_request(shared_request_kwargs)
    return [
        BatchItem(id=str(item_id), request_kwargs={"input": messages, **shared_request_kwargs})
        for item_id, messages in queries.items()
    ]


def _error_response(item_id: str, model: str, provider: str, error: Exception, api: str) -> NormalizedResponse:
    return NormalizedResponse(
        id=item_id,
        model=model,
        provider=provider,
        output_text=None,
        raw_response=None,
        usage=UsageBreakdown.empty(),
        billing=None,
        cost=None,
        timing=TimingBreakdown(started_at=0.0, completed_at=0.0, latency_seconds=0.0),
        error=f"{type(error).__name__}: {error}",
        api=api,
    )


class _SubmitRateLimiter:
    def __init__(
        self,
        *,
        max_rpm: int | None,
        max_tpm: int | None,
        window_seconds: float = 60.0,
        time_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_rpm is not None and max_rpm < 1:
            raise ValueError("max_rpm must be at least 1")
        if max_tpm is not None and max_tpm < 1:
            raise ValueError("max_tpm must be at least 1")
        self.max_rpm = max_rpm
        self.max_tpm = max_tpm
        self.window_seconds = window_seconds
        self.time_fn = time_fn
        self.sleep_fn = sleep_fn
        self._submitted_at: deque[float] = deque()
        self._completed_events: deque[tuple[float, int]] = deque()
        self._inflight_estimated_tokens = 0
        self._completed_requests = 0
        self._completed_tokens = 0

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self._submitted_at and self._submitted_at[0] <= cutoff:
            self._submitted_at.popleft()
        while self._completed_events and self._completed_events[0][0] <= cutoff:
            self._completed_events.popleft()

    def _estimated_next_tokens(self) -> int:
        if self._completed_requests == 0:
            return 0
        return (self._completed_tokens + self._completed_requests - 1) // self._completed_requests

    def _rolling_completed_tokens(self) -> int:
        return sum(tokens for _, tokens in self._completed_events)

    def can_submit(self) -> bool:
        now = self.time_fn()
        self._prune(now)
        if self.max_rpm is not None and len(self._submitted_at) >= self.max_rpm:
            return False
        if self.max_tpm is not None:
            if self._completed_requests == 0 and self._submitted_at:
                return False
            estimated_next = self._estimated_next_tokens()
            if not self._completed_events and self._inflight_estimated_tokens == 0:
                return True
            if self._rolling_completed_tokens() + self._inflight_estimated_tokens + estimated_next > self.max_tpm:
                return False
        return True

    def retry_after(self) -> float | None:
        now = self.time_fn()
        self._prune(now)
        waits: list[float] = []
        if self.max_rpm is not None and len(self._submitted_at) >= self.max_rpm:
            waits.append(self._submitted_at[0] + self.window_seconds - now)
        if self.max_tpm is not None and self._completed_events:
            projected = (
                self._rolling_completed_tokens() + self._inflight_estimated_tokens + self._estimated_next_tokens()
            )
            if projected > self.max_tpm:
                waits.append(self._completed_events[0][0] + self.window_seconds - now)
        if waits:
            return max(min(waits), 0.0)
        if not self.can_submit():
            return None
        return 0.0

    def wait_until_allowed(self) -> None:
        while not self.can_submit():
            self.sleep_fn(self.retry_after() or 0.01)

    def record_submit(self) -> int:
        now = self.time_fn()
        self._prune(now)
        self._submitted_at.append(now)
        estimated_tokens = self._estimated_next_tokens() if self.max_tpm is not None else 0
        self._inflight_estimated_tokens += estimated_tokens
        return estimated_tokens

    def record_completion(self, response: NormalizedResponse, estimated_tokens: int) -> None:
        now = self.time_fn()
        self._prune(now)
        self._inflight_estimated_tokens -= estimated_tokens
        total_tokens = response.usage.total_tokens or (response.usage.input_tokens + response.usage.output_tokens)
        self._completed_events.append((now, total_tokens))
        self._completed_requests += 1
        self._completed_tokens += total_tokens


class BatchExecutor:
    """Run requests concurrently and persist each result to ``output_path``.

    By default, each JSONL line contains the full normalized response including
    the original API body under ``raw_response``. A ``projector`` can select
    fields, but authoritative ``id``, ``error``, ``status`` and ``api`` are always saved.
    Successful ids in the file are skipped on subsequent runs; reuse a path
    and ids only for identical inputs and request settings. Records are appended
    in completion order, not input order. Request failures are saved as error
    records; projector, serialization and storage failures propagate from run()
    after the results of requests already in flight are saved.
    ``progress=False`` silences output without disabling statistics.
    """

    def __init__(
        self,
        *,
        client: Any,
        output_path: str | Path,
        max_workers: int = 20,
        max_rpm: int | None = None,
        max_tpm: int | None = None,
        projector: Callable[[NormalizedResponse], JsonDict] | None = None,
        progress: bool = True,
    ) -> None:
        if output_path is None or output_path == "":
            raise ValueError("output_path must be a non-empty file path")
        self.client = client
        self.output_path = Path(output_path)
        self.max_workers = max_workers
        self.max_rpm = max_rpm
        self.max_tpm = max_tpm
        self._writer = _JsonlWriter(self.output_path, projector=projector)
        self._monitor = _RollingMetricsMonitor(printer=print if progress else None)
        # Rate windows follow elapsed time, independent of wall-clock updates.
        self._time_fn = time.monotonic
        self._sleep_fn = time.sleep

    def _prepare_items(self, items: Sequence[BatchItem] | dict[str, Any]) -> list[BatchItem]:
        if isinstance(items, dict):
            return batch_items_from_queries(items)
        return [BatchItem(id=str(item.id), request_kwargs=dict(item.request_kwargs)) for item in items]

    def _request_kwargs(self, item: BatchItem) -> dict[str, Any]:
        request_kwargs = dict(item.request_kwargs)
        request_kwargs.setdefault("request_id", item.id)
        return request_kwargs

    def _call_single(self, item: BatchItem) -> NormalizedResponse:
        request_kwargs = self._request_kwargs(item)
        api = request_api(request_kwargs)
        try:
            if api == "decisions.create":
                response = self.client.decisions.create(**request_kwargs)
            elif api == "responses.parse":
                response = self.client.responses.parse(**request_kwargs)
            else:
                response = self.client.responses.create(**request_kwargs)
            response.api = api
            return response
        except Exception as exc:
            model = str(request_kwargs.get("model") or getattr(self.client.provider, "model_id", "unknown"))
            return _error_response(item.id, model=model, provider=self.client.provider.name, error=exc, api=api)

    def _run_threaded(self, items: list[BatchItem]) -> None:
        limiter = _SubmitRateLimiter(
            max_rpm=self.max_rpm,
            max_tpm=self.max_tpm,
            time_fn=self._time_fn,
            sleep_fn=self._sleep_fn,
        )
        next_item = 0
        # Futures stay pending until their result is recorded and saved.
        pending: set[Future[NormalizedResponse]] = set()
        reservations: dict[Future[NormalizedResponse], int] = {}

        def record(future: Future[NormalizedResponse]) -> None:
            pending.discard(future)
            response = future.result()
            limiter.record_completion(response, reservations.pop(future))
            self._writer.save(response)
            self._monitor.record(response)

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            try:
                while next_item < len(items) or pending:
                    while next_item < len(items) and len(pending) < self.max_workers and limiter.can_submit():
                        estimated_tokens = limiter.record_submit()
                        future = executor.submit(self._call_single, items[next_item])
                        pending.add(future)
                        reservations[future] = estimated_tokens
                        next_item += 1

                    if not pending:
                        if next_item < len(items):
                            limiter.wait_until_allowed()
                        continue

                    timeout = None
                    if next_item < len(items) and len(pending) < self.max_workers and not limiter.can_submit():
                        timeout = limiter.retry_after()
                    done, _ = wait(pending, timeout=timeout, return_when=FIRST_COMPLETED)
                    for future in done:
                        record(future)
            except BaseException:
                # A projector/storage error or Ctrl-C must not discard responses
                # that were already paid for: wait for in-flight requests and
                # save each one that can be saved before re-raising.
                executor.shutdown(wait=True, cancel_futures=True)
                for future in list(pending):
                    if future.cancelled():
                        continue
                    try:
                        record(future)
                    except Exception:
                        continue
                raise

    def run(self, items: Sequence[BatchItem] | dict[str, Any]) -> StatsSnapshot:
        """Execute ``items`` (a sequence of :class:`BatchItem` or an ``{id: input}``
        dict) and return the final :class:`~tokenrail.types.StatsSnapshot`."""
        self._monitor.reset()
        normalized_items = self._prepare_items(items)
        seen_ids: set[str] = set()
        for item in normalized_items:
            if request_api(item.request_kwargs) == "decisions.create":
                item.request_kwargs = prepare_decision_request(item.request_kwargs)
            if not item.id:
                raise ValueError("BatchItem.id must not be empty")
            if item.id in seen_ids:
                raise ValueError(f"Duplicate BatchItem.id: {item.id!r}")
            seen_ids.add(item.id)
            if "request_id" in item.request_kwargs and item.request_kwargs["request_id"] != item.id:
                raise ValueError(f"request_id must match BatchItem.id for {item.id!r}")
        done_ids = self._writer.load_done_ids()
        todo = [item for item in normalized_items if item.id not in done_ids]
        skipped = len(normalized_items) - len(todo)
        self._monitor.start(
            total_requests=len(normalized_items),
            todo_requests=len(todo),
            skipped_requests=skipped,
        )

        self._run_threaded(todo)

        return self._monitor.finalize(total_requests=len(normalized_items), skipped_requests=skipped)
