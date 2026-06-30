"""Discrete-event KV-cache allocation simulator.

The simulator compares two simplified allocation strategies used to teach why
paged KV-cache systems matter:

* ``reserved-contiguous`` reserves one contiguous region for the request's full
  prompt + decode length. This is simple, but it can waste memory while a
  request is still early in generation and can suffer from external
  fragmentation.
* ``paged`` stores KV tokens in fixed-size blocks and allocates additional
  blocks on demand. Blocks do not need to be physically contiguous, so external
  fragmentation is avoided at the cost of page slack in the last block.

The goal is not to reproduce vLLM internals line-for-line. The goal is to give
engineers a mental and quantitative model they can adapt when reviewing real
serving-runtime designs.
"""

from __future__ import annotations

from dataclasses import dataclass
from random import Random
from statistics import mean


@dataclass(frozen=True)
class RequestProfile:
    """A single inference request in token units."""

    request_id: int
    arrival_step: int
    prompt_tokens: int
    decode_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.decode_tokens


@dataclass
class ActiveRequest:
    profile: RequestProfile
    generated_tokens: int = 0

    @property
    def used_tokens(self) -> int:
        return self.profile.prompt_tokens + self.generated_tokens

    @property
    def is_complete(self) -> bool:
        return self.generated_tokens >= self.profile.decode_tokens


@dataclass(frozen=True)
class TimelineSample:
    step: int
    active_requests: int
    used_tokens: int
    allocated_tokens: int
    free_tokens: int
    waste_tokens: int
    external_fragmentation: float


@dataclass(frozen=True)
class SimulationSummary:
    strategy: str
    capacity_tokens: int
    accepted: int
    rejected: int
    preempted: int
    completed: int
    peak_active_requests: int
    peak_used_tokens: int
    peak_allocated_tokens: int
    peak_waste_tokens: int
    mean_waste_tokens: float
    peak_external_fragmentation: float
    mean_external_fragmentation: float
    timeline: tuple[TimelineSample, ...]

    @property
    def acceptance_rate(self) -> float:
        total = self.accepted + self.rejected
        return self.accepted / total if total else 0.0


class ReservedContiguousAllocator:
    """First-fit contiguous allocator that reserves max request length."""

    def __init__(self, capacity_tokens: int) -> None:
        if capacity_tokens <= 0:
            raise ValueError("capacity_tokens must be positive")
        self.capacity_tokens = capacity_tokens
        self.free_segments: list[tuple[int, int]] = [(0, capacity_tokens)]
        self.allocations: dict[int, tuple[int, int]] = {}
        self.used: dict[int, int] = {}

    def allocate(self, request_id: int, reserved_tokens: int, used_tokens: int) -> bool:
        if reserved_tokens <= 0:
            raise ValueError("reserved_tokens must be positive")
        if used_tokens < 0 or used_tokens > reserved_tokens:
            raise ValueError("used_tokens must be in [0, reserved_tokens]")
        for idx, (start, length) in enumerate(self.free_segments):
            if length >= reserved_tokens:
                self.allocations[request_id] = (start, reserved_tokens)
                self.used[request_id] = used_tokens
                remaining = length - reserved_tokens
                if remaining:
                    self.free_segments[idx] = (start + reserved_tokens, remaining)
                else:
                    del self.free_segments[idx]
                return True
        return False

    def set_used(self, request_id: int, used_tokens: int) -> None:
        _start, reserved = self.allocations[request_id]
        if used_tokens < 0 or used_tokens > reserved:
            raise ValueError("used_tokens must be in [0, reserved_tokens]")
        self.used[request_id] = used_tokens

    def free(self, request_id: int) -> None:
        segment = self.allocations.pop(request_id)
        self.used.pop(request_id, None)
        self.free_segments.append(segment)
        self.free_segments.sort()
        self._merge_free_segments()

    @property
    def allocated_tokens(self) -> int:
        return sum(length for _start, length in self.allocations.values())

    @property
    def used_tokens(self) -> int:
        return sum(self.used.values())

    @property
    def free_tokens(self) -> int:
        return sum(length for _start, length in self.free_segments)

    @property
    def largest_free_segment(self) -> int:
        if not self.free_segments:
            return 0
        return max(length for _start, length in self.free_segments)

    @property
    def external_fragmentation(self) -> float:
        free = self.free_tokens
        if free == 0:
            return 0.0
        return 1.0 - (self.largest_free_segment / free)

    def _merge_free_segments(self) -> None:
        if not self.free_segments:
            return
        merged: list[tuple[int, int]] = []
        cur_start, cur_len = self.free_segments[0]
        for start, length in self.free_segments[1:]:
            if cur_start + cur_len == start:
                cur_len += length
            else:
                merged.append((cur_start, cur_len))
                cur_start, cur_len = start, length
        merged.append((cur_start, cur_len))
        self.free_segments = merged


class PagedAllocator:
    """Fixed-size page allocator for KV-cache token slots."""

    def __init__(self, capacity_tokens: int, page_size: int = 16) -> None:
        if capacity_tokens <= 0:
            raise ValueError("capacity_tokens must be positive")
        if page_size <= 0:
            raise ValueError("page_size must be positive")
        self.page_size = page_size
        self.total_pages = capacity_tokens // page_size
        if self.total_pages <= 0:
            raise ValueError("capacity_tokens must be at least one page")
        self.capacity_tokens = self.total_pages * page_size
        self.free_pages: list[int] = list(range(self.total_pages))
        self.pages_by_request: dict[int, list[int]] = {}
        self.used: dict[int, int] = {}

    def allocate(self, request_id: int, used_tokens: int) -> bool:
        if used_tokens <= 0:
            raise ValueError("used_tokens must be positive")
        needed = pages_for_tokens(used_tokens, self.page_size)
        if len(self.free_pages) < needed:
            return False
        self.pages_by_request[request_id] = [self.free_pages.pop() for _ in range(needed)]
        self.used[request_id] = used_tokens
        return True

    def grow(self, request_id: int, used_tokens: int) -> bool:
        if used_tokens <= 0:
            raise ValueError("used_tokens must be positive")
        pages = self.pages_by_request[request_id]
        needed = pages_for_tokens(used_tokens, self.page_size)
        extra = needed - len(pages)
        if extra <= 0:
            self.used[request_id] = used_tokens
            return True
        if len(self.free_pages) < extra:
            return False
        pages.extend(self.free_pages.pop() for _ in range(extra))
        self.used[request_id] = used_tokens
        return True

    def free(self, request_id: int) -> None:
        pages = self.pages_by_request.pop(request_id)
        self.used.pop(request_id, None)
        self.free_pages.extend(pages)

    @property
    def allocated_tokens(self) -> int:
        return sum(len(pages) * self.page_size for pages in self.pages_by_request.values())

    @property
    def used_tokens(self) -> int:
        return sum(self.used.values())

    @property
    def free_tokens(self) -> int:
        return len(self.free_pages) * self.page_size

    @property
    def external_fragmentation(self) -> float:
        return 0.0


def pages_for_tokens(tokens: int, page_size: int) -> int:
    if tokens <= 0:
        return 0
    return (tokens + page_size - 1) // page_size


def make_workload(
    requests: int = 128,
    min_prompt: int = 128,
    max_prompt: int = 4096,
    min_decode: int = 64,
    max_decode: int = 512,
    arrival_spread: int = 64,
    seed: int = 0,
) -> list[RequestProfile]:
    """Generate a reproducible workload with variable prompt/decode lengths."""

    if requests <= 0:
        raise ValueError("requests must be positive")
    if min_prompt <= 0 or max_prompt < min_prompt:
        raise ValueError("invalid prompt range")
    if min_decode <= 0 or max_decode < min_decode:
        raise ValueError("invalid decode range")
    if arrival_spread < 0:
        raise ValueError("arrival_spread must be non-negative")
    rng = Random(seed)
    workload = [
        RequestProfile(
            request_id=i,
            arrival_step=rng.randint(0, arrival_spread),
            prompt_tokens=rng.randint(min_prompt, max_prompt),
            decode_tokens=rng.randint(min_decode, max_decode),
        )
        for i in range(requests)
    ]
    return sorted(workload, key=lambda item: (item.arrival_step, item.request_id))


def simulate_reserved_contiguous(
    workload: list[RequestProfile],
    capacity_tokens: int,
) -> SimulationSummary:
    allocator = ReservedContiguousAllocator(capacity_tokens=capacity_tokens)
    return _simulate(workload, allocator, strategy="reserved-contiguous")


def simulate_paged(
    workload: list[RequestProfile],
    capacity_tokens: int,
    page_size: int = 16,
) -> SimulationSummary:
    allocator = PagedAllocator(capacity_tokens=capacity_tokens, page_size=page_size)
    return _simulate(workload, allocator, strategy=f"paged-{page_size}")


def _simulate(
    workload: list[RequestProfile],
    allocator: ReservedContiguousAllocator | PagedAllocator,
    strategy: str,
) -> SimulationSummary:
    arrivals: dict[int, list[RequestProfile]] = {}
    for profile in workload:
        arrivals.setdefault(profile.arrival_step, []).append(profile)

    active: dict[int, ActiveRequest] = {}
    rejected = 0
    accepted = 0
    completed = 0
    preempted = 0
    samples: list[TimelineSample] = []
    last_arrival = max((req.arrival_step for req in workload), default=0)
    max_decode = max((req.decode_tokens for req in workload), default=0)
    end_step = last_arrival + max_decode + 1

    for step in range(end_step + 1):
        for profile in arrivals.get(step, []):
            active_request = ActiveRequest(profile=profile)
            if isinstance(allocator, ReservedContiguousAllocator):
                ok = allocator.allocate(
                    profile.request_id,
                    reserved_tokens=profile.total_tokens,
                    used_tokens=active_request.used_tokens,
                )
            else:
                ok = allocator.allocate(profile.request_id, used_tokens=active_request.used_tokens)
            if ok:
                active[profile.request_id] = active_request
                accepted += 1
            else:
                rejected += 1

        completed_ids: list[int] = []
        preempted_ids: list[int] = []
        for request_id, active_request in list(active.items()):
            if not active_request.is_complete:
                active_request.generated_tokens += 1
                if isinstance(allocator, ReservedContiguousAllocator):
                    allocator.set_used(request_id, active_request.used_tokens)
                else:
                    grew = allocator.grow(request_id, active_request.used_tokens)
                    if not grew:
                        # In a real serving system this would trigger preemption,
                        # eviction, or backpressure. Here we count it as a reject
                        # at decode time and free the request to keep the simulator
                        # deterministic.
                        preempted_ids.append(request_id)
                        continue
            if active_request.is_complete:
                completed_ids.append(request_id)

        for request_id in completed_ids:
            if request_id in active:
                active.pop(request_id)
                allocator.free(request_id)
                completed += 1

        for request_id in preempted_ids:
            if request_id in active:
                active.pop(request_id)
                allocator.free(request_id)
                preempted += 1

        samples.append(
            TimelineSample(
                step=step,
                active_requests=len(active),
                used_tokens=allocator.used_tokens,
                allocated_tokens=allocator.allocated_tokens,
                free_tokens=allocator.free_tokens,
                waste_tokens=allocator.allocated_tokens - allocator.used_tokens,
                external_fragmentation=allocator.external_fragmentation,
            )
        )

    return _summarize(
        strategy, allocator.capacity_tokens, accepted, rejected, preempted, completed, samples
    )


def _summarize(
    strategy: str,
    capacity_tokens: int,
    accepted: int,
    rejected: int,
    preempted: int,
    completed: int,
    samples: list[TimelineSample],
) -> SimulationSummary:
    if not samples:
        samples = [
            TimelineSample(
                step=0,
                active_requests=0,
                used_tokens=0,
                allocated_tokens=0,
                free_tokens=capacity_tokens,
                waste_tokens=0,
                external_fragmentation=0.0,
            )
        ]
    return SimulationSummary(
        strategy=strategy,
        capacity_tokens=capacity_tokens,
        accepted=accepted,
        rejected=rejected,
        preempted=preempted,
        completed=completed,
        peak_active_requests=max(sample.active_requests for sample in samples),
        peak_used_tokens=max(sample.used_tokens for sample in samples),
        peak_allocated_tokens=max(sample.allocated_tokens for sample in samples),
        peak_waste_tokens=max(sample.waste_tokens for sample in samples),
        mean_waste_tokens=mean(sample.waste_tokens for sample in samples),
        peak_external_fragmentation=max(sample.external_fragmentation for sample in samples),
        mean_external_fragmentation=mean(sample.external_fragmentation for sample in samples),
        timeline=tuple(samples),
    )


def run_comparison(
    workload: list[RequestProfile],
    capacity_tokens: int,
    page_size: int = 16,
) -> tuple[SimulationSummary, SimulationSummary]:
    """Run contiguous and paged simulations against the same workload."""

    contiguous = simulate_reserved_contiguous(workload, capacity_tokens=capacity_tokens)
    paged = simulate_paged(workload, capacity_tokens=capacity_tokens, page_size=page_size)
    return contiguous, paged
