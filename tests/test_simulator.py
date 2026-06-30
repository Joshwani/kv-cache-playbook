from kv_cache_playbook.simulator import (
    PagedAllocator,
    RequestProfile,
    ReservedContiguousAllocator,
    make_workload,
    pages_for_tokens,
    run_comparison,
)


def test_pages_for_tokens_rounds_up() -> None:
    assert pages_for_tokens(0, 16) == 0
    assert pages_for_tokens(1, 16) == 1
    assert pages_for_tokens(16, 16) == 1
    assert pages_for_tokens(17, 16) == 2


def test_contiguous_allocator_external_fragmentation() -> None:
    alloc = ReservedContiguousAllocator(capacity_tokens=100)
    assert alloc.allocate(1, reserved_tokens=20, used_tokens=10)
    assert alloc.allocate(2, reserved_tokens=20, used_tokens=10)
    assert alloc.allocate(3, reserved_tokens=20, used_tokens=10)
    alloc.free(2)
    assert alloc.free_tokens == 60
    assert alloc.largest_free_segment == 40
    assert round(alloc.external_fragmentation, 3) == 0.333


def test_paged_allocator_grows_on_demand() -> None:
    alloc = PagedAllocator(capacity_tokens=64, page_size=16)
    assert alloc.allocate(1, used_tokens=1)
    assert alloc.allocated_tokens == 16
    assert alloc.grow(1, used_tokens=17)
    assert alloc.allocated_tokens == 32
    alloc.free(1)
    assert alloc.free_tokens == 64


def test_paged_accepts_at_least_as_many_as_contiguous_for_bursty_workload() -> None:
    workload = [
        RequestProfile(0, arrival_step=0, prompt_tokens=20, decode_tokens=60),
        RequestProfile(1, arrival_step=0, prompt_tokens=20, decode_tokens=60),
        RequestProfile(2, arrival_step=0, prompt_tokens=20, decode_tokens=60),
        RequestProfile(3, arrival_step=0, prompt_tokens=20, decode_tokens=60),
    ]
    contiguous, paged = run_comparison(workload, capacity_tokens=160, page_size=16)
    assert paged.accepted >= contiguous.accepted
    assert paged.peak_allocated_tokens <= contiguous.peak_allocated_tokens


def test_make_workload_is_reproducible() -> None:
    first = make_workload(requests=5, seed=42)
    second = make_workload(requests=5, seed=42)
    assert first == second
