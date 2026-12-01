"""CoverageMap unit tests and the many-teams-same-footage scenario.

The map is what keeps hold acceptance, release and full-buffer eviction
from scanning every hold record: protection checks are a binary search
over merged, refcounted intervals and the committed slot count is a
maintained counter.
"""

from __future__ import annotations

import random

import pytest

from app.errors import ApiError
from app.store import CoverageMap, Store
from tests.test_ingest import upload


# --------------------------------------------------------------- unit tests


def test_empty_map_covers_nothing():
    cov = CoverageMap()
    assert cov.total == 0
    assert cov.ranges() == []
    assert not cov.is_covered(7)
    assert cov.covered_count_in(0, 100) == 0
    assert cov.first_uncovered([3, 4, 5]) == 3


def test_single_range():
    cov = CoverageMap()
    cov.add(10, 20)
    assert cov.total == 11
    assert cov.ranges() == [(10, 20)]
    assert not cov.is_covered(9)
    assert cov.is_covered(10)
    assert cov.is_covered(20)
    assert not cov.is_covered(21)
    assert cov.covered_count_in(0, 100) == 11
    assert cov.covered_count_in(0, 10) == 1
    assert cov.covered_count_in(15, 17) == 3
    assert cov.covered_count_in(21, 30) == 0


def test_overlapping_ranges_refcount_and_release():
    cov = CoverageMap()
    cov.add(0, 10)
    cov.add(5, 15)
    assert cov.total == 16
    assert cov.ranges() == [(0, 15)]

    # Removing one of the two holds keeps the shared part covered.
    cov.remove(0, 10)
    assert cov.total == 11
    assert cov.ranges() == [(5, 15)]
    assert cov.is_covered(5)
    assert not cov.is_covered(4)

    cov.remove(5, 15)
    assert cov.total == 0
    assert cov.ranges() == []
    assert not cov.is_covered(10)


def test_nested_and_disjoint_ranges():
    cov = CoverageMap()
    cov.add(0, 100)
    cov.add(40, 60)  # nested
    cov.add(200, 210)  # disjoint
    assert cov.total == 101 + 11
    assert cov.ranges() == [(0, 100), (200, 210)]

    cov.remove(0, 100)
    # The nested hold still protects 40..60.
    assert cov.ranges() == [(40, 60), (200, 210)]
    assert cov.total == 21 + 11
    assert cov.is_covered(50)
    assert not cov.is_covered(39)


def test_adjacent_ranges_merge_in_output():
    cov = CoverageMap()
    cov.add(0, 5)
    cov.add(6, 9)  # adjacent, same count -> merged internally
    cov.add(6, 7)  # adjacent but different refcount -> still merged on output
    assert cov.ranges() == [(0, 9)]
    assert cov.total == 10

    cov.remove(6, 7)
    assert cov.ranges() == [(0, 9)]
    cov.remove(0, 5)
    assert cov.ranges() == [(6, 9)]
    assert cov.total == 4


def test_remove_splits_interval_and_shrinks_total():
    cov = CoverageMap()
    cov.add(0, 10)
    cov.add(3, 6)
    cov.remove(3, 6)
    assert cov.ranges() == [(0, 10)]
    assert cov.total == 11
    cov.remove(5, 5)
    assert cov.ranges() == [(0, 4), (6, 10)]
    assert cov.total == 10
    assert not cov.is_covered(5)
    assert cov.first_uncovered(range(0, 20)) == 5


def test_first_uncovered_walks_gaps_in_order():
    cov = CoverageMap()
    cov.add(0, 2)
    cov.add(4, 4)
    cov.add(7, 8)
    assert cov.first_uncovered([0, 1, 2, 3, 4, 5]) == 3
    assert cov.first_uncovered([4, 5, 6, 7, 8, 9]) == 5
    assert cov.first_uncovered([0, 1, 2, 4, 7, 8]) is None
    assert cov.first_uncovered([]) is None


def test_from_ranges_matches_incremental_build():
    ranges = [(0, 5), (3, 8), (20, 22), (7, 7), (100, 105), (8, 20)]
    swept = CoverageMap.from_ranges(ranges)
    built = CoverageMap()
    for start, end in ranges:
        built.add(start, end)
    assert swept.ranges() == built.ranges()
    assert swept.total == built.total
    for number in range(0, 110):
        assert swept.is_covered(number) == built.is_covered(number)


def test_randomised_differential_against_naive_reference():
    """Random adds/removes must match a set-of-numbers reference model."""
    rng = random.Random(20261201)
    cov = CoverageMap()
    reference: dict[int, int] = {}  # number -> active hold count
    live: list[tuple[int, int]] = []

    for _ in range(3000):
        if live and rng.random() < 0.45:
            start, end = live.pop(rng.randrange(len(live)))
            cov.remove(start, end)
            for number in range(start, end + 1):
                reference[number] -= 1
                if reference[number] == 0:
                    del reference[number]
        else:
            start = rng.randrange(0, 200)
            end = start + rng.randrange(0, 30)
            live.append((start, end))
            cov.add(start, end)
            for number in range(start, end + 1):
                reference[number] = reference.get(number, 0) + 1

        assert cov.total == len(reference)
        probe = rng.randrange(0, 220)
        assert cov.is_covered(probe) == (probe in reference)

    # Full-range probes once the dust settles.
    for start in range(0, 220, 17):
        for end in range(start, 220, 23):
            expected = sum(1 for n in range(start, end + 1) if n in reference)
            assert cov.covered_count_in(start, end) == expected

    expected_ranges: list[list[int]] = []
    for number in sorted(reference):
        if expected_ranges and number == expected_ranges[-1][1] + 1:
            expected_ranges[-1][1] = number
        else:
            expected_ranges.append([number, number])
    assert cov.ranges() == [tuple(r) for r in expected_ranges]

    candidates = list(range(0, 230))
    expected_first = next((n for n in candidates if n not in reference), None)
    assert cov.first_uncovered(candidates) == expected_first


# ------------------------------------------------------- store-level rules


def test_many_teams_holding_same_footage_share_slots(service_factory):
    """Many overlapping holds commit the shared numbers only once."""
    service = service_factory(slot_count=4, name="teams")
    client = service.client
    for number in range(4):
        assert upload(client, number, f"seg-{number}".encode()).status_code == 201

    holds = []
    for _ in range(300):  # every team retains the same fault footage
        response = client.post("/holds", json={"start": 1, "end": 2})
        assert response.status_code == 201, response.text
        assert response.json()["required_segments"] == 2
        holds.append(response.json()["id"])

    # Committed slots count distinct numbers: 1 and 2 only, so two more
    # (distinct) numbers still fit.
    response = client.post("/holds", json={"start": 3, "end": 4})
    assert response.status_code == 201, response.text
    assert response.json()["required_segments"] == 4
    extra = response.json()["id"]
    response = client.post("/holds", json={"start": 0, "end": 0})
    assert response.status_code == 409
    assert response.json()["error"] == "capacity_exceeded"
    assert response.json()["required_segments"] == 5
    assert client.delete(f"/holds/{extra}").status_code == 204

    # Full-buffer uploads evict only unprotected segments, however many
    # holds are on the books.
    assert upload(client, 4, b"s4").json()["evicted"] == [0]
    assert upload(client, 5, b"s5").json()["evicted"] == [3]
    numbers = [s["number"] for s in client.get("/segments").json()["segments"]]
    assert numbers == [1, 2, 4, 5]

    # Releasing 299 of the 300 identical holds changes nothing.
    for hold_id in holds[:299]:
        assert client.delete(f"/holds/{hold_id}").status_code == 204
    assert upload(client, 6, b"s6").json()["evicted"] == [4]
    numbers = [s["number"] for s in client.get("/segments").json()["segments"]]
    assert 1 in numbers and 2 in numbers, numbers

    # Releasing the last hold covering 1..2 frees them for eviction.
    assert client.delete(f"/holds/{holds[299]}").status_code == 204
    evicted = upload(client, 7, b"s7").json()["evicted"]
    assert evicted == [1]


def test_failed_hold_request_leaves_coverage_unchanged(client):
    """A refused application must not disturb later acceptance or eviction."""
    for number in range(4):
        assert upload(client, number, f"seg-{number}".encode()).status_code == 201
    assert client.post("/holds", json={"start": 0, "end": 1}).status_code == 201

    # Refused: would need 5 distinct numbers but only 4 slots exist.
    refused = client.post("/holds", json={"start": 0, "end": 4})
    assert refused.status_code == 409
    assert refused.json()["error"] == "capacity_exceeded"

    # Eviction still protects exactly 0..1, nothing more.
    assert upload(client, 4, b"s4").json()["evicted"] == [2]
    assert upload(client, 5, b"s5").json()["evicted"] == [3]

    # And the committed-slot accounting is unchanged: 0..1 plus 2..3 fits.
    response = client.post("/holds", json={"start": 4, "end": 5})
    assert response.status_code == 201
    assert response.json()["required_segments"] == 4


def test_failed_release_leaves_coverage_unchanged(client):
    """A 404 release must not shrink the protected coverage."""
    for number in range(4):
        assert upload(client, number, f"seg-{number}".encode()).status_code == 201
    hold = client.post("/holds", json={"start": 0, "end": 3}).json()
    assert client.delete("/holds/h_missing").status_code == 404

    # All four slots are still protected, so a full-buffer upload is refused.
    assert upload(client, 4, b"s4").status_code == 507
    assert client.delete(f"/holds/{hold['id']}").status_code == 204
    assert upload(client, 4, b"s4").status_code == 201


def test_overlapping_holds_survive_restart(service_factory):
    """Refcounted coverage is rebuilt from the catalogue on restart."""
    service = service_factory(slot_count=4, name="restart-coverage")
    client = service.client
    for number in range(4):
        assert upload(client, number, f"seg-{number}".encode()).status_code == 201
    first = client.post("/holds", json={"start": 0, "end": 2}).json()
    client.post("/holds", json={"start": 1, "end": 3})  # second team overlaps

    client = service.restart()

    # Protection is still in force: rotating two segments evicts nothing
    # in 0..3, so the upload is refused while every slot is held.
    assert upload(client, 4, b"s4").status_code == 507

    # Releasing one of the two overlapping holds still protects 1..2.
    assert client.delete(f"/holds/{first['id']}").status_code == 204
    assert upload(client, 4, b"s4").json()["evicted"] == [0]
    numbers = [s["number"] for s in client.get("/segments").json()["segments"]]
    assert 1 in numbers and 2 in numbers and 3 in numbers


def test_store_level_many_holds_stay_flat(tmp_path):
    """Acceptance, protection checks and eviction ignore the hold count."""
    store = Store(tmp_path / "flat", slot_count=8)
    store.open()
    try:
        for number in range(8):
            store.ingest(number, [b"x"], None)
        holds = []
        for _ in range(2000):
            hold, plan = store.create_hold(2, 5)
            assert plan["required_segments"] == 4
            holds.append(hold.id)
        # Eviction skips the protected run in one pass.
        outcome = store.ingest(8, [b"y"], None)
        assert [s.number for s in outcome.evicted] == [0]
        outcome = store.ingest(9, [b"y"], None)
        assert [s.number for s in outcome.evicted] == [1]
        # Cover the remaining recorded segments: every slot is now held and
        # the next ingest is refused outright, not after scanning holds.
        extra, plan = store.create_hold(6, 9)
        assert plan["required_segments"] == 8
        with pytest.raises(ApiError) as excinfo:
            store.ingest(10, [b"z"], None)
        assert excinfo.value.code == "buffer_full"
        store.release_hold(extra.id)
        # Releasing every hold makes the ring rotatable again.
        for hold_id in holds:
            store.release_hold(hold_id)
        outcome = store.ingest(10, [b"z"], None)
        assert [s.number for s in outcome.evicted] == [2]
    finally:
        store.close()
