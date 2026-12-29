
from kafka.producers.deduplication import EventDeduplicator


def test_new_event():

    dedup = EventDeduplicator()

    assert dedup.is_duplicate("evt-001") is False


def test_duplicate_event():

    dedup = EventDeduplicator()

    dedup.is_duplicate("evt-001")

    assert dedup.is_duplicate("evt-001") is True


def test_different_events():

    dedup = EventDeduplicator()

    assert dedup.is_duplicate("evt-001") is False
    assert dedup.is_duplicate("evt-002") is False
