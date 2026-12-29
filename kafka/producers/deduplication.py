
class EventDeduplicator:

    def __init__(self):

        self.processed_event_ids = set()

    def is_duplicate(self, event_id: str) -> bool:

        if event_id in self.processed_event_ids:
            return True

        self.processed_event_ids.add(event_id)

        return False
