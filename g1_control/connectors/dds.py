"""Cyclone DDS setup shared by the connectors. Call initialize() once per process."""
import threading

# Bind by local IPv4: Windows friendly adapter names differ from the names Cyclone uses.
# The SDK's stock config also writes a trace to /tmp/cdds.LOG, which does not exist on Windows.
# On Windows loopback Cyclone disables multicast and falls back to unicast discovery; verified
# between processes on this PC (see tests/test_dds_integration.py).
CONFIG = """<CycloneDDS><Domain Id="any"><General>
  <Interfaces><NetworkInterface address="$__IF_NAME__$"/></Interfaces>
</General></Domain></CycloneDDS>"""

_lock = threading.Lock()
_active = None
_participant = None


def initialize(profile):
    global _active
    with _lock:
        if _active is not None:
            if _active != profile:
                raise RuntimeError(f"DDS already uses {_active.describe()} in this process. Start a new process for {profile.describe()}.")
            return
        from unitree_sdk2py.core import channel
        channel.ChannelConfigHasInterface = CONFIG
        if channel.ChannelFactoryInitialize(profile.domain_id, profile.address) is False:
            raise RuntimeError(f"Cyclone DDS could not start on {profile.describe()}. Check that the address belongs to this PC.")
        _active = profile


def active_profile():
    return _active


def participant():
    """A participant for writers that need publication-matched counts (the SDK hides them)."""
    global _participant
    with _lock:
        if _active is None:
            raise RuntimeError("Call dds.initialize(profile) first.")
        if _participant is None:
            from cyclonedds.domain import DomainParticipant
            _participant = DomainParticipant(_active.domain_id)
        return _participant


class Writer:
    """DataWriter that knows how many readers are matched, so 'delivered' is not assumed."""

    def __init__(self, topic_name, msg_type):
        from cyclonedds.core import Listener
        from cyclonedds.pub import DataWriter
        from cyclonedds.topic import Topic
        self.matched = 0
        p = participant()
        self._topic = Topic(p, topic_name, msg_type)
        self._writer = DataWriter(p, self._topic, listener=Listener(on_publication_matched=self._on_matched))

    def _on_matched(self, _writer, status):
        self.matched = status.current_count

    def write(self, sample):
        self._writer.write(sample)


def subscribe(topic_name, msg_type, handler, queue_len=1):
    """SDK subscriber; the handler runs on a queue thread, not the DDS listener thread."""
    from unitree_sdk2py.core.channel import ChannelSubscriber
    subscriber = ChannelSubscriber(topic_name, msg_type)
    subscriber.Init(handler, queue_len)
    return subscriber
