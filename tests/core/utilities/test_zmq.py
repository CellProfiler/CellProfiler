import queue
import threading

import pytest
import zmq

from cellprofiler_core.utilities.zmq._boundary import Boundary
from cellprofiler_core.utilities.zmq.communicable.reply import Reply


@pytest.mark.parametrize("fails", [False, True])
def test_boundary_closes_notification_socket_in_owning_thread(fails):
    boundary = Boundary.__new__(Boundary)
    boundary.threadlocal = threading.local()
    context = zmq.Context()
    boundary.threadlocal.notify_socket = context.socket(zmq.PUB)
    parent_socket = boundary.threadlocal.notify_socket
    sockets = []
    outcomes = []

    def work():
        socket = context.socket(zmq.PUB)
        boundary.threadlocal.notify_socket = socket
        sockets.append(socket)
        if fails:
            raise RuntimeError("thread failed")
        return 19

    def run():
        try:
            outcomes.append(boundary.run_in_thread(work))
        except RuntimeError as error:
            outcomes.append(str(error))

    try:
        thread = threading.Thread(target=run)
        thread.start()
        thread.join()
        assert outcomes == (["thread failed"] if fails else [19])
        assert len(sockets) == 1 and sockets[0].closed
        assert not parent_socket.closed
        boundary.close_thread_socket()
        assert parent_socket.closed
    finally:
        context.destroy(linger=0)


@pytest.mark.parametrize("terminate_context", [False, True])
def test_reply_after_stop_is_dropped(terminate_context):
    """A display reply that lands after shutdown must not raise (#5299).

    ``wx.CallAfter`` can run a module display handler after ``join()`` has
    closed the notify socket.  Its ``evt.reply(Ack())`` used to build a new
    socket on the dead context and raise ``ZMQError: Operation not supported``.
    """
    boundary = _bare_boundary()
    boundary.stopped = True
    if terminate_context:
        boundary.zmq_context.destroy(linger=0)
    try:
        boundary.enqueue_reply(Reply(), Reply())
        assert boundary.downward_queue.empty()
    finally:
        boundary.zmq_context.destroy(linger=0)


def _bare_boundary():
    """A boundary with no spin thread, so a queued message is never handled."""
    boundary = Boundary.__new__(Boundary)
    boundary.threadlocal = threading.local()
    boundary.downward_queue = queue.Queue()
    boundary.zmq_context = zmq.Context()
    boundary.stopped = False
    boundary.stopped_lock = threading.Lock()
    return boundary


def test_reply_before_stop_still_creates_the_notify_socket():
    """The new guard must not weaken the live path."""
    boundary = _bare_boundary()
    try:
        assert boundary.enqueue_reply(Reply(), Reply()) is None
        assert hasattr(boundary.threadlocal, "notify_socket")
        assert boundary.downward_queue.qsize() == 1
    finally:
        boundary.close_thread_socket()
        boundary.zmq_context.destroy(linger=0)


def test_reply_to_a_dead_context_is_dropped():
    """The closed-context path drops the message even before ``join()``."""
    boundary = _bare_boundary()
    boundary.zmq_context.destroy(linger=0)
    boundary.send_to_boundary_thread(
        boundary.NOTIFY_REPLY_READY, (Reply(), Reply())
    )
    assert boundary.downward_queue.empty()
    assert boundary.stopped
