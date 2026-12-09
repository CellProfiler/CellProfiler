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


def _stopped_boundary(terminate_context):
    """Stop a real boundary and, optionally, kill its zmq context too.

    The GUI does both when an analysis is stopped: ``join()`` closes the
    caller's notify socket, and the analysis teardown destroys the context.
    """
    boundary = Boundary("tcp://127.0.0.1")
    boundary.register_analysis("analysis-id", queue.Queue())
    boundary.join()
    if terminate_context:
        boundary.zmq_context.destroy(linger=0)
    return boundary


@pytest.mark.parametrize("terminate_context", [False, True])
def test_reply_after_stop_is_dropped(terminate_context):
    """A display reply that lands after shutdown must not raise (#5299).

    ``wx.CallAfter`` can run a module display handler after ``join()`` has
    closed the notify socket.  Its ``evt.reply(Ack())`` used to build a new
    socket on the dead context and raise ``ZMQError: Operation not supported``.
    """
    boundary = _stopped_boundary(terminate_context)
    try:
        boundary.enqueue_reply(Reply(), Reply())
        assert boundary.downward_queue.empty()
    finally:
        boundary.zmq_context.destroy(linger=0)


def test_reply_before_stop_still_creates_the_notify_socket():
    """The new guard must not weaken the live path."""
    boundary = Boundary("tcp://127.0.0.1")
    boundary.register_analysis("analysis-id", queue.Queue())
    try:
        boundary.enqueue_reply(Reply(), Reply())
        assert hasattr(boundary.threadlocal, "notify_socket")
    finally:
        boundary.join()
        boundary.zmq_context.destroy(linger=0)
