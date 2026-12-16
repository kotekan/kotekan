***********
bufferGains
***********

Each gains endpoint has one queue for all its subscribers. A POST must
cover every frequency of every subscriber. The stages share the decoded
array and write their local rows in the order of their voltage streams.

For example, while processing time 90, post solutions A and B for times
100 and 200. The readers continue using the initial gains until time 100.
They use A for frames starting in [100, 200) and B from time 200 onward.
Posting B before A gives the same result. Each reader uses its own frame
start time, even if another reader has already reached the next solution.

A positive ``start_time`` is in Unix seconds and requires GPS time. Schedule
ahead of the fastest reader, which can be several frames ahead of the data
being recorded. Zero selects the next frame beyond all previously claimed
frame starts. A switch within a frame takes effect at the next frame.

The server returns HTTP 200 after validation, 400 for an invalid or late
update and 503 when the queue is full. If a subscriber has yet to receive
frequency metadata, a well-formed POST returns HTTP 202 and a
``request_id``. GET ``<endpoint>/status`` to find that request under
``requests`` and check whether it is pending, accepted or rejected. The
same response lists scheduled solutions in FPGA order.

``/config`` reports the current solution. It advances when the first reader
reaches a scheduled switch. Pending, rejected and future solutions never
replace it. Repost future solutions after a restart.

.. doxygenclass:: bufferGains
