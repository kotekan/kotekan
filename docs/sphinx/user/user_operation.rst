************
Operation
************

REST endpoints
--------------

- ``/start`` (POST JSON config) – returns 400 if the config fails the ``--check-config``
  checks. A 200 response means kotekan accepted the config. Poll ``/status`` for
  ``running`` while the stages start on another thread. A failure during startup is
  fatal and kotekan logs the reason. Endpoints registered during startup, such as
  ``/config`` and the stages' own endpoints, return 503 until startup completes.
- ``/stop`` (GET) – stop the running pipeline (refused while a start is in progress).
- ``/status`` (GET) – ``running`` (a pipeline runs) and ``starting`` (a start is in
  progress).
- ``/config`` (GET) – returns the active config.
- ``/baseband`` (POST) – requests a baseband dump. Returns 503 unless the pipeline
  is running. GET requests for dump status remain available.
- ``/version`` (GET) – version/build info.
- ``/interfaces/<name>`` (GET) – an interface document as canonical JSON; its digest is in ``/version``.
- ``/logs`` (GET) – the last 1000 log lines, oldest first, as a JSON list of ``time`` (UNIX
  seconds), ``level`` and ``msg``, each line cut to 1 KiB. Off unless the top-level
  ``log_buffer: true`` is set. Lines are kept from the time a config starts, at the config's
  ``log_level``, and survive ``/stop`` until the next config starts. Lines are lost when
  kotekan exits, including after a fatal error; use the node's syslog for those.
- ``/endpoints`` (GET) – list all registered endpoints (including aliases).
- ``/metrics`` (GET) – Prometheus-format metrics (buffers, stages, broker errors, etc.).
- ``/buffers`` (GET) – per-buffer status: frame fullness, frame size, last arrival time.
- ``/pipeline_dot`` (GET) – the running pipeline graph in graphviz ``dot`` format
  (``Content-Type: text/vnd.graphviz``). See `Pipeline graph`_.
- ``/pipeline_json`` (GET) – the same graph as JSON (nodes, edges, clusters), for clients
  that would rather lay it out, or diff it, than parse ``dot``. Takes the same query
  arguments.
- ``/pipeline_gpu_svg?gpu=<id>`` (GET) – one GPU's memory and commands as an SVG: a row
  per memory region (with a fill gauge for rings), a column per command in data-flow
  order, marking the rows it reads and writes. ``gpu`` defaults to 0; ``runtime=0`` drops
  the gauges and the full colouring.
- ``/buffer_frame?name=<buffer>`` (GET) – copy of the newest full frame in ``<buffer>`` as
  JSON: base64 ``data``, the frame's metadata, and the buffer's frame descriptor. ``&len=N``
  sets how many data bytes come back (64 KiB without it; ``len=0`` for metadata only).
  The copy holds only the frame it is reading — that frame stays full until the copy is
  done — so the rest of the buffer runs on. The frame copied is the newest full one,
  which is the last one the producing stage comes back to, so the hold is only felt if
  the copy outlasts a lap of the ring: a whole-frame ``len`` on a shallow buffer can
  still cost that stage a frame. Most producers wait that out; network receivers and
  other producers that shed load on a full ring drop the data instead — for them the
  cost is data lost, not delayed. ``len`` is what keeps this cheap:
  the reply is assembled whole in memory (about five times ``len``, once the base64 and
  the JSON are counted) on the REST server's single thread, so a large request holds that
  much memory and blocks every other endpoint — ``/status``, the Prometheus scrape — until
  it has been sent. Ask for what you need to look at, and keep ``len`` small on the
  voltage and network-input buffers. The copy is best effort, for monitoring rather than
  analysis: a frame being zeroed, or handed on by a stage that swaps frames between
  buffers, can come back part way through the write, so peek again rather than reading
  anything into one odd-looking frame. If consumers recycle frames faster than a peek can
  catch them, set ``peek_hold: true`` on the buffer's config block (see the configuration
  docs). Frame buffers only; ring buffers are not peekable yet.
- Per-stage endpoints live under the stage ``unique_name`` (e.g., ``/<stage>/control``).

Example:

.. code-block:: bash

    curl -X POST -H "Content-Type: application/json" --data @config.json \
      http://localhost:12048/start


Pipeline graph
--------------

``/pipeline_dot`` draws the pipeline as it is actually running, so it shows things a
drawing made from the config cannot:

- Producer and consumer directions are the registrations themselves, not a guess from
  the config key names.
- A buffer's array layout comes from its frame descriptor: the shape the data has, not
  one inferred from the config or the kernel sources.
- Measured frame and byte rates, fill levels, CPU usage per stage, and GPU kernel times
  (the last needs ``profiling: true``, CPU usage needs ``/cpu_monitor: {enabled: true}``).
- A buffer with no empty frame left is outlined in red — that is where the pipeline is
  backed up — and a buffer nothing has ever flowed through is dashed.

Stages are grouped into the config section they were declared in, except that GPU stages
group by the device they drive: each ``gpu_id`` gets one region holding every stage that
uses it, one box per stage, with that stage's commands and device memory inside. The
config declares this the other way round — a ``gpuProcess`` per section, each naming a
``gpu_id`` — but a device is the thing that saturates, so the graph answers "what is GPU 0
doing" in one place instead of across a box per section. A section left holding nothing as
a result is not drawn. A buffer is drawn inside the innermost region containing everything
that touches it, so only real hand-offs cross a boundary.
Buffer nodes link to their ``/buffer_frame`` endpoint, so a rendered SVG is
clickable.

Every colour in the graph is named explicitly, including the label ink and the edges that
graphviz would otherwise leave black. That is what lets a viewer restyle the whole graph — to
draw it on a dark background, say — so the values in ``lib/core/PipelineGraph.cpp``
(``graph_style()`` and the ``graph_*`` constants) are an interface, not a local choice:
changing one changes what those viewers have to match.

Query arguments (all boolean ones take ``0``/``1``):

- ``rankdir=LR|TB|RL|BT`` – layout direction (default ``LR``).
- ``cluster=0`` – do not group stages by config section.
- ``legend=0`` / ``pools=0`` – drop the colour key / the metadata pool list.
- ``kernels=0`` – hide GPU commands and device memory; useful on large pipelines where
  they dominate the graph.
- ``gpu_table=0`` – draw each GPU as a box of command and memory nodes. By default a GPU
  is one table, as in ``/pipeline_gpu_svg`` but with a row per command. Host buffer edges
  end on the row of the command that copies them; a horizontal line joins what each
  command reads and writes, and a vertical one joins each region's writer to its readers.
  A host buffer that only the GPU's own stages touch is drawn beside the table. The stage
  CPU and affinity lines and the memory layouts appear only with ``gpu_table=0``.
- ``runtime=0`` – structure only, no live numbers or state colouring. Use this to compare
  two runs: the live figures differ on every fetch.
- ``urls=0`` – no links on buffer nodes.

.. code-block:: bash

    # render the running pipeline
    curl -s http://localhost:12048/pipeline_dot | dot -Tsvg -o pipeline.svg

    # just the structure, without the GPU internals
    curl -s 'http://localhost:12048/pipeline_dot?runtime=0&kernels=0' | dot -Tpdf -o pipeline.pdf

    # what GPU 0 is doing, no graphviz needed
    curl -s 'http://localhost:12048/pipeline_gpu_svg?gpu=0' -o gpu0.svg


Daemon mode
-------------

Running kotekan without ``-c`` starts only the REST server and waits for ``/start``. Bind with
``-b <ipv4:port>`` (defaults to ``0.0.0.0:12048``). In this mode kotekan logs to syslog by default;
add ``-n`` to suppress stderr, or ``-s`` to force syslog when running with a config file.


Monitoring
-----------

Use ``/metrics`` with Prometheus to scrape buffer fill/drop rates, stage timing, and dataset broker
error counts. The pipeline viewer can be pointed at a running instance for a live graph, and the
``bufferStatus`` stage can export buffer depths via the metrics endpoint.


Config tracker and dataset broker
----------------------------------

If ``configTrackerWriter`` is enabled, configs are snapshotted to disk for auditing; hashes and
records are also exposed via the tracker endpoints listed under ``/endpoints``. When using the
dataset broker, ``/dataset-manager/force-update`` forces re-registration of datasets and states.


Useful Modules
---------------
.. toctree::
    :glob:
    :maxdepth: 1

    modules/*
