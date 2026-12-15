.. _pilotproxy:

********************************
DTV Pilot Detection (PilotProxy)
********************************

PilotProxy detects ATSC digital television (DTV) on a CHORD GPU node, next to
the n2k correlator, and can mask the affected coarse frequency. It is off by
default.

An 8-VSB DTV channel is 6 MHz wide and has a steady pilot tone 309.441 kHz
above its lower edge. For each ATSC channel from 14 to 36 (470 to 608 MHz) on a
node, the stage monitors the coarse frequency that holds the pilot. The
presence or absence of the pilot is decided once per 8192-sample block
(41.94304 ms, one n2k integration). Kotekan reads ``fine_decision_v3`` bundles
only.

The tests are described in :ref:`dev_pilotproxy_testing`.
To set the words of a bundle and deploy it on a telescope, see
``docs/RUNNING_THE_DETECTOR.md`` in the
`PilotProxy repository <https://github.com/WVURAIL/pilotproxy>`_.


Components
==========

``cudaPilotProxyDetector`` (``lib/cuda``)
    A ``cudaCommand`` that reads the same voltage ring as the n2k correlator.
    For each bound frequency, one block from every input is packed into 128
    windows and passed to the detector core. ``detector_window_samples``
    selects 64 samples per window for CHORD or 128 for CHIME. For each local
    frequency and block, the command writes ``dtv_stat`` (``uint64[1, F, 2]``, the
    pair ``[n_peak, d_rho]`` of each bound channel and ``[0, 2^64-1]`` elsewhere),
    ``dtv_mask`` (``int8[1, F]``, 0 in every row, since ``DtvRfiMask`` makes the
    decision), and optionally ``dtv_fine_support`` (``int32[1, F, 2]``,
    ``(-1, -1)`` in every row) and ``dtv_fine_powers`` (``uint64[1, R, 3, 256]``,
    the fine powers behind each statistic, with bound channel i in row i;
    ``dtv_fine_powers_rows`` sets R, and no template enables this output). The
    detector sums every input in the ring, unless ``bf_mask_name`` names the bad
    feed mask ring, and a flagged input is then packed as zero. When the bundle
    records ``summed_inputs``, the detector logs a warning while the count of
    good inputs differs from it by more than 10%, since the words hold for the
    inputs the words were set for.
    The leading ``T`` axis holds one block, scaled by its FPGA sequence period,
    so ``hdf5FileWrite`` can concatenate blocks with ``frames_per_file``.

``external/pilotproxy``
    The CUDA detector core, copied unchanged from the PilotProxy project.
    ``VENDOR.json`` pins the upstream revision and the hash of each file, and
    the PilotProxy CI script checks them. Changes to the core are made
    upstream and then re-vendored. Kotekan uses core 6, whose only decision
    entry is ``PilotProxy_Compute_FineStatV3_U64``.

``DtvRfiMask`` (``lib/stages``)
    Decides each block from ``dtv_stat`` and the channel's word, and applies the
    decision to the SK mask ``rfi_RFImask``. Every sample of
    the block is cleared for a rejected frequency, and a kept frequency keeps
    its SK mask. The result, ``dtv_RFImask``, replaces ``rfi_RFImask`` for the
    n2k correlation, the n2k counts, and ``RfiMaskSum``.

For each of the 256 fine bins, the core forms the power in a target cell at the
pilot and the summed power in two reference cells beside it. Each block's
statistic ``dtv_stat`` is the pair ``[n_peak, d_rho]``: the largest target
power (times 2) of all 256 fine bins and the median reference power of the 128
even bins, the independent samples of the zero-padded transform. There is no
anchor or search width. All of the arithmetic is exact integer arithmetic, and
the GPU result matches the CPU reference bit for bit.

The detector makes no decision. The consumer applies its own threshold word with
``pilotproxy_v3_keep`` in ``external/pilotproxy/pilotproxy_decision.h``, which
keeps the block when ``n_peak * 2^16 <= word * d_rho`` and returns 1 to keep and
0 to flag, as the RFI mask does. ``DtvRfiMask`` applies the profile's
``cfar_multiplier_q16``, or ``power_limit_multiplier_q16`` where a bundle
carries one. A row with ``d_rho = 0`` has no decision and is masked, and a row
of ``[0, 2^64 - 1]`` was not evaluated and is kept. ``cfar_multiplier_q16`` is
the fixed word that PilotProxy's ``bind-fixed-words`` binds from the N2
power-spectrum tolerance. Another backend sets its own word from the residual
it tolerates. ``dtv_mask_control`` masks the control in ``DtvRfiMask`` and, with
``dtv_relay``, on its sister bins too.


Runtime bundle
==============

``dtv_runtime_bundle_dir`` names a directory that holds ``pilot_profiles.json``,
``weights.bin``, ``weights.manifest.json``, ``detector_contract.json``, and
``sha256sums.txt``. These files are exported with the PilotProxy Python tools,
which are not part of Kotekan. Each profile gives the ATSC channel, the
receiver ``coarse_freq`` ID that it binds to (``receiver_channel_id``, in the
bundle's ``receiver_channel_id_namespace``), its weights, and its
``fine_calibration`` block, which holds the ``decision_version``
(``fine_decision_v3``; any other version stops Kotekan at startup) and the
word. Its status is
``pending_campaign`` (exported, no word), ``calibrated`` (word bound) or
``control``. Only physical channel 37, the control, can have status ``control``,
and it must have it unless it is ``pending_campaign``. ``calibrated`` does not mean the channel is qualified for
masking. Each bundle file and its fields are described in Section 5 of the
`PilotProxy user guide
<https://github.com/WVURAIL/pilotproxy/blob/main/docs/pdf/PilotProxy_UG001_User_Guide.pdf>`_.

At startup, the bundle's digests are checked as in the PilotProxy validator.
``sha256sums.txt`` must list the other four files with their SHA-256, and
``weights_sha256`` in ``pilot_profiles.json`` and ``weights.manifest.json``
must match ``weights.bin``. This check requires Kotekan to be built with
OpenSSL.

The digests show only that the files are the listed ones, and a bundle edited
and rehashed passes them. So the stage also checks that the files agree:
``detector_contract.json`` must state the geometry the kernel was built for
(window length, weight terms, sample bits, reference offset), and the
manifest's ``weight_profile_shape`` must match it. The weight and input
coordinate systems and ``time_reverse_detector_windows_before_kernel`` must be
the same in the three JSON files, and the input coordinate system must be
``raw_input_frequency_coordinate`` exactly when the weight coordinate system
is, and then without time reversal. A profile with a ``fixed_word`` record must have that word as its
``cfar_multiplier_q16`` and no ``power_limit_multiplier_q16``.

The stage also checks the bundle's structure at startup, but not whether a word
suits its channel. Each node that runs the stage loads the bundle
and creates its detector handles at startup, even when the node has no pilot.
Channels are bound from the ``coarse_freq`` metadata of the first voltage frame
and stay fixed for the run, so a new bundle requires a restart.


Configuration
=============

``config/fengine/chord.j2`` loads ``include/dtv_chord.j2`` when either switch
below is true. Both switches default to false.

``dtv_enabled: true`` (record only)
    The detector runs, and its mask and ``dtv_stat`` are written to
    HDF5; the decision is made from ``dtv_stat``. n2k still
    reads the SK mask, so the visibilities do not change.

``dtv_apply_mask: true``
    ``DtvRfiMask`` builds ``dtv_RFImask`` and n2k reads it, so a rejected block
    is removed from the visibilities and the valid-sample counts together.
    ``dtv_RFImask`` is formed on the host, copied back to the GPU, and written
    to HDF5. Kotekan refuses to start unless the bundle is qualified for
    masking (below).

The other keys are listed below.

``dtv_runtime_bundle_dir``
    The bundle directory (default ``data/pilotproxy_bundle``).

``dtv_permanent_mask_freq_ids``
    Receiver IDs that the detector skips. With ``dtv_apply_mask``, every sample
    of these frequencies is cleared. In record-only mode, these frequencies are
    not evaluated and nothing is cleared.

``dtv_require_fine_freq_ids``
    Receiver IDs that must have a statistic in every block. The untested pair
    ``(0, 2^64 - 1)`` for one of these IDs stops the run instead of counting as
    a pass. The list is enforced by ``DtvRfiMask`` and so applies only with
    ``dtv_apply_mask``. While the mask is on, ``DtvRfiMask`` also requires a
    statistic of every bound channel of the bundle in the frame, and of the
    control with ``mask_control``, unless the frequency is permanently masked.
    The list adds IDs that must also be present on the node.

Both lists hold receiver ``coarse_freq`` IDs. The ATSC channel number of a
pilot is given only in the bundle. The two lists must not overlap, and every
listed ID must be on the node, so the lists are set for each node.

A bundle masks only when every channel with status ``calibrated`` carries the
``mask_qualification`` record. PilotProxy's ``bind-fixed-words`` writes it with
the SHA-256 of the word table and the name of the person who chose the channels;
bundles of earlier releases, such as the Pathfinder's, carry it from
``qualify-bundle``. Kotekan reads both the same way. Other
bundles are detect-only. ``DtvRfiMask`` reads ``pilot_profiles.json`` and
refuses to start with the mask on and a detect-only bundle.


Pathfinder
----------

``config/chord/pathfinder.j2`` runs the detector and ``DtvRfiMask``, so every
node needs the bundle in ``dtv_runtime_bundle_dir``, which defaults to the
installed ``pathfinder-run1-day1-ef14658c`` bundle in ``config/chord/dtv.j2``. n2k reads
``dtv_RFImask``, so it waits for the detector even while the mask is off.
Rendering ``pathfinder.j2`` and ``recv.j2`` with ``dtv_enabled: false`` leaves
all of this out, and n2k reads the SK mask. Two switches can be changed at
runtime, and both start off:

``/dtv_mask_enabled``
    Apply the DTV mask to the visibilities. While off, ``DtvRfiMask`` copies
    the SK mask unchanged. With a detect-only bundle, the mask cannot be on at
    startup, and a POST that switches it on stops Kotekan. ``N2Accumulate`` records the fraction of each bin
    that the mask was on, which ``hdf5N2Write`` writes as
    ``frac_dtv_mask_enabled``.

``/dtv_write_enabled``
    Send the detector products to the recv node.

Only the mask and ``dtv_stat`` are sent. The words are fixed, so no product is
recorded for calibration. ``config/chord/telescope.j2`` holds the products'
shapes and ports for both configs, so render ``config/chord/recv.j2`` with the
same ``dtv_enabled``.

``config/chord/dtv.j2`` passes neither ``dtv_permanent_mask_freq_ids`` nor
``dtv_require_fine_freq_ids``, so they have no effect on the Pathfinder. A
channel without a word must be removed from the bundle.

The detector reads the bad feed mask ring of ``bufferBadInputs``, and a flagged
input is packed as zero. ``bufferBadInputs`` also flags every element outside
the main array, which on CHORD are the Missing dishes and the 16 RFI antennas,
so the detector also drops the RFI antennas, which probably see DTV most
strongly.

Each X-engine half packs 1024 blocks (about 43 seconds) of each sent product
into one frame with ``NDArrayTimeConcat``, and sends the frames to the recv
node. Every half sends every sent product, whether or not it binds a channel.
``config/chord/recv.j2`` writes the frames of all 16 halves to files of 448
frames (about 20 minutes for each product) under
``/mnt/cs00/data/dtv/acq_<start time>``, one
directory per run, named ``dtv_<product>.<number>.h5`` for the first frame of
the file. The frames are in arrival order, and frame *n* is rows
``1024 n`` to ``1024 (n + 1)`` of the dataset. Row *n* of
``frame_metadata/COARSE_FREQ`` identifies its half, and row *n* of
``frame_metadata/FPGA_SEQ_NUM`` gives the start of its window (see
:ref:`hdf5_frames_format`). The windows are aligned in
``fpga_seq_num``, so the halves' frames cover the same time spans. A block
missing from a window is a row of ``0xFF`` bytes: ``-1`` for the mask and the
largest ``uint64`` for both values of ``dtv_stat``. A reader treats such a ``dtv_stat`` row as missing; it is not a
statistic to pass to ``pilotproxy_v3_keep``.

POST ``{"enabled": true, "valid_at_time_ns": t}`` to ``/dtv_mask_enabled`` to
apply the mask from the first frame starting at or after ``t`` (ns since the
UNIX epoch), in ``DtvRfiMask`` and in the recorded fraction, and ``false`` to
stop. ``0``, or a time the node's system clock has passed, applies from the
next whole 5 s at least 1 s ahead on that clock. The first stage to get the
POST resolves the time and the other keeps it, so ``N2Accumulate``, downstream
of ``DtvRfiMask``, records the switch at the frame where the data change. Both
log the resolved time; ``GET /config`` shows the value as posted. Each stage keeps
every POST until it applies, and a POST cancels the switches posted for its time or
later, so stages running at different speeds agree on every frame. Re-posting a
value at a later time therefore leaves an earlier switch to that value in force;
to move a switch later, post the opposite value for the old time first. The
configured value applies from startup, whatever its ``valid_at_time_ns``. POST
``{"enabled": true}`` or ``{"enabled": false}`` to ``/dtv_write_enabled`` to
start or stop sending; the change applies to whole frames. A restart returns
both to off. The ``DtvRfiMask`` log line ``DTV mask on``
or ``off`` confirms a mask change.


DTV gate
========

With ``dtv_gate: true`` (default false), ``DtvRfiMask`` writes its decision to
a gate buffer, ``dtv_gate`` (``uint8[Tc, F]``, one row per correlation frame),
in place of ``dtv_RFImask``. n2k and ``RfiMaskSum`` then read the SK mask
``rfi_RFImask``, so no block is masked twice. ``N2Accumulate`` reads the gate
as ``in_dtv_gate_buf``, one gate frame for each correlation frame, with the
same ``fpga_seq_num``, ``coarse_freq`` and time-downsampling checks as its
other inputs, and with the correlation's upchannelization factor and index
(unset means coarse channels). ``DtvRfiMask`` refuses an RFImask, mask, fine
support or statistic that is not on the coarse grid. A gate byte of 1 keeps the frequency and 0 skips it. Any other byte is
malformed: it skips like 0 and is counted in
``kotekan_N2accumulate_dtv_gate_invalid_bytes_total``, with one warning. A pair
of frames with either byte other than 1 adds nothing to the visibilities, the variance or
the valid count, as with the RFI frame mask. Its received ticks are left out of
``n_rfi_only_fpga_ticks`` and are reported only in the metrics
``kotekan_N2accumulate_frac_flagged_fpga_ticks_dtv`` and
``kotekan_N2accumulate_skipped_frames{reason="dtv"}``; the N2 metadata has no
DTV field, so its DTV-only ticks are the residual ``frame_length_fpga_ticks -
n_valid_fpga_ticks - n_rfi_only_fpga_ticks - n_pl_fpga_ticks``.
``n_dtv_mask_enabled_fpga_ticks`` is the time the switch was on, not excised
data, and overlaps all of these terms. A pair that the RFI frame mask also skips is counted as RFI. Without
``in_dtv_gate_buf``, ``N2Accumulate`` reads no gate.

A bound pilot frequency gets the ``pilotproxy_v3_keep`` decision, and every
other frequency gets 1. With ``/dtv_mask_enabled`` off, every byte is 1, and a
switch applies from the same frame as described above. An untested row of a
frequency that must be tested is skipped, counted in
``kotekan_dtvrfimask_untested_frames_total``, and does not stop the run. A node
with no ``dtv_buf`` or ``stat_buf`` (a regular node) writes 1 everywhere,
clocked by the SK mask, and needs no bundle. A node with either decides with
the detector's bundle, so a blank ``pilot_profiles_path`` stops it at startup.

The gate buffer is as deep as the correlation buffer, 4 frames on CHIME.
``N2Accumulate`` holds the previous gate frame while it reads the next, so it
refuses a gate buffer of fewer than 2 frames at startup. The
gauge ``kotekan_N2accumulate_dtv_gate_full_frames`` shows the gate frames
waiting, and ``kotekan_N2accumulate_dtv_gate_correlation_buffer_full_total``
counts the frames for which ``N2Accumulate`` found the correlation buffer full
after it waited for the gate. The buffer can be full with no wait at all, for
example when the gate frames are already there, so this count alone does not
show that the gate holds back the GPU. Read it with
``kotekan_N2accumulate_dtv_gate_wait_microseconds_total``, the time spent
waiting for gate frames.

The flag is set in ``config/chord/dtv.j2`` with ``config/chord/pathfinder.j2``,
in ``config/fengine/include/dtv_chord.j2`` (with ``dtv_apply_mask``), and in
``config/chime/dtv.j2`` with ``chime_upgrade_2numa.j2``. On CHIME, the gate
runs with or without ``dtv_enabled``, and adds the
``/updatable_config/dtv_mask_enabled`` switch.


DTV relay receiver
==================

With ``dtv_relay: true`` (default false, with ``dtv_gate``; on CHIME also
``dtv_enabled``), ``DtvRfiMask`` writes the local gate to
``host_dtv_local_gate_buffer`` and ``DtvRelayReceiver`` writes the gate that
``N2Accumulate`` reads. The receiver takes the keep bit of each relayed channel
from its pilot node: one 32-byte packet per frame and channel, carrying the
decisions of frames ``s`` and ``s - N_f``, sent to one UDP multicast group per
channel (``239.77.0.0`` plus the channel, port ``dtv_relay_port``, default
11060), matched by FPGA sequence number. It joins at most 20 groups per socket.
The relayed set, the bin membership and the permanent list ``P``
(``dtv_relay_permanent_freq_ids``) follow the dtv-relay integration guide, and
packets with another epoch or bundle hash (``dtv_relay_bundle_hash``) are refused.
The receiver checks the detector's permanent list against ``P`` only when
``detector_permanent_freq_ids`` is given; no site template sets it.
The receiver and the sender each hash their installed bundle, the first 8 bytes
of SHA-256 over ``pilot_profiles.json`` then ``weights.bin``, and stop when it
differs from ``dtv_relay_bundle_hash``. In the bundle directory,
``cat pilot_profiles.json weights.bin | sha256sum | cut -c1-16`` prints it. The
hash needs a build with OpenSSL (``-DUSE_OPENSSL=ON``); without it both stages
stop at startup.
The control, channel 37, is in the relayed set when it is masked:
``dtv_mask_control`` sets ``relay_mask_control`` on the receiver and the sender
as well as ``mask_control`` on ``DtvRfiMask``, and the control is then relayed
and gated exactly like a calibrated channel, its sister bins included. Without it
the control is not relayed, and its bins keep the local byte.

Every bin of a relayed channel is kept only when the channel's keep bit arrived
for the frame; the other bins keep the local byte. A channel whose pilot bin is
on the node takes its decision from the detector's statistic of that bin
(``stat_buf``), decided as the sender decides the packet. A frame
waits until every relayed channel on the node is resolved:

- a packet for frame ``f`` masks every waiting frame at or before ``f - 2``
  (gap);
- a frame still waiting 2 frame periods after its write is masked by the next poll
  (timeout). The time is the earliest at which a poll may mask it, equality
  included; a decision processed before that poll is used and counted in
  ``kotekan_dtvrelayreceiver_overdue_decisions_total``;
- when all but two frames of the correlation buffer are full and waiting on the
  receiver, the oldest waiting frame is masked (end of queue). The two are the
  correlator's next write and the frame ``N2Accumulate`` holds for its pair, so
  the correlator never waits on the receiver. With 4 frames, as on CHIME, a
  frame waits one frame period, and the timeout acts only if the writes stop;
- after 3 writes with no packet of a channel, frames masked by the timeout or
  the end of the queue are counted as link-down, and an error is logged after
  1 s; link-down masks nothing early;
- a frame once masked stays masked. A decision for it that arrives after it has
  left the queue, while it is among the 8 newest frames, is counted as late: a
  diagnostic, which misses a decision for a frame masked while still queued.

``/dtv_mask_enabled`` switches the receiver with the gate, from the first frame
starting at or after the switch time: a frame that starts while it is off gets
the local gate unchanged, and a frame that starts while it is on waits for its
decision or a rule even after the switch goes off. The metrics are
``kotekan_dtvrelayreceiver_released_total{channel, code}`` (code ``kept``,
``dtv``, ``no_decision``, ``gap``, ``timeout``, ``queue_end``, ``link_down``,
``epoch`` or ``off``), ``kotekan_dtvrelayreceiver_refused_packets_total{reason}``
(``recv_error`` counts failed receives),
``kotekan_dtvrelayreceiver_late_decisions_total``,
``kotekan_dtvrelayreceiver_overdue_decisions_total``,
``kotekan_dtvrelayreceiver_record_errors_total{reason}``,
``kotekan_dtvrelayreceiver_link_down{channel}``,
``kotekan_dtvrelayreceiver_link_down_alarms_total{channel}`` and
``kotekan_dtvrelayreceiver_waiting_frames``.

``relay_mode: shadow`` (``dtv_relay_mode``) runs the rules and counts and records
their codes, but every frame gets the local gate unchanged. It changes no gate, so
it does not follow ``/dtv_mask_enabled``: a shadow run records with the switch off
and no bin is masked. With ``record_dir``
(``dtv_relay_record_dir``) the receiver writes what it releases for the
dtv-relay analysis (``analysis/records.py``): one ``.npz`` per
``record_frames`` frames (default 8192) of one epoch, named
``<record_name>_<seq of the first frame>.npz``, with ``name``, ``coarse_freq``,
``seq``, ``codes`` (the per-bin code row), ``channels`` (the local relayed
channels), ``t_write``, ``t_release``, ``t_deadline`` (when the timeout fell due,
infinity without one), ``t_arrival`` (monotonic seconds of the first packet
carrying a decision for each frame and channel, NaN without one), ``t_decision``
(when the pilot's decision set the code, NaN when a rule or the switch set it),
``epoch`` and ``run`` (the UNIX time in ns at which the receiver started). A
separate thread writes the files and never replaces one: a taken name is logged
and the file written as ``<record_name>_<seq of the first frame>_<run>.npz``. At
most 4 files wait for it, and a further one is dropped and counted, so the gate
never waits for the disk; at shutdown every waiting file is written.

``relay_sister_freq_ids`` (``dtv_relay_sister_freq_ids``) limits the relay to the
listed bins, for example one sister bin for a first run. Every other bin keeps
the local gate byte, as without the relay, and the receiver joins only the
groups of channels with a listed bin. Unset, every bin of a relayed channel
waits.

``dtv_relay_timing`` sets the receiver's ``spare_frames``, ``timeout_frames``,
``link_down_frames``, ``ahead_frames`` and ``alarm_s`` (see
``DtvRelayReceiver``), for example ``{"ahead_frames": 4}`` when packets from a
pilot node that runs ahead are refused as ``ahead``. Any other key, a misspelled
one included, stops the render with the key named.


DTV relay sender
================

``dtv_relay`` also runs ``DtvRelaySender`` on the detector's statistic
(``host_dtv_stat_buffer``) of each half. For every frame it decides the
``[n_peak, d_rho]`` row of each relayed pilot bound on the half at the channel's
fixed word with ``pilotproxy_v3_keep``, as ``DtvRfiMask`` does: keep, flag, or no
decision for an untested row or ``d_rho = 0``. It sends one packet per pilot
channel to the channel's group, with the decision of the frame before, or none
when that frame was not sent. A half without a relayed pilot sends nothing. The
decisions do not depend on ``/dtv_mask_enabled``.

The stage copies the pilot rows and releases the frame before it sends. The
socket is non-blocking: a packet it cannot take at once is dropped and counted,
and the receivers' gap rule covers it. Multicast loops back to the host, for the
receiver of the other half. Without multicast (``relay_multicast: false``,
``dtv_relay_multicast``) the stage sends each channel to its ``relay_fanout``
list (``dtv_relay_fanout``) instead, and the receiver binds
``dtv_relay_interface`` on ``dtv_relay_port``. A unicast port is bound once, and
both halves of a Pathfinder node, or both domains of a CHIME host, take the same
port, so ``dtv_relay_sister_freq_ids`` must then keep a node's relayed bins in
one half or domain. The metrics are
``kotekan_dtvrelaysender_decisions_total{channel, decision}``,
``kotekan_dtvrelaysender_sent_packets_total{channel}`` and
``kotekan_dtvrelaysender_send_errors_total{channel, reason}`` (reason
``would_block``, ``no_buffers``, ``unreachable`` or ``other``).


GPU streams
===========

Every ``cudaProcess`` on a GPU shares that GPU's CUDA streams. The
F-engine and n2k stages use the default streams, with copies to the GPU on
stream 0, copies to the host on stream 1, and kernels on stream 2.
``dtv_chord.j2`` sets ``num_cuda_streams: 5`` for the detector stage. The
detector kernels are run on stream 3, and the detector products are copied to
the host on stream 4. Neither the detector nor the correlator queues behind
the other. These streams allow for the two stages to overlap, but the stages
still share the GPU's cores and memory bandwidth at the same priority.

The two stages are ordered by the voltage ring. A block is read by the
detector only after the copy that wrote it has finished on the GPU, and the
block is overwritten only after every reader has released it. In record-only
mode, n2k does not use the detector output, but a slow detector can hold the
voltage ring and back-pressure its producer, which delays n2k. With
``dtv_apply_mask``, n2k reads each block's ``dtv_RFImask``, so it waits for
that block's detector run, the ``DtvRfiMask`` step on the host, and the copy
back to the GPU (on stream 0, like the other copies to the GPU).


Pilot frequency only
====================

The detector masks only the coarse frequency that holds each pilot. A DTV channel
spans about 30 CHORD coarse frequencies on several GPU nodes; ``dtv_relay``
passes the pilot decision to the others (see DTV relay receiver), and
``dtv_relay_permanent_freq_ids`` lists the bins the relay always masks. With
``config/fengine/chord.j2``, a whole DTV channel is removed by setting
``dtv_apply_mask`` and listing its receiver IDs in each node's
``dtv_permanent_mask_freq_ids``. The Pathfinder and CHIME templates give the
detector no permanent list.


Fatal errors
============

The following errors stop the whole Kotekan instance, and the correlator with
it:

* at startup, a bundle that fails its digest checks or whose files disagree, a
  malformed bundle, a
  profile whose ``decision_version`` is not ``fine_decision_v3``, a bundle
  without ``receiver_channel_id_namespace`` or, in ``DtvRfiMask``, a bundle
  with bound channels and no ``stat_buf``, detector products with a blank
  ``pilot_profiles_path``, or a ``stat_buf`` with a bundle that cannot be read
  or has no ``fine_decision_v3`` channel with a word, or a malformed
  configuration
* at the first frame, missing or miscounted ``coarse_freq`` metadata, a listed
  receiver ID that is not on the node, a bound channel without a word, or a bound channel whose thresholds are qualified for archive
  review only
* during the run, a ``coarse_freq`` change after binding, or a CUDA or
  detector error
* in ``DtvRfiMask``, mismatched timestamps, frequencies, or layouts, a malformed
  support row, or an unevaluated row for a required frequency or, while the
  mask is on, for a bound channel

A channel without a word must therefore be removed from the bundle before the
run starts, or, with ``config/fengine/chord.j2``, listed in
``dtv_permanent_mask_freq_ids``. A node with no bundle
pilot runs with the detector disabled and writes the untested pair
``[0, 2^64 - 1]`` in every ``dtv_stat`` row.


Monitoring
==========

* At the first frame, the log has a ``bound ATSC physical channel`` line for
  each pilot, a ``reject-all limit`` line for each permanently masked ID, or a
  ``detector DISABLED`` line. These lines should be checked against the node's
  frequency map.
* ``output_chord.j2`` writes ``dtv_mask`` and ``dtv_stat``, and with
  ``dtv_apply_mask`` it also writes ``dtv_RFImask``. The ``RfiMaskSum`` counts
  then cover the DTV rejections as well.
* A bundle profile with the status ``control`` (channel 37, which has no DTV)
  has its statistic in ``dtv_stat`` like a pilot, and ``DtvRfiMask`` never
  clears it. Only channel 37 can have this status. With ``DtvRfiMask``'s
  ``mask_control`` set (``dtv_mask_control`` in ``config/chord/dtv.j2`` and
  ``config/fengine/include/dtv_chord.j2``), the control is masked like a pilot,
  so its false alarms show what the mask does to a channel without DTV. With
  ``dtv_relay`` the same switch relays the control's keep bit to its sister bins
  and gates them, as for any relayed channel (DTV relay receiver, above).
