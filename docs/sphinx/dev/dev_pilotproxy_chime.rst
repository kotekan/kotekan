CHIME detector validation
=========================

For CHIME, the detector uses 128 samples per window and 128 windows per block
(16384 samples), and for CHORD it uses 64 samples per window. A CUDA build
contains both, and ``detector_window_samples: 128`` on the detector selects the
CHIME geometry. Each bundle must match the configured window size.

On the detector, ``receiver_channel_id_namespace`` must also be set to
``chime_freq_id``. The bundle must declare this namespace at its top level and
in each profile, with ``receiver_channel_id`` values that match the metadata's
``coarse_freq`` IDs. When ``chime_channel_id`` is present, it
must agree with the generic ID. Every bundle, CHORD or CHIME, must be
``fine_decision_v3`` and declare its namespace.

``config/chime/dtv.j2`` is an optional diagnostic template for the packed
``xposed_voltage`` ring. ``chime_upgrade_2numa.j2`` includes it in each NUMA domain
when ``dtv_enabled`` is set, and ``dtv_runtime_bundle_dir`` and ``dtv_output_dir``
name the bundle and the output directory. No visibility or count consumer is
routed through the detector.
The detector drops the inputs flagged by ``bufferBadInputs``.
With ``dtv_enabled`` alone nothing is written: the two outputs have no consumer
and each frame is dropped.
``dtv_write_enabled`` writes the mask and ``dtv_stat``, with ``hdf5FileWrite``,
uncompressed, and ``record_per_frame_metadata``, so each frame stores its json
metadata rather than the full ``chordMetadata``. A restart keeps the earlier
files: each run writes into its own ``acq_`` directory under ``dtv_output_dir``.
It needs a build with ``-DUSE_HDF5=ON``, which requires HDF5, HighFive and an
HDF5 plugin directory at configure time.
For a build without HDF5, ``dtv_write_raw`` writes only ``dtv_stat``, with
``rawFileWrite``. Each raw frame then carries the full ``chordMetadata`` (149 kB),
about 13 GB per hour per GPU, and the files number on from the last one after a
restart.
A writer is the only DTV consumer that can block. When its input buffer is full
the detector waits, and the transposer then waits on the detector, so the
writer's buffers hold ``dtv_writer_buffer_frames`` frames (256, or 10.7 s). A
writer that cannot write its directory stops Kotekan, so check that
``dtv_output_dir`` is writable and has room before a run.
The detector checks the bundle's digests with OpenSSL and stops at start
without it; build with ``-DUSE_OPENSSL=ON`` so a missing library fails at
configure time.
The recorded metadata of a frame is the voltage ring's metadata with the
frame's FPGA sequence number and time. It does not carry that frame's lost
samples, which another product must supply, joined by sequence number.

``DtvRfiMask`` accepts 8192- and 16384-sample blocks, and its RFImask has the
shape ``[num_times/1024, F, 128]``. Both the visibility and count consumers
must use the same mask from this stage. A mismatch of time, frequency, or
support identity stops the pipeline. Failure recovery and pairwise masking are
not covered by this stage.

Profiles marked ``archive_review_only`` are refused for active fine
evaluation, even when they have status ``calibrated``. The candidate builder of
earlier PilotProxy releases wrote that mark, and current bundles do not carry
it. A permanent reject-all binding bypasses detector evaluation and is accepted
for these profiles.

Validation
----------

A binary and a matching bundle are read from ``PILOTPROXY_TEST_BINARY`` and
``PILOTPROXY_TEST_BUNDLE``, and the current PilotProxy source and the
``python`` directory of this checkout must be on ``PYTHONPATH``. In the
integration fixture, the bundle is copied and its fine calibration is replaced
with synthetic test thresholds, so the source bundle is never changed.

For either geometry, ``tests/test_pilotproxy_integration.py`` is run with
``-k receiver_geometry``. This test compares the masks, statistics, fine
powers, and fine support with integer CPU references, and it covers window
reversal, blocks that cross input frames, and ring reuse. The rest of the CHORD
integration suite applies to 64-sample bundles.

With a CHIME bundle and ``PILOTPROXY_SOAK_FRAMES`` set,
``-k production_geometry_soak`` runs the full CHIME detector geometry. A run of
eight frames should come before the 2048-frame run. Both cases use 2048
inputs, 16 frequencies, and 16384-sample blocks, and they cover all 23 pilots
in two frequency assignments. Memory limits, reference checks, and the scope of
these synthetic tests are described in :ref:`dev_pilotproxy_testing`.

``tests/test_dtv_rfi_mask.py::test_chime_mask_visibility_and_counts_across_ring_wrap``
checks the 16384-sample adapter with synthetic decisions, packet loss, invalid
rank support, and permanent masks. The GPU visibilities, the GPU counts, and
the RFImask counts are compared for the same accepted samples. This test does
not depend on the detector window size.

``tests/test_dtv_rfi_mask.py::test_chime_detector_mask_visibility_and_counts_across_ring_wrap``
runs the K128 detector ahead of the adapter and both GPU correlators, with
synthetic calibration, supported finite-threshold acceptance and rejection,
invalid rank support, and permanent masks. Over eight frames with ring reuse,
the visibilities and counts are checked for agreement. This test is a simple
correctness check on a small array, and it does not cover full CHIME
throughput or science qualification.

The frozen CHIME accumulation configuration uses 2560 ns per FPGA sequence
tick, 16384 samples per frame, and zero-origin pairs of adjacent even and odd
frames. ``N2Accumulate`` requires ``seq % 16384 == 0`` and pairs frames by
``(seq // 16384) % 2``. Shared pair acceptance is not enforced by the detector
adapter above. Deployed overrides, and the mapping of archived captures onto
this grid, are not covered by these tests and must be verified before use.
