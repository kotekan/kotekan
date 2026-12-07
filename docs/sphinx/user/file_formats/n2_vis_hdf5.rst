.. _n2_vis_file_format:

==========================================
N\ :sup:`2` visibility files (hdf5N2Write)
==========================================

This page describes the layout and contents of the HDF5 visibility files
produced by the kotekan :ref:`hdf5N2Write <hdf5N2Write>` stage: every dataset
and attribute, with its shape, HDF5 data type, axis labels, and meaning.
Array sizes are given symbolically; their values are set by the stage and
buffer configuration. For a worked example with concrete values, see the
deployment page below.

.. toctree::
    :maxdepth: 1

    n2_vis_hdf5_pathfinder

.. note::
   This page documents the on-disk format produced by
   ``lib/stages/hdf5N2Write.cpp``. If you add, remove, or change any dataset
   or attribute in that stage, update this page to match (see the note at the
   top of ``N2FileData::_open_or_create_file``).

Overview
========

The ``hdf5N2Write`` stage consumes single-frequency, fully accumulated
N\ :sup:`2` visibility frames (one frame per frequency channel per
accumulation bin, produced upstream by ``N2Accumulate``) and repacks them into
HDF5 files. Each file covers a fixed window of :math:`N_t` =
``num_file_t`` consecutive time bins across all :math:`N_f` science
frequency channels of the configured telescope. Within a file, arrays are
stored "transposed" with time as the *fastest-varying* (last) axis, i.e.
frequency-major, to allow large contiguous writes.

Files group :math:`N_t` consecutive accumulation bins by their absolute bin
index:

.. math::

   \texttt{abs_file_idx} = \left\lfloor \texttt{bin_abs_index} / N_t \right\rfloor,
   \qquad
   t\text{-slot in file} = \texttt{bin_abs_index} \bmod N_t .

The absolute bin index is assigned upstream by ``N2Accumulate`` and is
monotonic and safe across x/recv pipeline restarts. The index will reset
across f-engine restarts, however.
Depending on the accumulator configuration, bins
are aligned either to a fixed FPGA-tick grid or to a fixed
Earth-Rotation-Angle (ERA) grid (``bin_in_ERA: true``, with
``num_bins_per_rotation`` bins per Earth rotation and bin 0 starting at
ERA = 0 just before 2000 Jan 1 noon).

Directory layout and file naming
================================

At stage (receiver) startup, an *acquisition directory* is created under the
``base_dir``::

    <base_dir>/acq_YYYYMMDD_HHMMSS_NNNNNNNNN/

named from the UTC startup time (nanoseconds in the last field). Files being
filled live in a hidden staging directory
``<acq>/.partial/vis_<abs_file_idx>.h5`` and are renamed into the acquisition
directory once finalized. In the default ``CHORD`` file mode the final name
is::

    vis_<abs_file_idx:010d>_<YYYYMMDDT_HHMMSS>_<NNNNNNNNN>.h5

where the timestamp (UTC, with 9-digit nanosecond suffix) is the time of the
*earliest* FPGA tick contained in the file. (In the legacy ``CHIME`` file
mode the name is instead a 9-digit count of seconds since instrument start
plus a frequency suffix, ``NNNNNNNNN_0000.h5``.)

A file is finalized (flushed, closed, renamed) when (a) all
:math:`N_f \times N_t` (frequency, time) slots have been filled, (b) no new
frame has arrived for it for ``late_frame_grace_seconds`` while later data
flows, or (c) kotekan shuts down. Frames arriving after their window was
finalized are dropped. A file may therefore be *partially filled*: missing
(frequency, time) slots are zero-filled in all datasets, ``/frames_added`` is
0 there, and ``frac_lost`` stays at its default of 1.0 (see
`Completeness tracking and configuration snapshots`_).

Dimensions, conventions, and data types
=======================================

Dimension symbols
-----------------

.. list-table::
   :header-rows: 1
   :widths: 12 22 66

   * - Symbol
     - Axis label
     - Meaning
   * - :math:`N_f`
     - ``frequency``
     - frequency channels (``num_file_f`` attribute; by default the
       telescope's science band, times :math:`U` for upchannelized data)
   * - :math:`N_p`
     - ``product``
     - correlation products; :math:`N_e(N_e+1)/2` for the ``FullUpperTri``
       layout
   * - :math:`N_e`
     - ``element``
     - correlator inputs (typically 2 polarizations per dish)
   * - :math:`N_{ev}`
     - ``eigenval`` / ``eigenvec``
     - eigenvalue/eigenvector pairs (``num_ev``; may be 0)
   * - :math:`N_t`
     - ``time``
     - time bins per file (``num_file_t``)
   * - :math:`N_d`
     - ``dish``
     - dish slots in the telescope description (``num_dishes``)
   * - :math:`N_k`
     - ``threshold``
     - RFI excision threshold slots (``MAX_NUM_RFI_THRESHOLDS`` = 8)
   * - --
     - ``pol_product``
     - 3: polarization pairs (XX, XY, YY)
   * - --
     - ``xyz``
     - 3: Cartesian components

Conventions
-----------

**Axis labels.**
Every dataset created by the stage carries a string-array attribute ``axis``
naming its dimensions in order, e.g. ``/vis`` has
``axis = ["frequency", "product", "time"]``. (Under ``/index_map`` the
input tables are indexed by ``element`` and ``dish_positions_in_grid_coords``
by ``dish``; see below.)

**Frequency axis.**
Index :math:`f` along the ``frequency`` axis corresponds to FPGA channel
``freq_id`` :math:`= f_{\min} + f`, where :math:`f_{\min}` is the
telescope's first science channel, or the stage's ``min_freq_id``. The
physical centre frequency and width of each channel are in
``/index_map/freq``. The telescope may have more channels in total
(``num_telescope_f``) than are written (``num_file_f``).

Upchannelized data (``freq_upchan_factor`` attribute :math:`U > 1`) splits
each FPGA channel into :math:`U` fine channels, stored next to each other:
index :math:`f` is fine channel :math:`u = f \bmod U` of
``freq_id`` :math:`= f_{\min} + \lfloor f / U \rfloor`. Fine channel
:math:`u` is centred :math:`(u + 1/2)/U - 1/2` FPGA channel widths above
the FPGA channel's centre in odd Nyquist zones, and as far below it in even
ones, where the fine channels count down in frequency. It is :math:`1/U` as
wide.
``/index_map/freq_id`` and ``/index_map/freq_upchan_index`` give
``freq_id`` and :math:`u` of each index.

**Product ordering (FullUpperTri).**
Products enumerate the upper triangle of the :math:`N_e \times N_e`
visibility matrix, including autocorrelations, row-major:
:math:`(0,0), (0,1), \dots, (0,N_e{-}1), (1,1), (1,2), \dots,
(N_e{-}1,N_e{-}1)`. The pair for product :math:`p` is stored in
``/index_map/prod`` as ``(input_a, input_b)`` with ``input_a <= input_b``;
``input_a`` is the row and ``input_b`` the column of the matrix entry
:math:`V_{ab}`. The lower triangle is the complex conjugate. Product ids
always index the file's own element axis; ``/index_map/prod`` is
authoritative. Compact subset layouts (e.g. ``DishInputs``) carry fewer
elements than the full array: the ``input_list`` attribute gives, per file
element, the corresponding element index of the full array in
``input_order``; the per-element tables under ``/index_map`` and the
per-element attributes (``main_array_grid_indices``, ``feed_positions_m``)
are already gathered through it.

**Element ordering.**
The mapping from element index to physical input (dish, polarization) is
given by the ``input_order`` attribute; see :ref:`element_order` for the
defined orderings. Per-element grid positions are in the
``main_array_grid_indices`` and ``feed_positions_m`` attributes, in the
same element order.

**Time scales.**
Two time scales appear throughout: *instrument time* (``*_t_inst_ns``, also
``frame0_unix_ns``), nanoseconds since the UNIX epoch, defined by the
(ideally GPS-disciplined) FPGA clock; and *UT1* (``*_ut1_ns``), nanoseconds
since the J2000(UT1) epoch. Their difference is ``delta_UT1_inst``
(seconds). ERA is the Earth Rotation Angle in degrees :math:`[0, 360)`;
ERAL is the *local* ERA,
:math:`\mathrm{ERAL} = \mathrm{ERA} + \lambda_{\mathrm{ITRS}} + s'`, with
:math:`\lambda_{\mathrm{ITRS}}` the telescope's ITRS longitude. ``xp_as`` /
``yp_as`` are the polar motion components in arcseconds.

**FPGA ticks.**
One FPGA tick (sequence number increment) is one F-engine spectrum, of
duration ``fpga_seq_length_ns``. Tick 0 occurs at instrument time
``frame0_unix_ns``.

**Complex data.**
Complex datasets use an HDF5 compound type ``{r: float32, i: float32}``;
h5py reads them natively as ``complex64``.

**Sentinels.**
A quantity that no stage has computed holds a fixed value, a sentinel, in
place of a measurement: ``erms`` = -1 or -FLT_MAX, ``gain`` = -1+0j when the
accumulator has no gains buffer, ``radiometer_chi2`` = -1, and
``eval`` / ``evec`` = 0 when no eigensolver ran.
Which of these are real in a given acquisition depends on the deployed
pipeline. ``flags`` is not among them: 1.0 is a good element and 0.0 a bad
one, so a pipeline with no flagging stage reports every element as good
rather than holding a sentinel.

**CHIME file mode.**
With ``file_mode == CHIME`` (legacy), the flag-like datasets
(``vis_weight``, ``flags``, ``valid_fpga_count``, ``rfi_fpga_count``,
``rfi_only_fpga_count``, ``pl_fpga_count``, ``variance_pair_count``,
``frac_lost``, ``frac_rfi``, ``frac_rfi_only``, ``frac_pl``) live under a ``/flags`` group instead of the
root. Everything below assumes the default ``CHORD`` mode (all datasets at
the root).

Root attributes
===============

All attributes are attached to the file's root group. Scalar HDF5 types are
given as NumPy-style names.

Format versions
---------------

``CHORD_0.1``
   ``rfi_frame_excision_enabled``, ``rfi_frame_excision_num``,
   ``rfi_frame_excision_threshold``, ``rfi_frame_excision_fraction`` and
   ``fringestop_enabled`` have a leading ``frequency`` axis.

``CHORD_0.0``
   These five datasets start at the ``time`` axis. Some CHORD pathfinder files
   written from November 2026 have the ``frequency`` axis but still carry this
   version, so readers of old files should check the ``axis`` attribute.

File identity and structure
---------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 12 58

   * - Attribute
     - Type
     - Description
   * - ``version``
     - string
     - File format version; ``"CHORD_0.1"``. See `Format versions`_.
   * - ``file_mode``
     - string
     - ``"CHORD"`` or ``"CHIME"`` (see Conventions).
   * - ``abs_file_idx``
     - uint64
     - Absolute file index (= ``bin_abs_index`` / :math:`N_t`); also the
       first number in the file name.
   * - ``num_file_t``
     - uint64
     - Time bins per file, :math:`N_t`.
   * - ``num_file_f``
     - uint64
     - Frequency channels in the file, :math:`N_f`.
   * - ``freq_upchan_factor``
     - uint64
     - Fine channels :math:`U` per FPGA channel; 1 if not upchannelized.
   * - ``num_telescope_f``
     - uint64
     - Total telescope channels.
   * - ``num_elements``
     - uint32
     - Correlator inputs, :math:`N_e`.
   * - ``num_prod``
     - uint32
     - Correlation products, :math:`N_p`.
   * - ``num_ev``
     - uint32
     - Eigenpairs, :math:`N_{ev}`.
   * - ``n2_layout``
     - string
     - Visibility matrix packing: ``FullUpperTri``,
       ``RedundantBaselineAvg``, ``Autocorrelations``, ``InputANDMasked``,
       ``InputORMasked``, ``GeneralSubset``, or ``DishInputs`` (a compact
       frame holding the dense triangle over the connected elements, those
       whose dish type is not ``Missing``; see the ``input_list`` attribute).
   * - ``input_list``
     - int32 array
     - Compact subset layouts only: the element index, in ``input_order``,
       of each of the file's elements. ``DishInputs`` holds the connected
       elements, derived from the telescope's ``dish_inputs`` table.
   * - ``input_order``
     - string
     - Element ordering of the data (an ``ElementOrder`` name; see
       :ref:`element_order`).
   * - ``err_sq_lim``
     - float32
     - Truncation limit for ``vis``: each component is within
       :math:`\sqrt{0.5 \cdot \mathrm{err\_sq\_lim} / w}` of the accumulated
       value, where :math:`w` is the stored ``vis_weight``. For independent,
       uniformly distributed rounding errors, the estimated added variance is
       at most ``err_sq_lim`` / 3 of the estimated noise variance. 0 disables
       truncation.
   * - ``weight_fixed_precision``
     - float32
     - Relative truncation limit for ``vis_weight``. 0 means not truncated.
   * - ``num_dishes``
     - uint64
     - Dish slots in the telescope description, :math:`N_d`.
   * - ``digital_gains_source_file``
     - string
     - Path of the gains file copied into ``/digital_gains`` (only present
       when gains are configured).
   * - ``digital_gains_source_file_modified``
     - string
     - Only present (value ``"true"``) if the gains file changed on disk
       between file creation and flush.

Telescope geometry and timing
-----------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 16 54

   * - Attribute
     - Type
     - Description
   * - ``instrument_name``
     - string
     - Telescope name, e.g. ``"CHORDTelescope"``.
   * - ``nyquist_zone``
     - uint8
     - Sampling Nyquist zone.
   * - ``gps_time_enabled``
     - bool
     - True if the FPGA timestamp is GPS-disciplined (absolute times are
       trustworthy).
   * - ``frame0_unix_ns``
     - int64
     - Instrument time of FPGA tick 0, ns since the UNIX epoch.
   * - ``fpga_seq_length_ns``
     - uint64
     - Duration of one FPGA tick, ns.
   * - ``itrs_lat_deg``
     - float64
     - Telescope origin ITRS latitude, degrees.
   * - ``itrs_lon_deg``
     - float64
     - Telescope origin ITRS longitude, degrees.
   * - ``grid_orientation``
     - float64[9]
     - Row-major 3x3 rotation matrix from topocentric coordinates to the
       dish grid frame.
   * - ``dish_orientation``
     - float64[9]
     - Row-major 3x3 rotation matrix from topocentric coordinates to the
       dish pointing frame.
   * - ``grid_size_x``, ``grid_size_y``
     - uint64
     - Dish grid dimensions.
   * - ``feed_separation_x_m``, ``feed_separation_y_m``
     - float64
     - Grid spacing in metres.
   * - ``main_array_grid_indices``
     - int64[:math:`N_e`, 2]
     - Per-element (x, y) grid indices in element order; (-1, -1) for
       inputs not in the main array.
   * - ``feed_positions_m``
     - float64[:math:`N_e`, 3]
     - Per-element 3D feed positions in the grid frame, metres (includes
       per-feed displacements from the fiducial station position).
   * - ``dish_coelev_deg``
     - float64
     - Commanded dish co-elevation, degrees. Absent if the pointing was not set.

.. note::
   Files written by older kotekan builds may lack some of these attributes
   or use older names: ``itrs_lat_deg`` / ``itrs_lon_deg`` were previously
   ``origin_itrs_lat_deg`` / ``origin_itrs_lon_deg``, and ``input_order``,
   ``grid_size_x``, ``grid_size_y``, ``feed_separation_x_m``,
   ``feed_separation_y_m``, ``main_array_grid_indices``,
   ``feed_positions_m``, ``err_sq_lim``, and ``weight_fixed_precision`` were
   added later. Files without the truncation attributes are not truncated.

Earth orientation parameter (EOP) table
---------------------------------------

Six parallel array attributes store the EOP table that was loaded when the
file was created, one entry per tabulated epoch (typically daily entries
spanning the acquisition). All have the same length :math:`n`. They are
omitted entirely if the telescope has no EOP table loaded.

.. list-table::
   :header-rows: 1
   :widths: 30 14 56

   * - Attribute
     - Type
     - Description
   * - ``EOP_t_inst_ns``
     - int64[n]
     - Epochs, instrument time (ns, UNIX epoch).
   * - ``EOP_t_ut1_ns``
     - int64[n]
     - Epochs, UT1 (ns since J2000(UT1)).
   * - ``EOP_delta_UT1_inst``
     - float64[n]
     - UT1 - instrument time, seconds.
   * - ``EOP_ERA_deg``
     - float64[n]
     - Earth Rotation Angle, degrees.
   * - ``EOP_xp_as``
     - float64[n]
     - Polar motion :math:`x_p`, arcseconds.
   * - ``EOP_yp_as``
     - float64[n]
     - Polar motion :math:`y_p`, arcseconds.

Index maps (``/index_map``)
===========================

Static lookup tables describing the axes. The input tables (``dish_idx``
through ``label`` below) have one row per element of the file,
:math:`N_e` rows indexed like the ``element`` axis of ``/evec``, ``/gain``
and ``/flags`` and like the ``input_a``/``input_b`` entries of ``prod``, so
a product's inputs read straight into them. Full layouts hold the whole
array in the file's ``input_order`` (:math:`N_{pol} \times N_d` rows);
compact subset layouts hold the elements named by the ``input_list``
attribute, in the N2 layout's element order. Each row names the dish the
element belongs to and its polarization, and copies that dish's entry from
the telescope's ``dish_inputs`` configuration. Dishes not populated in the
configuration hold type ``Missing`` (-1) and label ``"Missing"``, so in a full
layout their elements read ``"MissingX"``, ``"MissingY"``; compact layouts
leave them out.

.. list-table::
   :header-rows: 1
   :widths: 24 14 22 40

   * - Dataset
     - Shape
     - Type
     - Description
   * - ``freq``
     - (:math:`N_f`)
     - compound {centre: f8, width: f8}
     - Centre frequency and channel width in MHz of each ``frequency``
       index.
   * - ``freq_id``
     - (:math:`N_f`)
     - u4
     - FPGA channel of each ``frequency`` index.
   * - ``freq_upchan_index``
     - (:math:`N_f`)
     - u4
     - Fine channel :math:`u` within the FPGA channel; 0 if not
       upchannelized.
   * - ``prod``
     - (:math:`N_p`)
     - compound {input_a: u2, input_b: u2}
     - Element-index pair :math:`(a, b)`, :math:`a \le b`, for each
       ``product`` index (row/column of the visibility matrix).
   * - ``dish_idx``
     - (elements)
     - int64
     - Index of the dish each element belongs to: its row in
       ``dish_positions_in_grid_coords`` and in the ``dish_inputs``
       configuration.
   * - ``pol``
     - (elements)
     - int32
     - Polarization index of each element, 0-based.
   * - ``grid_x_idx``
     - (elements)
     - int64
     - East--west dish grid column of each element's dish.
   * - ``grid_y_idx``
     - (elements)
     - int64
     - North--south dish grid row of each element's dish.
   * - ``dish_positions_in_grid_coords``
     - (:math:`N_d`, 3)
     - float64
     - Dish positions in metres in the grid coordinate frame (grid index x
       dish separation); one entry per dish.
   * - ``feed_pos_disp_m``
     - (elements, 3)
     - float64
     - Feed position displacement from the nominal grid position, metres.
   * - ``coelev_disp_deg``
     - (elements)
     - float64
     - Co-elevation pointing offset from the commanded ``dish_coelev_deg``,
       degrees.
   * - ``type``
     - (elements)
     - int32
     - Dish type enum: -1 = ``Missing`` (element of an unpopulated dish),
       0 = ``ArrayDish``, 1 = ``RFIDish``.
   * - ``label``
     - (elements)
     - variable-length string
     - Per-element label: the dish label with the polarization name
       appended, e.g. ``A01X`` and ``A01Y`` for the two inputs of dish
       ``A01``.

Visibility and per-(frequency, time) datasets
=============================================

These carry the science data. Datasets marked **[c]** are written with the
configured compression filter (see
`Chunking, compression, and reading the files`_); all others are
uncompressed.

.. list-table::
   :header-rows: 1
   :widths: 24 22 12 42

   * - Dataset
     - Shape (axes)
     - Type
     - Description
   * - ``vis`` **[c]**
     - (:math:`N_f`, :math:`N_p`, :math:`N_t`)
     - complex64
     - Accumulated visibilities :math:`V_{ab}`, normalized per valid FPGA
       sample (i.e. the mean correlation over the samples actually
       accumulated). Product ordering per ``/index_map/prod``. Truncated
       below the noise when the ``err_sq_lim`` attribute is nonzero.
   * - ``vis_weight`` **[c]**
     - (:math:`N_f`, :math:`N_p`, :math:`N_t`)
     - float32
     - Statistical weight of each visibility, an inverse-variance estimate
       computed by ``N2Accumulate`` from the scatter of sub-integrations
       (estimator selected by the accumulator's ``variance_mode``). 0 where
       the visibility is missing or invalid. Truncated when the
       ``weight_fixed_precision`` attribute is nonzero.
   * - ``eval`` **[c]**
     - (:math:`N_f`, :math:`N_{ev}`, :math:`N_t`)
     - float32
     - Eigenvalues from a per-frequency eigen-decomposition of the
       visibility matrix. The dataset exists (with zero extent) even when
       :math:`N_{ev} = 0`.
   * - ``evec`` **[c]**
     - (:math:`N_f`, :math:`N_{ev}`, :math:`N_e`, :math:`N_t`)
     - complex64
     - Corresponding eigenvectors, packed (eigenpair, element).
   * - ``erms``
     - (:math:`N_f`, :math:`N_t`)
     - float32
     - RMS of residual visibilities after removing the modelled eigenmodes.
       Sentinel (-1 or -FLT_MAX) when not computed. Other negative values
       mean the decomposition did not converge or a tested eigenvalue was not
       positive; the eigenpairs are kept.
   * - ``gain``
     - (:math:`N_f`, :math:`N_e`, :math:`N_t`)
     - complex64
     - The calibration gain of each input, as posted to the X-engine
       (bufferGains). With each integration the accumulator records the
       newest gains it has when it writes the integration. The gains are
       not applied: ``vis`` is not calibrated. -1+0j when the accumulator
       has no gains buffer. The F-engine's digital gains are not these;
       they are in ``/digital_gains``.
   * - ``flags``
     - (:math:`N_f`, :math:`N_e`, :math:`N_t`)
     - float32
     - Per-input flags, 1.0 for a good element and 0.0 for a bad one: the
       bad feed mask the X-engine applied, folded over the integration (an
       element flagged at any point in it is flagged). All 1.0 when no mask
       is wired into the accumulator.
   * - ``radiometer_chi2``
     - (:math:`N_f`, :math:`N_t`, 3)
     - float32
     - Radiometer-equation consistency statistic (chi-squared) per
       polarization product (XX, XY, YY). Sentinel -1 when the test stage is
       not running.
   * - ``frames_added``
     - (:math:`N_f`, :math:`N_t`)
     - uint8
     - 1 where an input frame was received and written into this
       (frequency, time) slot, 0 where the slot is zero-filled.
   * - ``valid_fpga_count``
     - (:math:`N_f`, :math:`N_t`)
     - uint64
     - Number of FPGA ticks actually accumulated into the bin (after RFI and
       packet-loss excision).
   * - ``rfi_fpga_count``
     - (:math:`N_f`, :math:`N_t`)
     - uint64
     - FPGA ticks excised by the RFI mask (may overlap packet loss).
   * - ``rfi_only_fpga_count``
     - (:math:`N_f`, :math:`N_t`)
     - uint64
     - FPGA ticks excised by RFI only (excluding ticks also lost to packet
       loss).
   * - ``pl_fpga_count``
     - (:math:`N_f`, :math:`N_t`)
     - uint64
     - FPGA ticks lost to packet loss.
   * - ``variance_pair_count``
     - (:math:`N_f`, :math:`N_t`)
     - uint64
     - Number of accepted frame pairs with samples in both frames, the
       :math:`k` of the ``EvenOddPosDef`` weight :math:`N k / Q` (see
       ``N2Accumulate``). Counted in either ``variance_mode``; summed by
       ``N2TimeDownsample``. Weights from fewer than about 4 pairs are
       heavy-tailed, so cut on this count before using ``vis_weight``. 0 in
       slots with no received frame. Files from older builds lack this
       dataset.
   * - ``frac_lost``
     - (:math:`N_f`, :math:`N_t`)
     - float32
     - Fraction of the nominal bin not accumulated:
       1 - ``valid_fpga_count`` / ``frame_length_fpga_ticks``. Defaults to
       1.0 in slots with no received frame.
   * - ``frac_rfi``
     - (:math:`N_f`, :math:`N_t`)
     - float32
     - ``rfi_fpga_count`` / ``frame_length_fpga_ticks``.
   * - ``frac_rfi_only``
     - (:math:`N_f`, :math:`N_t`)
     - float32
     - ``rfi_only_fpga_count`` / ``frame_length_fpga_ticks``.
   * - ``frac_pl``
     - (:math:`N_f`, :math:`N_t`)
     - float32
     - ``pl_fpga_count`` / ``frame_length_fpga_ticks``.

Per-time-bin metadata datasets
==============================

All are 1-D of length :math:`N_t` (axis ``time``) unless noted. "Bin" values
refer to the *nominal* accumulation bin on the upstream bin grid;
"time-centre" values refer to the midpoint of the data actually accumulated.
Identical values are shared by all frequencies of a time slot (the writer
verifies consistency, within ns-level tolerance, as frames arrive), except in
the datasets with a frequency axis, which hold one value per stream.

.. list-table::
   :header-rows: 1
   :widths: 32 14 54

   * - Dataset
     - Type
     - Description
   * - ``fpga_start_tick``
     - uint64
     - FPGA sequence number of the first tick accumulated into the bin.
       Also determines the final file name (earliest tick in the file).
   * - ``frame_length_fpga_ticks``
     - uint64
     - Nominal accumulated length of the bin in FPGA ticks.
   * - ``bin_abs_index``
     - uint64
     - Absolute (restart-safe) accumulation bin counter (see Overview).
       Unfilled slots hold :math:`2^{64}-1`.
   * - ``time_center_t_inst_ns``
     - int64
     - Instrument time at the midpoint of the accumulated data, ns
       (UNIX epoch).
   * - ``time_center_ut1_ns``
     - int64
     - UT1 at the same midpoint, ns since J2000(UT1).
   * - ``bin_t_inst_ns``
     - int64
     - Instrument time at the nominal bin centre, ns (UNIX epoch).
   * - ``bin_ut1_ns``
     - int64
     - UT1 at the nominal bin centre, ns since J2000(UT1).
   * - ``bin_delta_ut1_inst``
     - float64
     - UT1 - instrument time at the bin centre, seconds.
   * - ``bin_ERA_deg``
     - float64
     - Earth Rotation Angle at the nominal bin centre, degrees
       :math:`[0, 360)`.
   * - ``bin_xp_as``, ``bin_yp_as``
     - float64
     - Polar motion :math:`x_p`, :math:`y_p` at the bin centre, arcseconds.
   * - ``bin_start_ERA_deg``, ``bin_end_ERA_deg``
     - float64
     - ERA at the nominal bin edges; with ERA binning these are exact
       multiples of the bin width.
   * - ``bin_start_ERAL_deg``, ``bin_end_ERAL_deg``
     - float64
     - Local ERA (ERA + ITRS longitude + :math:`s'`) at the bin edges,
       degrees.
   * - ``rfi_frame_excision_enabled``
     - bool (:math:`N_f`, :math:`N_t`)
     - Whether second-stage (frame-level) RFI excision was active for this
       frequency and bin. Each frequency comes from one stream, and the
       streams switch independently. Channels listed in RfiFrameMask's
       ``rfi_first_stage_excision_exempt_freq_ids`` are not excised.
       RfiFrameMask can change its settings within a bin. This dataset and
       the three below record the settings of the last input frame in the bin.
   * - ``rfi_frame_excision_num``
     - int32 (:math:`N_f`, :math:`N_t`)
     - Number of active excision thresholds (<= :math:`N_k`); only the
       first this many entries of the two datasets below are meaningful.
   * - ``rfi_frame_excision_threshold``
     - float32 (:math:`N_f`, :math:`N_t`, :math:`N_k`)
     - Spectral-kurtosis thresholds, in sigma, used for excision.
   * - ``rfi_frame_excision_fraction``
     - float32 (:math:`N_f`, :math:`N_t`, :math:`N_k`)
     - Fraction of samples above the corresponding threshold required to
       trigger excision.
   * - ``frac_rfi_first_stage_enabled``
     - float32 (:math:`N_f`, :math:`N_t`)
     - Fraction of the bin during which first-stage (GPU, SK-based) RFI
       excision was enabled. A switch applies from the first input frame
       starting at or after its scheduled time, on the GPU and in this count.
       N2Accumulate reads the switch only when
       ``rfi_first_stage_enabled_updatable_config`` is set; otherwise this is
       1.0 whatever the GPU state. Channels listed in cudaRFISKtilde's
       ``rfi_first_stage_excision_exempt_freq_ids`` are counted as enabled
       here although they are not excised.
   * - ``frac_dtv_mask_enabled``
     - float32 (:math:`N_f`, :math:`N_t`)
     - Fraction of the bin during which the DTV mask (DtvRfiMask) was applied.
       A switch applies from the first input frame starting at or after its
       scheduled time, in DtvRfiMask and in this count. A posted time of 0, or
       one the node's system clock has passed, applies from the next whole 5 s
       at least 1 s ahead in both. N2Accumulate
       reads the switch only when ``dtv_mask_enabled_updatable_config`` is set;
       otherwise this is 0.0.
   * - ``fringestop_enabled``
     - bool (:math:`N_f`, :math:`N_t`)
     - Whether fringestopping was enabled for this frequency and bin. Only ``ArrayDish``
       inputs receive a phase correction. ``RFIDish`` and ``Missing`` inputs
       contribute a factor of 1, so a mixed product retains the array
       dish's correction. Use ``input_a`` and ``input_b`` from ``/index_map/prod``
       to index ``/index_map/type`` directly, even for ``DishInputs``.

Completeness tracking and configuration snapshots
=================================================

``/frames_added``
   (:math:`N_f`, :math:`N_t`), uint8. The authoritative mask of which
   (frequency, time) slots actually contain data. Files finalized by the
   grace-period or shutdown paths are partially filled; *always* check this
   mask (or equivalently ``frac_lost`` < 1) before interpreting zeros in the
   data datasets as measurements.

``/config_json``
   1-D, variable-length strings, unlimited maximum extent (chunk size 8),
   appended at every file flush. Each element is one JSON document recorded
   by kotekan's :ref:`Config Tracker <user_config>`: snapshots of the running
   kotekan configurations in the pipeline (the writer's process and upstream
   senders) and of the FPGA configuration fetched from the FPGA controller.
   Each document carries the keys ``config`` (the configuration tree
   itself), ``json_hash``, ``kotekan_version``, ``kotekan_git_commit_hash``,
   ``kotekan_build_branch``, and ``kotekan_cmake_options``. Empty if the
   tracker is disabled.

Bad feed mask group (``/bad_feed_mask``)
========================================

Present when the writer's ``in_bad_feed_mask_buf`` input is wired. Each X-engine
half applies a bad feed mask to the correlation frames of the frequencies it
processes and sends that mask downstream once per correlation frame; the writer
records every stream's masks over the file's FPGA tick span, one row per mask
frame. Rows lie on the streams' common grid of ``time_downsampling_fpga`` samples
(the correlation frame length): the first row is the last grid sample at or
before the span start, the last row the last grid sample before the span end.
The ``stream`` axis has ``num_bad_feed_mask_streams`` entries, one per X-engine
half; stream ``k`` owns the frequency ids ``f`` with
``(f - min_science_freq_id) % num_bad_feed_mask_streams == k``. Where a stream's
frame did not reach the writer before its row was written, including every row
before a stream's first frame, the row holds -1. The writer stops on a mask
frame whose frequencies lie outside the science band or belong to more than one
stream, on a stream whose frequency list changes, on a second frame for a
sample already held, and on data at a frequency that its registered stream does
not list. The mask's element axes are the telescope's polarizations and dishes
in the fiducial element order (the mask buffer's ``[P, D]`` shape), independent
of the file's ``input_order`` and layout. ``/flags`` remains the per-integration
record: the same masks folded over each bin by ``N2Accumulate``.

.. list-table::
   :header-rows: 1
   :widths: 26 22 22 30

   * - Dataset
     - Shape
     - Type
     - Description
   * - ``mask``
     - (time, streams, pols, dishes)
     - int8
     - The applied mask: 1 = good, 0 = bad, -1 = the stream's frame for this row
       did not arrive.
   * - ``fpga_seq_num``
     - (time)
     - uint64
     - Absolute FPGA sequence number of the first sample each row was applied to.
   * - ``stream_freq_id``
     - (streams, freqs)
     - int32
     - The coarse frequency ids each stream's masks were applied to, -1 padded;
       all -1 for a stream that had not sent a frame when the file closed.

Digital gains group (``/digital_gains``)
========================================

Only present when gains are configured (``baseband_gain_file`` pointing to a
local gains archive, or ``baseband_gain_host_info`` naming an FPGA-controller
config block to fetch it from over HTTP; the fetched copy is cached as
``<acq>/.partial/baseband_gains.h5``). The gains archive is copied
*verbatim* (``H5Ocopy`` of its root group) into every output file, so its
internal layout follows the ``pychfpga`` ``DigitalGainArchive`` format, not
the conventions above. Typical contents:

**Group attributes** (from the source archive): ``acquisition_name``,
``archive_version``, ``collection_server``, ``instrument_name``, ``notes``,
``system_user``, ``type``, ``version``; plus ``selected_update_idx``
(int32), added by the writer: the index along ``update_time`` that was
current for this acquisition (configuration ``baseband_gain_update_idx`` =
-1 selects the latest entry).

.. list-table::
   :header-rows: 1
   :widths: 26 22 22 30

   * - Dataset
     - Shape
     - Type
     - Description
   * - ``gain_coeff``
     - (updates, channels, inputs)
     - complex64
     - Complex gain coefficient per update, FPGA channel (full band), and
       input.
   * - ``gain_exp``
     - (updates, inputs)
     - int32
     - Per-input binary exponent; the applied gain is
       ``gain_coeff`` x 2\ :sup:`gain_exp`.
   * - ``compute_time``
     - (updates, inputs)
     - float64
     - UNIX time at which each input's gains were computed.
   * - ``update_id``
     - (updates)
     - string
     - Identifier of each gain update.
   * - ``index_map/freq``
     - (channels)
     - compound {centre: f8, width: f8}
     - Centre/width in MHz of the FPGA channels (full band, not just the
       science band).
   * - ``index_map/input``
     - (inputs)
     - compound {chan_id: u2, correlator_input: S32}
     - Channel id and correlator input serial for each input.
   * - ``index_map/update_time``
     - (updates)
     - float64
     - UNIX time of each gain update.

The root attribute ``digital_gains_source_file`` records the source path.

Chunking, compression, and reading the files
============================================

Chunking
--------

One-dimensional datasets use a single chunk equal to their full extent.
Multi-dimensional datasets are chunked with each dimension capped by a
per-axis block size from the stage configuration: ``frequency`` by
``blocksize_f``, ``product`` and ``element`` by ``blocksize_p``, ``time`` by
``blocksize_t``; zero-length dimensions get chunk extent 1.

Compression
-----------

The four large datasets ``/vis``, ``/vis_weight``, ``/eval``, and ``/evec``
are written with the configured compression; all other datasets are
uncompressed. The options are:

* ``compression: none`` (default) --- no filter;
* ``compression: deflate`` --- zlib at ``compression_level`` (default 4);
* ``use_bitshuffle: true`` --- the *bitshuffle* HDF5 filter (filter id
  32008), with ``compression`` selecting the backend codec (``none``,
  ``lz4``, or ``zstd``).

When bitshuffle is used, readers must have the plugin available: in Python,
``import hdf5plugin`` (or having the bitshuffle plugin on
``HDF5_PLUGIN_PATH``) before reading those datasets with h5py. Note that
h5py's ``Dataset.compression`` property reports ``None`` for third-party
filters; inspect the dataset creation property list to see them.

Minimal reading example
-----------------------

.. code-block:: python

    import h5py, hdf5plugin  # hdf5plugin registers the bitshuffle filter
    import numpy as np

    with h5py.File("vis_<idx>_<timestamp>.h5") as f:
        freq = f["index_map/freq"]["centre"]      # MHz, (Nf,)
        prod = f["index_map/prod"][:]             # (input_a, input_b)
        good = f["frames_added"][:].astype(bool)  # (freq, time) validity
        vis  = f["vis"][:]                        # (freq, prod, time) complex64
        w    = f["vis_weight"][:]
        t    = f["time_center_t_inst_ns"][:] * 1e-9   # UNIX seconds
        vis[~good[:, None, :].repeat(vis.shape[1], 1)] = np.nan
