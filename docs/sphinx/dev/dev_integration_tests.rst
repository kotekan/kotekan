.. _dev_integration_tests:

X-engine integration tests
==========================

Level 1 checks one X-engine node with synthetic inputs. It covers the N2
correlator, upchannelizer, BB and FRB beamformers, RFI and packet-loss
masks and, on CHIME, HFB timing. It excludes network input, network output,
the FRB back-end and real-time performance. Level 2 measures response,
sensitivity and noise against quantitative models. Run both levels by hand.

Running a test
--------------

Build kotekan with CUDA and the test generators. The Python checks use
NumPy, h5py, hdf5plugin, PyYAML and Jinja2. Level 2 also uses Astropy
and ERFA for tracking and FFTW for correlated sky noise. Run
the CPU controls and an example GPU test as follows.

.. code-block:: bash

   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON -DWITH_TESTS=ON -DUSE_FFTW=ON
   cmake --build build -j 8
   python python/integration-tests/regressions.py
   nvidia-smi
   export CUDA_VISIBLE_DEVICES=0
   python python/integration-tests/run.py --tel pathfinder --test timing \
       --out /scratch/$USER/level1 --kotekan build/kotekan/kotekan --keep

Choose an idle device on a shared node and a different REST port per
process with ``--port``. The telescope choices are ``pathfinder``,
``chord`` and ``chime``. Budget space for every member of a comparison
before starting it. For example, T10 saves up to 16 N2 frequencies per
integration. At 2048 inputs, 360 integrations and 12 bytes per product,
that alone takes about 135 GiB before compression. Leave space for the
other writers, logs and failed runs.

Use ``--variant`` to select individual cases. T5, T8 and T9 always run
all members of their comparison. Level 1 has 26 runs per
telescope, including the T7 REST update. The optional short T10 run
checks the pipeline without requiring a memory growth measurement.

=========  ======================  ==============================================
Test       ``--test``              Runs
=========  ======================  ==============================================
T1         ``timing``              seq0, seqlarge
T2         ``phases``              bb, frb2, offgrid, n2
T3         ``quantization``        noise
T4         ``overflow``            full_scale, full_scale_tone
T5         ``gains``               reference, scaled
T6         ``dishes``              onehot, pairs, half
T7         ``beams``               grid, manual, updates
T8         ``packetloss``          reference, sparse, dense
T9         ``badfeeds``            full_reference, full, half_reference, half
T9r        ``badfeeds_rest``       rest
T10        ``longrun``             long
=========  ======================  ==============================================

Level 2 adds 27 runs each for the pathfinder and CHORD and 29 for CHIME.
Run T0 first. It checks the voltages and the prediction code used by the
other tests. The last run of T12 reads an independent F-engine simulation.

=========  ======================  ====================================================
Test       ``--test``              Runs
=========  ======================  ====================================================
T0         ``inputs``              noise, periodic, tones, source, track, models
T11        ``upchan``              offsets, adjacent, edge
T12        ``loading``             rms1.5, rms2, rms2.8, rms4, frb, bright, fengine
T13        ``beamshape``           noise, zenith, far, shape, shape_hfb (CHIME only)
T14        ``n2noise``             weak, strong, loss
T15        ``fringestop``          fs, fs_long, nofs, rest, site (CHIME only)
=========  ======================  ====================================================

For ``loading --variant fengine``, place the HDF5 file from
``RadioTelescopeFEngine.jl/bin/<telescope>.jl`` at
``data/fengine_<telescope>_init/voltage.h5`` under the kotekan working
directory (``--cwd``). Match the configured coarse channels, including 464
for the pathfinder. Use the physical delay of a plane wave and conjugate
CHIME channels in the second Nyquist zone.

For T15, allow space for the N2 files and time to generate thousands of
frames. For example, to check the REST switch alone, run

.. code-block:: bash

   python python/integration-tests/run.py --tel chord --test fringestop \
       --variant rest --out /scratch/$USER/level2 --timeout 7200 \
       --kotekan build/kotekan/kotekan

Inspecting a failure
--------------------

Each run writes a directory named ``<tel>_<test>_<run>`` under ``--out``
and saves the rendered YAML, input variables as JSON and log next to it.
A nonzero exit indicates a failed run or check. The runner keeps failures
and removes successful data directories unless given ``--keep``. Use
a fresh output directory for another run. To repeat a check without
starting kotekan or changing the saved files, run

.. code-block:: bash

   python python/integration-tests/run.py --tel pathfinder --test timing \
       --out /scratch/$USER/level1 --check-only

The timeout (default 1800 seconds per run) includes startup, REST
requests and shutdown. Only T7 updates and T9r wait for REST readiness.
Increase ``--timeout`` for slower hosts. A timeout kills and reaps the
child and keeps its output.

Inputs and predictions
----------------------

The self-contained templates under ``config/integration-tests`` follow
the F-engine examples. They replace the receivers and senders with
test generators and HDF5 writers. Jinja variables select the signal,
mask schedule, beam placement, gains, lifetimes, frame counts and
decimation. The generators share the first FPGA sample and the packet
loss and bad feed schedules. A fixed GPS epoch makes reruns reproducible.

Pathfinder and CHORD use PFB factors 16, 32 and 64. FRB1 groups adjacent
fine channels and also has a direct U=1 path. CHIME reorders ADC inputs
into beamformer order and writes N2 in cylinder order. Its U=128 PFB
feeds both HFB and FRB. FRB1 groups eight fine channels to produce U=16.
BB uses separate int8 components on pathfinder and CHORD and packed
int4 on CHIME.

The runner checks the writer schedule and frame metadata before using
file labels in a prediction. The checks under ``python/integration-tests``
use the saved configuration, telescope geometry and Nyquist zone.
See ``docs/integration-tests/T*.md`` for inputs and acceptance criteria.
With ``WITH_BOOST_TESTS=ON``, run
``build/tests/boost/test_Telescope -t sky_tone_phase`` to check the C++
generator against a quarter-wave baseline in both zones.
