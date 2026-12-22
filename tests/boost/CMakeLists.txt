project(kotekan_boost_tests)

# Prep ourselves for compiling boost
find_package(Boost REQUIRED COMPONENTS unit_test_framework filesystem)

include_directories(SYSTEM ${Boost_INCLUDE_DIRS})

# kotekanLoggingFixture.hpp includes kotekanLogging.hpp, which needs lib/core (for errors.h) and
# external/fmt (for fmt.hpp), and not every test links a target that provides them -- test_Metadata
# links only kotekan_metadata. Give every test in this directory kotekan_core_headers, which carries
# kotekan_core's full set of header usage requirements: adding the include paths on their own would
# hand the tests lib/core's headers without the compile definitions those headers branch on, e.g.
# WITH_SSL in Config.hpp.
link_libraries(kotekan_core_headers)

add_executable(test_truncate test_truncate.cpp)
target_link_libraries(test_truncate PRIVATE kotekan_libs kotekan_utils)

add_executable(test_pfb_prototype test_pfb_prototype.cpp)
target_link_libraries(test_pfb_prototype PRIVATE kotekan_libs kotekan_utils)

add_executable(test_incoherent_search test_incoherent_search.cpp)
target_link_libraries(test_incoherent_search PRIVATE kotekan_libs kotekan_utils)

add_executable(test_synchronized_queue test_synchronized_queue.cpp)
target_link_libraries(test_synchronized_queue PRIVATE pthread kotekan_libs kotekan_utils)

# Pure C/A code generator: the signals library only, no FFTW.
add_executable(test_gps_ca_code test_gps_ca_code.cpp)
target_link_libraries(test_gps_ca_code PRIVATE kotekan_gnss_signals)
target_include_directories(test_gps_ca_code PRIVATE ../../lib/stages ../../lib/stages/gnss)

add_executable(test_gps_l2c_code test_gps_l2c_code.cpp)
target_link_libraries(test_gps_l2c_code PRIVATE kotekan_gnss_signals)
target_include_directories(test_gps_l2c_code PRIVATE ../../lib/stages ../../lib/stages/gnss)
add_executable(test_qzss_l6_code test_qzss_l6_code.cpp)
target_link_libraries(test_qzss_l6_code PRIVATE kotekan_gnss_signals)
target_include_directories(test_qzss_l6_code PRIVATE ../../lib/stages ../../lib/stages/gnss)

add_executable(test_gps_l5_code test_gps_l5_code.cpp)
target_link_libraries(test_gps_l5_code PRIVATE kotekan_gnss_signals)
target_include_directories(test_gps_l5_code PRIVATE ../../lib/stages ../../lib/stages/gnss)

add_executable(test_gps_l1c_code test_gps_l1c_code.cpp)
target_link_libraries(test_gps_l1c_code PRIVATE kotekan_gnss_signals)
target_include_directories(test_gps_l1c_code PRIVATE ../../lib/stages ../../lib/stages/gnss)

# Galileo E1/E6 memory codes: pure table decoders, no FFTW.
add_executable(test_galileo_codes test_galileo_codes.cpp)
target_link_libraries(test_galileo_codes PRIVATE kotekan_gnss_signals)
target_include_directories(test_galileo_codes PRIVATE ../../lib/stages ../../lib/stages/gnss)

# BeiDou B3I: two LFSRs with the ICD's G1 truncation, no FFTW.
add_executable(test_beidou_b3i_code test_beidou_b3i_code.cpp)
target_link_libraries(test_beidou_b3i_code PRIVATE kotekan_gnss_signals)
target_include_directories(test_beidou_b3i_code PRIVATE ../../lib/stages ../../lib/stages/gnss)

# GPS P (10.23 Mcps, one week): the ICD's first chips per PRN
add_executable(test_gps_p_code test_gps_p_code.cpp)
target_link_libraries(test_gps_p_code PRIVATE kotekan_gnss_signals)
target_include_directories(test_gps_p_code PRIVATE ../../lib/stages ../../lib/stages/gnss)

# A projection lane's satellite and the one-lane-per-satellite rule
add_executable(test_gnss_lane_sat test_gnss_lane_sat.cpp)
target_include_directories(test_gnss_lane_sat PRIVATE ../../lib/stages ../../lib/stages/gnss)

# The record stream's direction table: its reader
add_executable(test_gnss_rec_dirs test_gnss_rec_dirs.cpp)
target_include_directories(test_gnss_rec_dirs PRIVATE ../../lib/stages ../../lib/stages/gnss)

# The semi-codeless P(Y) replica's chips: P times the measured W dumps
add_executable(test_gnss_pw_code test_gnss_pw_code.cpp)
target_link_libraries(test_gnss_pw_code PRIVATE kotekan_gnss_signals)
target_include_directories(test_gnss_pw_code PRIVATE ../../lib/stages ../../lib/stages/gnss)

# GLONASS P (5.11 Mcps, 1 s): chips pinned from the sequence that correlated on the sky
add_executable(test_glonass_p_code test_glonass_p_code.cpp)
target_link_libraries(test_glonass_p_code PRIVATE kotekan_gnss_signals)
target_include_directories(test_glonass_p_code PRIVATE ../../lib/stages ../../lib/stages/gnss)

# GuoWang 1202.025 MHz code (#227): the codes read off the sky, the family, the frame replica
add_executable(test_guowang_1202_code test_guowang_1202_code.cpp)
target_link_libraries(test_guowang_1202_code PRIVATE kotekan_gnss_signals)
target_include_directories(test_guowang_1202_code PRIVATE ../../lib/stages ../../lib/stages/gnss)

# GuoWang 1202.025 MHz data signs predicted from time and the message pages: CRC-24Q, the
# convolutional encoder and the frame mapping against the sky's own subframes
add_executable(test_guowang_1202_nav test_guowang_1202_nav.cpp)
target_link_libraries(test_guowang_1202_nav PRIVATE kotekan_gnss_signals)
target_include_directories(test_guowang_1202_nav PRIVATE ../../lib/stages ../../lib/stages/gnss)

# The signal descriptors (ids, names, PRN ranges, code functions) and the code generators against
# published chips and their code properties.
foreach(test_name test_gnss_signal test_gnss_codes)
    add_executable(${test_name} ${test_name}.cpp)
    target_link_libraries(${test_name} PRIVATE kotekan_gnss_signals)
endforeach()

# Pure band-plan logic: the signals library only, no Telescope/FFTW needed.
add_executable(test_gnss_band_plan test_gnss_band_plan.cpp)
target_link_libraries(test_gnss_band_plan PRIVATE kotekan_gnss_signals)
target_include_directories(test_gnss_band_plan PRIVATE ../../lib/stages ../../lib/stages/gnss)

# assemble_epl with the tiles inside a wider gather: compile the source directly.
add_executable(test_gnss_epl_assemble test_gnss_epl_assemble.cpp
                                      ../../lib/stages/gnss/gnssEplAssemble.cpp)
target_include_directories(test_gnss_epl_assemble PRIVATE ../../lib/stages ../../lib/stages/gnss)
target_link_libraries(test_gnss_epl_assemble PRIVATE libexternal kotekan_core kotekan_utils)

# The gnss interface document against its golden and the GNSS headers; no FFTW or CUDA.
add_executable(test_gnss_interface test_gnss_interface.cpp ../../lib/stages/gnss/gnssInterface.cpp)
target_link_libraries(test_gnss_interface PRIVATE kotekan_gnss_signals)
target_include_directories(test_gnss_interface PRIVATE ../../lib/stages ../../lib/stages/gnss)
target_link_libraries(test_gnss_interface PRIVATE libexternal kotekan_metadata kotekan_core
                                                  kotekan_utils)
target_compile_definitions(test_gnss_interface
                           PRIVATE GNSS_SOURCE_DIR="${KOTEKAN_SOURCE_DIR}/lib/stages/gnss")

# One satellite's data symbols demodulated against its pilot: compile the source directly.
add_executable(test_gnss_nav_symbols test_gnss_nav_symbols.cpp
                                     ../../lib/stages/gnss/gnssNavSymbols.cpp)
target_include_directories(test_gnss_nav_symbols PRIVATE ../../lib/stages ../../lib/stages/gnss)

# The nav-symbol feed's NSYM records (GnssNavSymbolSend): compile the source directly.
add_executable(test_gnss_nav_sym test_gnss_nav_sym.cpp ../../lib/stages/gnss/gnssNavSym.cpp)
target_include_directories(test_gnss_nav_sym PRIVATE ../../lib/stages ../../lib/stages/gnss)

# The mirror stream's MIRR records (GnssMirrorSend): compile the source directly.
add_executable(test_gnss_mirror_record test_gnss_mirror_record.cpp
                                       ../../lib/stages/gnss/gnssMirrorRecord.cpp)
target_include_directories(test_gnss_mirror_record PRIVATE ../../lib/stages ../../lib/stages/gnss)

# The CHORD end of the mirror stream: records, the sample grid, rotations, the store.
add_executable(test_gnss_mirror_feed test_gnss_mirror_feed.cpp
                                     ../../lib/stages/gnss/gnssMirrorRecord.cpp)
target_include_directories(test_gnss_mirror_feed PRIVATE ../../lib/stages ../../lib/stages/gnss)

# A mirror row's frame plan, pack and control block, through assemble_epl.
add_executable(
    test_gnss_mirror_pack test_gnss_mirror_pack.cpp ../../lib/stages/gnss/gnssMirrorRecord.cpp
                          ../../lib/stages/gnss/gnssEplAssemble.cpp)
target_include_directories(test_gnss_mirror_pack PRIVATE ../../lib/stages ../../lib/stages/gnss)
target_link_libraries(test_gnss_mirror_pack PRIVATE libexternal kotekan_core kotekan_utils)

# Streamed data symbols per PRN, keyed by absolute symbol index: header-only.
add_executable(test_gnss_nav_symbol_ring test_gnss_nav_symbol_ring.cpp)
target_include_directories(test_gnss_nav_symbol_ring PRIVATE ../../lib/stages ../../lib/stages/gnss)

# The masking of a record's streamed symbols and the set_nav_symbols and set_nav_mask payloads:
# header-only.
add_executable(test_gnss_nav_mask test_gnss_nav_mask.cpp)
target_include_directories(test_gnss_nav_mask PRIVATE ../../lib/stages ../../lib/stages/gnss)
target_link_libraries(test_gnss_nav_mask PRIVATE libexternal)

# The shared element model's fleet-common phase pin: header-only, no Telescope/FFTW.
add_executable(test_gnss_shared_pin test_gnss_shared_pin.cpp)
target_include_directories(test_gnss_shared_pin PRIVATE ../../lib/stages ../../lib/stages/gnss)

# The per-PRN weights that combine the two polarisations' sub-beams: header-only.
add_executable(test_gnss_pol_combine test_gnss_pol_combine.cpp)
target_include_directories(test_gnss_pol_combine PRIVATE ../../lib/stages ../../lib/stages/gnss)

# #190: a tracked satellite's direction from its own steered prompt row (EMA): header-only.
add_executable(test_gnss_lane_direction test_gnss_lane_direction.cpp)
target_include_directories(test_gnss_lane_direction PRIVATE ../../lib/stages ../../lib/stages/gnss)

# The fleet lane plan's frames and choice of sources (docs/CHORD_FLEET_LANE_PLAN.md): header-only.
add_executable(test_gnss_fleet_plan test_gnss_fleet_plan.cpp)
target_include_directories(test_gnss_fleet_plan PRIVATE ../../lib/stages ../../lib/stages/gnss)

# GnssN2Project's projection arithmetic against brute force: header-only.
add_executable(test_gnss_n2project_math test_gnss_n2project_math.cpp)
target_include_directories(test_gnss_n2project_math PRIVATE ../../lib/stages ../../lib/stages/gnss)

# GnssN2Project lane_inchannel / lane_protect arithmetic against the offline reference on real
# lane-dump channels (testdata/lane_inchannel): header-only. The combiner's per-record ADR across
# records of zeros.
add_executable(test_gnss_combiner_adr test_gnss_combiner_adr.cpp)
target_link_libraries(test_gnss_combiner_adr PRIVATE libexternal kotekan_stages kotekan_libs
                                                     kotekan_utils kotekan_core kotekan_metadata)
target_include_directories(test_gnss_combiner_adr PRIVATE ../../lib/stages ../../lib/stages/gnss)

add_executable(test_gnss_lane_inchannel test_gnss_lane_inchannel.cpp)
target_include_directories(test_gnss_lane_inchannel PRIVATE ../../lib/stages ../../lib/stages/gnss)
target_compile_definitions(test_gnss_lane_inchannel
                           PRIVATE TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/testdata")

# Per-channel noise weights for the assembler's cross-channel sums: header-only.
add_executable(test_gnss_chan_power test_gnss_chan_power.cpp)
target_include_directories(test_gnss_chan_power PRIVATE ../../lib/stages ../../lib/stages/gnss)

# The gather's fleet code discriminator (gnss::FleetDll): header-only, fed hand-built wire frames.
add_executable(test_gnss_fleet_dll test_gnss_fleet_dll.cpp)
target_include_directories(test_gnss_fleet_dll PRIVATE ../../lib/stages ../../lib/stages/gnss)

# The gather's coherent combine of the fleet's prompts (gnss::FleetCoherentRing, fleet_coherent):
# header-only apart from the JSON library.
add_executable(test_gnss_fleet_coherent test_gnss_fleet_coherent.cpp)
target_link_libraries(test_gnss_fleet_coherent PRIVATE libexternal)
target_include_directories(test_gnss_fleet_coherent PRIVATE ../../lib/stages ../../lib/stages/gnss)

# The beam-cube archiver's packing of a frame into its archive form.
add_executable(test_gnss_cube_write test_gnss_cube_write.cpp)
target_link_libraries(test_gnss_cube_write PRIVATE libexternal kotekan_stages kotekan_libs
                                                   kotekan_utils kotekan_core kotekan_metadata)
target_include_directories(test_gnss_cube_write PRIVATE ../../lib/stages ../../lib/stages/gnss)

# The combiner's deep rate-search spectrum (gnss::rate_magnitudes), FFTW or direct, against the
# definition.
add_executable(test_gnss_rate_magnitudes test_gnss_rate_magnitudes.cpp)
target_link_libraries(test_gnss_rate_magnitudes PRIVATE libexternal kotekan_stages kotekan_libs
                                                        kotekan_utils kotekan_core kotekan_metadata)
target_include_directories(test_gnss_rate_magnitudes PRIVATE ../../lib/stages ../../lib/stages/gnss)

# The GnssFleetTrim stage driven over its REST endpoints, and fed hand-built wire frames.
add_executable(test_gnss_fleet_trim test_gnss_fleet_trim.cpp)
target_link_libraries(test_gnss_fleet_trim PRIVATE libexternal kotekan_stages kotekan_libs
                                                   kotekan_utils kotekan_core kotekan_metadata)
target_include_directories(test_gnss_fleet_trim PRIVATE ../../lib/stages ../../lib/stages/gnss)

# One chain's telemetry packing (gnss::TelemChain) across windows, without buffers.
add_executable(test_gnss_telem_chain test_gnss_telem_chain.cpp)
target_link_libraries(test_gnss_telem_chain PRIVATE libexternal kotekan_stages kotekan_libs
                                                    kotekan_utils kotekan_core kotekan_metadata)
target_include_directories(test_gnss_telem_chain PRIVATE ../../lib/stages ../../lib/stages/gnss)

# Channelized despread: sim signal -> PFB analysis (reference DFT) -> per-channel correlate-and-sum,
# checked against the full-band matched filter. No FFTW.
add_executable(
    test_gnss_channelized_despread
    test_gnss_channelized_despread.cpp ../../lib/stages/gnss/gnssChannelizedDespread.cpp
    ../../lib/stages/gnss/gnssSimSignal.cpp ../../lib/stages/dspPfbPrototype.cpp)
target_link_libraries(test_gnss_channelized_despread PRIVATE kotekan_gnss_signals)
target_include_directories(test_gnss_channelized_despread PRIVATE ../../lib/stages
                                                                  ../../lib/stages/gnss)

# Channelized acquisition: FFT-domain coarse correlation + cross-channel fine-lag DFT + incoherent
# multi-window accumulation, checked against injected code phase / Doppler. Gated on FFTW (matches
# lib/stages, which only compiles gnssChannelizedAcquire.cpp under FFTW_FOUND): the
# coarse-correlation workspace needs fftwf. FFTW_FOUND is set by FeatureMath.cmake before this
# subdirectory.
if(FFTW_FOUND)
    add_executable(
        test_gnss_channelized_acquire
        test_gnss_channelized_acquire.cpp
        ../../lib/stages/gnss/gnssChannelizedAcquire.cpp
        ../../lib/stages/dspPfbPrototype.cpp
        # The L2C cases drive the real ChannelizedReplicaBank (time-multiplexed combined code),
        # so they exercise the production replica and acquire path.
        ../../lib/stages/gnss/gnssChannelizedReplica.cpp
        ../../lib/stages/gnss/gnssChannelizedDespread.cpp
        ../../lib/stages/gnss/gnssSeedTransport.cpp) # detection_phase (CPU only without GNSS_CUDA)
    target_link_libraries(test_gnss_channelized_acquire PRIVATE kotekan_gnss_signals)
    target_include_directories(test_gnss_channelized_acquire PRIVATE ../../lib/stages
                                                                     ../../lib/stages/gnss)
    target_include_directories(test_gnss_channelized_acquire SYSTEM PRIVATE ${FFTW_INCLUDES})
    target_link_libraries(test_gnss_channelized_acquire PRIVATE ${FFTW_LIBRARY} ${FFTWF_LIBRARY})

    # Channelized replica bank: per-signal code dispatch (L1 C/A, L5 I/Q, L2C), checked by self /
    # cross-PRN / cross-signal despread. Needs FFTW (r2c replica).
    add_executable(
        test_gnss_channelized_replica
        test_gnss_channelized_replica.cpp ../../lib/stages/gnss/gnssChannelizedReplica.cpp
        ../../lib/stages/gnss/gnssChannelizedDespread.cpp ../../lib/stages/dspPfbPrototype.cpp
        ../../lib/utils/pfbPrototype.cpp)
    target_link_libraries(test_gnss_channelized_replica PRIVATE kotekan_gnss_signals)
    target_include_directories(test_gnss_channelized_replica
                               PRIVATE ../../lib/stages ../../lib/stages/gnss ../../lib/utils)
    target_include_directories(test_gnss_channelized_replica SYSTEM PRIVATE ${FFTW_INCLUDES})
    target_link_libraries(test_gnss_channelized_replica PRIVATE ${FFTW_LIBRARY} ${FFTWF_LIBRARY})

    # BeiDou-3S (M2-S) codes against the chips recovered from the sky, and the bank's per-PRN
    # selection of them.
    add_executable(test_gnss_bds3s test_gnss_bds3s.cpp)
    target_link_libraries(test_gnss_bds3s PRIVATE libexternal kotekan_stages kotekan_libs
                                                  kotekan_utils kotekan_core kotekan_metadata)
    target_include_directories(test_gnss_bds3s PRIVATE ../../lib/stages ../../lib/stages/gnss)
    target_compile_definitions(test_gnss_bds3s
                               PRIVATE TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/testdata")

    # The slot -> PRN map payloads (gnssPrnMap.hpp), and GnssChannelizedSearch taking its
    # slots_config block. The search is made by its factory, so kotekan_stages is linked whole.
    add_executable(test_gnss_prn_map test_gnss_prn_map.cpp)
    target_link_libraries(test_gnss_prn_map PRIVATE libexternal kotekan_libs kotekan_utils
                                                    kotekan_core kotekan_metadata)
    target_include_directories(test_gnss_prn_map PRIVATE ../../lib/stages ../../lib/stages/gnss)
    if(${CMAKE_SYSTEM_NAME} MATCHES "Darwin")
        target_link_libraries(test_gnss_prn_map PRIVATE -Wl,-all_load kotekan_stages)
    else()
        target_link_libraries(test_gnss_prn_map PRIVATE -Wl,--whole-archive kotekan_stages
                                                        -Wl,--no-whole-archive)
    endif()

    # A chain's channels on one comb, learned from the frames (gnssCombPlan.hpp).
    add_executable(test_gnss_comb_plan test_gnss_comb_plan.cpp)
    target_link_libraries(test_gnss_comb_plan PRIVATE libexternal kotekan_utils)
    target_include_directories(test_gnss_comb_plan PRIVATE ../../lib/stages/gnss)

    # A tracker chain given by its band, planned from the frames' comb (gnssTrackChain.hpp).
    if(USE_CUDA)
        add_executable(test_gnss_track_chain test_gnss_track_chain.cpp)
        target_link_libraries(test_gnss_track_chain PRIVATE libexternal kotekan_stages kotekan_libs
                                                            kotekan_core kotekan_metadata)
        target_include_directories(test_gnss_track_chain PRIVATE ../../lib/stages
                                                                 ../../lib/stages/gnss)
        # The telescope comes from its factory, which kotekan_utils registers.
        if(${CMAKE_SYSTEM_NAME} MATCHES "Darwin")
            target_link_libraries(test_gnss_track_chain PRIVATE -Wl,-all_load kotekan_utils)
        else()
            target_link_libraries(test_gnss_track_chain PRIVATE -Wl,--whole-archive kotekan_utils
                                                                -Wl,--no-whole-archive)
        endif()
    endif()

    # A record chain following the node's bad-input list (gnssBadInputs.hpp).
    add_executable(test_gnss_bad_inputs test_gnss_bad_inputs.cpp)
    target_link_libraries(test_gnss_bad_inputs PRIVATE libexternal kotekan_stages kotekan_libs
                                                       kotekan_utils kotekan_core kotekan_metadata)
    target_include_directories(test_gnss_bad_inputs PRIVATE ../../lib/stages ../../lib/stages/gnss)

    # A record chain through a transit freeze: which slots' inter-pol weights learn.
    add_executable(test_gnss_pol_freeze test_gnss_pol_freeze.cpp)
    target_link_libraries(test_gnss_pol_freeze PRIVATE libexternal kotekan_stages kotekan_libs
                                                       kotekan_utils kotekan_core kotekan_metadata)
    target_include_directories(test_gnss_pol_freeze PRIVATE ../../lib/stages ../../lib/stages/gnss)

    # The host stages of three GNSS chains replayed from synthetic control blocks and tiles,
    # digested for determinism, liveness and mutation controls. GnssGpuRecordAssemble builds under
    # FFTW_FOUND. Not named test_*, so run_boost_tests.sh (and with it CI) skips it: in a Test build
    # it runs past CI's 30 s limit. Run it by hand as tests/boost/gnss_chain_replay.
    add_executable(gnss_chain_replay test_gnss_chain_replay.cpp)
    target_link_libraries(gnss_chain_replay PRIVATE libexternal kotekan_stages kotekan_libs
                                                    kotekan_utils kotekan_core kotekan_metadata)
    target_include_directories(gnss_chain_replay PRIVATE ../../lib/stages ../../lib/stages/gnss)
    target_compile_definitions(gnss_chain_replay PRIVATE REPLAY_BUILD_TYPE="${CMAKE_BUILD_TYPE}")

    # The record stream: its frame against assemble_epl, and GnssRecStream between buffers.
    add_executable(test_gnss_rec_stream test_gnss_rec_stream.cpp)
    # GnssRecStream and its sender at a node's size and rate, beside a slow, stuck, absent and
    # restarting receiver, with the CPU they take. It runs for minutes, so it is not named test_*:
    # run it by hand as tests/boost/gnss_rec_stream_load.
    add_executable(gnss_rec_stream_load gnss_rec_stream_load.cpp)
    foreach(test_name test_gnss_rec_stream gnss_rec_stream_load)
        target_link_libraries(${test_name} PRIVATE libexternal kotekan_stages kotekan_libs
                                                   kotekan_utils kotekan_core kotekan_metadata)
        target_include_directories(${test_name} PRIVATE ../../lib/stages ../../lib/stages/gnss)
    endforeach()

    # The record stream's sums, against known answers and against RecordChain's beam cube.
    add_executable(test_gnss_rec_sum test_gnss_rec_sum.cpp)
    # A file of stream frames through the sums, and the stream of 16 GPU halves in real time for a
    # kotekan that sums it: tools, not tests.
    add_executable(gnss_rec_sum_file gnss_rec_sum_file.cpp)
    add_executable(gnss_rec_sum_load gnss_rec_sum_load.cpp)
    foreach(test_name test_gnss_rec_sum gnss_rec_sum_file gnss_rec_sum_load)
        target_link_libraries(${test_name} PRIVATE libexternal kotekan_stages kotekan_libs
                                                   kotekan_utils kotekan_core kotekan_metadata)
        target_include_directories(${test_name} PRIVATE ../../lib/stages ../../lib/stages/gnss)
    endforeach()

    # The row contract of the GNSS host stages and their REST registration. GnssMirrorLanes on a GPU
    # half's shared tiles and control arrays.
    add_executable(test_gnss_mirror_lanes test_gnss_mirror_lanes.cpp)
    target_link_libraries(
        test_gnss_mirror_lanes PRIVATE libexternal kotekan_stages kotekan_libs kotekan_utils
                                       kotekan_core kotekan_metadata)
    target_include_directories(test_gnss_mirror_lanes PRIVATE ../../lib/stages
                                                              ../../lib/stages/gnss)

    add_executable(test_gnss_host_rows test_gnss_host_rows.cpp)
    target_link_libraries(test_gnss_host_rows PRIVATE libexternal kotekan_stages kotekan_libs
                                                      kotekan_core kotekan_metadata)
    target_include_directories(test_gnss_host_rows PRIVATE ../../lib/stages ../../lib/stages/gnss)
    # kotekanMode needs the telescopes that kotekan_utils registers, so it is linked whole and
    # only once: listed a second time, as a plain archive too, its symbols are defined twice.
    if(${CMAKE_SYSTEM_NAME} MATCHES "Darwin")
        target_link_libraries(test_gnss_host_rows PRIVATE -Wl,-all_load kotekan_utils)
    else()
        target_link_libraries(test_gnss_host_rows PRIVATE -Wl,--whole-archive kotekan_utils
                                                          -Wl,--no-whole-archive)
    endif()

    # GnssChanAlignMerge when one input's sample_seq, or every input's, goes backwards.
    add_executable(test_gnss_chan_align_merge test_gnss_chan_align_merge.cpp)
    target_link_libraries(
        test_gnss_chan_align_merge PRIVATE libexternal kotekan_stages kotekan_libs kotekan_utils
                                           kotekan_core kotekan_metadata)
    target_include_directories(test_gnss_chan_align_merge PRIVATE ../../lib/stages
                                                                  ../../lib/stages/gnss)
endif()

# frameID / modulo<int>: reduce-on-write, the 2^32 wrap that skips buffer slots
add_executable(test_modulo test_modulo.cpp)
target_link_libraries(test_modulo PRIVATE libexternal kotekan_libs kotekan_utils kotekan_core)

# logBuffer: the line ring behind /logs
add_executable(test_log_buffer test_log_buffer.cpp)
target_link_libraries(test_log_buffer PRIVATE libexternal kotekan_libs kotekan_utils kotekan_core)

# test_cuda_stream_assignment - stream-by-role and the pipeline's lock order. The functions under
# test are header-only and call no CUDA, so this runs in the CPU-only builds; lib/gpu is named
# explicitly because gpuCommand.hpp (for gpuCommandType) is only on an include path via kotekan_gpu,
# and lib/ builds that target solely when a GPU backend is found.
add_executable(test_cuda_stream_assignment test_cuda_stream_assignment.cpp)
target_include_directories(test_cuda_stream_assignment PRIVATE ${KOTEKAN_SOURCE_DIR}/lib/cuda
                                                               ${KOTEKAN_SOURCE_DIR}/lib/gpu)
target_link_libraries(test_cuda_stream_assignment PRIVATE pthread libexternal kotekan_libs
                                                          kotekan_utils kotekan_core)

# cudaCorrelatorDual's tile-selection lists against a per-half row table. gnssTileSelection.hpp is
# header-only and needs no CUDA, so this runs in the CPU-only builds.
add_executable(test_gnss_tile_selection test_gnss_tile_selection.cpp)
target_include_directories(test_gnss_tile_selection PRIVATE ${KOTEKAN_SOURCE_DIR}/lib/cuda
                                                            ${KOTEKAN_SOURCE_DIR}/lib/stages/gnss)
target_link_libraries(test_gnss_tile_selection PRIVATE libexternal kotekan_libs kotekan_utils
                                                       kotekan_core)

# test_gpu_memory_claims - the one-owner-per-region rule for named GPU memory: the policy function
# AND its wiring in gpuDeviceInterface (owner scopes, thread attribution, arrays, views, the
# declared-share exemption). lib/gpu is built only when a GPU backend is found and the CI boost jobs
# are CPU-only, so gpuDeviceInterface.cpp is compiled into the test directly -- it depends on no
# backend, only on kotekan_core.
add_executable(test_gpu_memory_claims test_gpu_memory_claims.cpp
                                      ${KOTEKAN_SOURCE_DIR}/lib/gpu/gpuDeviceInterface.cpp)
target_include_directories(test_gpu_memory_claims PRIVATE ${KOTEKAN_SOURCE_DIR}/lib/gpu)
target_link_libraries(test_gpu_memory_claims PRIVATE pthread libexternal kotekan_libs kotekan_utils
                                                     kotekan_core)

add_executable(test_stat_tracker test_stat_tracker.cpp)
target_link_libraries(test_stat_tracker PRIVATE libexternal kotekan_libs kotekan_utils kotekan_core)

# needs MurmurHash3
add_executable(test_hash test_hash.cpp)
target_link_libraries(test_hash PRIVATE libexternal kotekan_libs kotekan_utils)

# test_updatequeue needs fmt
add_executable(test_updatequeue test_updatequeue.cpp)
target_link_libraries(test_updatequeue PRIVATE libexternal kotekan_libs kotekan_utils kotekan_core)

# test_dataset_manager_rest needs fmt
add_executable(test_dataset_manager_rest test_dataset_manager_rest.cpp)
target_link_libraries(test_dataset_manager_rest PRIVATE libexternal kotekan_libs kotekan_utils
                                                        kotekan_core)

# test_dataset_manager needs fmt
add_executable(test_dataset_manager test_dataset_manager.cpp)
target_link_libraries(test_dataset_manager PRIVATE libexternal kotekan_libs kotekan_utils
                                                   kotekan_core)

# test_ringbuffer
add_executable(test_ringbuffer test_ringbuffer.cpp)
target_link_libraries(test_ringbuffer PRIVATE libexternal kotekan_libs kotekan_utils kotekan_core)

# test_ringbuffer_read_without_claiming
add_executable(test_ringbuffer_read_without_claiming test_ringbuffer_read_without_claiming.cpp)
target_link_libraries(test_ringbuffer_read_without_claiming
                      PRIVATE pthread libexternal kotekan_libs kotekan_utils kotekan_core)

# test_pipeline_graph - the graph model behind /pipeline_dot
add_executable(test_pipeline_graph test_pipeline_graph.cpp)
target_link_libraries(test_pipeline_graph PRIVATE libexternal kotekan_libs kotekan_utils
                                                  kotekan_core)

# test_numa_policy - NUMA placement of stages and buffers: which node a config block resolves to,
# and the scoped memory policy that puts an object there
add_executable(test_numa_policy test_numa_policy.cpp)
target_link_libraries(test_numa_policy PRIVATE libexternal kotekan_libs kotekan_utils kotekan_core)

# test_buffer_peek - non-consuming newest-full-frame peek behind the /buffer_frame endpoint
add_executable(test_buffer_peek test_buffer_peek.cpp)
if(${CMAKE_SYSTEM_NAME} MATCHES "Darwin")
    target_link_libraries(
        test_buffer_peek
        PRIVATE pthread
                libexternal
                kotekan_libs
                kotekan_utils
                kotekan_core
                -Wl,-all_load
                kotekan_metadata)
else()
    target_link_libraries(
        test_buffer_peek
        PRIVATE pthread
                libexternal
                kotekan_libs
                kotekan_utils
                kotekan_core
                -Wl,--whole-archive
                kotekan_metadata
                -Wl,--no-whole-archive)
endif()

# test_fmt
add_executable(test_fmt test_fmt.cpp)
# target_link_libraries(test_fmt PRIVATE libexternal kotekan_utils)
target_link_libraries(test_fmt PRIVATE kotekan_libs kotekan_utils)

# test_restclient needs fmt
add_executable(test_restclient test_restclient.cpp)
target_link_libraries(test_restclient PRIVATE libexternal kotekan_libs kotekan_utils kotekan_core)

add_executable(test_restserver_bind test_restserver_bind.cpp)
target_link_libraries(test_restserver_bind PRIVATE libexternal kotekan_libs kotekan_utils
                                                   kotekan_core)

# configUpdater's validators, over its REST endpoint
add_executable(test_configUpdater test_configUpdater.cpp)
target_link_libraries(test_configUpdater PRIVATE libexternal kotekan_libs kotekan_utils
                                                 kotekan_core)

# test_interfaceRegistry - canonical form and digests of the interface documents
add_executable(test_interfaceRegistry test_interfaceRegistry.cpp)
target_link_libraries(test_interfaceRegistry PRIVATE libexternal kotekan_core)

# test_bip_buffer needs fmt
add_executable(test_bip_buffer test_bip_buffer.cpp)
target_link_libraries(test_bip_buffer PRIVATE libexternal kotekan_libs kotekan_utils kotekan_core)

# test_buffer_swap - frame transfer between buffers (safe_swap_frame)
add_executable(test_buffer_swap test_buffer_swap.cpp)
target_link_libraries(test_buffer_swap PRIVATE pthread libexternal kotekan_libs kotekan_utils
                                               kotekan_core kotekan_metadata)

# test_bufferSend - tests for bufferSend stage; CMAKE_DL_LIBS for the dlsym behind its setsockopt()
# override
add_executable(test_bufferSend test_bufferSend.cpp)
target_link_libraries(test_bufferSend PRIVATE libexternal kotekan_stages kotekan_libs kotekan_utils
                                              kotekan_core ${CMAKE_DL_LIBS})
target_include_directories(test_bufferSend PRIVATE ${KOTEKAN_SOURCE_DIR}/lib/stages)
# test_pacing_rate allocates a chordMetadata object, whose type registers from a static initializer.
# macOS builds without that test, since it has no SO_MAX_PACING_RATE.
if(NOT ${CMAKE_SYSTEM_NAME} MATCHES "Darwin")
    target_link_libraries(test_bufferSend PRIVATE -Wl,--whole-archive kotekan_metadata
                                                  -Wl,--no-whole-archive)
endif()

# test_prometheus_metrics needs fmt and prometheusMetrics
add_executable(test_prometheus_metrics test_prometheus_metrics.cpp)
target_link_libraries(test_prometheus_metrics PRIVATE libexternal kotekan_libs kotekan_core)

# test_config needs Config, json
add_executable(test_config test_config.cpp)
target_link_libraries(test_config PRIVATE libexternal kotekan_core kotekan_stages)

# test_configTracker needs
add_executable(test_configTracker test_configTracker.cpp)
target_link_libraries(test_configTracker PRIVATE libexternal kotekan_core kotekan_stages
                                                 kotekan_metadata kotekan_utils Boost::filesystem)

# test_chime_stacking needs MurmurHash3 and VisUtil
add_executable(test_chime_stacking test_chime_stacking.cpp)
target_link_libraries(test_chime_stacking PRIVATE libexternal kotekan_utils kotekan_stages
                                                  kotekan_core)
target_include_directories(test_chime_stacking PRIVATE ${KOTEKAN_SOURCE_DIR}/lib/stages)

# test_rawFileWrite - tests for the rawFileWrite stage
add_executable(test_rawFileWrite test_rawFileWrite.cpp)
target_link_libraries(test_rawFileWrite PRIVATE libexternal kotekan_stages kotekan_libs
                                                kotekan_utils kotekan_core)
target_include_directories(test_rawFileWrite PRIVATE ${KOTEKAN_SOURCE_DIR}/lib/stages)

# source files for broker test
add_executable(dataset_broker_producer dataset_broker_producer.cpp)
add_executable(dataset_broker_producer2 dataset_broker_producer2.cpp)
add_executable(dataset_broker_consumer dataset_broker_consumer.cpp)

# dataset_broker executables need fmt
target_link_libraries(dataset_broker_producer2 PRIVATE libexternal kotekan_libs kotekan_utils
                                                       kotekan_core)
target_link_libraries(dataset_broker_producer PRIVATE libexternal kotekan_libs kotekan_utils
                                                      kotekan_core)
target_link_libraries(dataset_broker_consumer PRIVATE libexternal kotekan_libs kotekan_utils
                                                      kotekan_core)

# Many tests now need the Cuda include directory for float16_t via visUtil.hpp
target_include_directories(dataset_broker_producer2 PUBLIC . ${CUDA_INCLUDE_DIR}
                                                           ${CUDA_INCLUDE_DIRS})
target_include_directories(dataset_broker_producer PUBLIC . ${CUDA_INCLUDE_DIR}
                                                          ${CUDA_INCLUDE_DIRS})
target_include_directories(dataset_broker_consumer PUBLIC . ${CUDA_INCLUDE_DIR}
                                                          ${CUDA_INCLUDE_DIRS})
target_include_directories(test_chime_stacking PUBLIC . ${CUDA_INCLUDE_DIR} ${CUDA_INCLUDE_DIRS})
target_include_directories(test_stat_tracker PUBLIC . ${CUDA_INCLUDE_DIR} ${CUDA_INCLUDE_DIRS})
target_include_directories(test_updatequeue PUBLIC . ${CUDA_INCLUDE_DIR} ${CUDA_INCLUDE_DIRS})
target_include_directories(test_dataset_manager PUBLIC . ${CUDA_INCLUDE_DIR} ${CUDA_INCLUDE_DIRS})
target_include_directories(test_dataset_manager_rest PUBLIC . ${CUDA_INCLUDE_DIR}
                                                            ${CUDA_INCLUDE_DIRS})

# list test source files that need HDF5 here:
if(HDF5_FOUND
   AND HighFive_FOUND
   AND HDF5Plugin_PLUGIN_DIR)
    add_executable(test_transpose test_transpose.cpp)
    target_link_libraries(test_transpose PRIVATE ${HDF5_HL_LIBRARIES} ${HDF5_LIBRARIES})
    # test_transpose needs fmt and VisTranspose
    target_link_libraries(test_transpose PRIVATE libexternal kotekan_stages kotekan_core
                                                 kotekan_utils kotekan_metadata)
    target_include_directories(test_transpose PRIVATE ${KOTEKAN_SOURCE_DIR}/lib/stages)
    target_include_directories(test_transpose SYSTEM PUBLIC ${CUDA_INCLUDE_DIR}
                                                            ${CUDA_INCLUDE_DIRS})
endif()

if(LAPACKE_FOUND AND BLAZE_FOUND)
    add_executable(test_linearAlgebra test_linearAlgebra.cpp)
    # CMAKE_DL_LIBS for the dlsym behind its allocation counting
    target_link_libraries(test_linearAlgebra PRIVATE pthread libexternal kotekan_utils kotekan_core
                                                     ${CMAKE_DL_LIBS} ${LAPACKE_LIBRARIES})
    # The OpenBLAS API behind openblas_set_num_threads, as for the eigen stages
    if(DEFINED OPENBLAS_EXTRA_LIB AND OPENBLAS_EXTRA_LIB)
        target_link_libraries(test_linearAlgebra PRIVATE ${OPENBLAS_EXTRA_LIB})
    endif()
    target_include_directories(test_linearAlgebra PUBLIC . ${CUDA_INCLUDE_DIR} ${CUDA_INCLUDE_DIRS})

    add_executable(test_eigenStages test_eigenStages.cpp)
    target_link_libraries(test_eigenStages PRIVATE libexternal kotekan_stages kotekan_libs
                                                   kotekan_utils kotekan_core)
    target_include_directories(test_eigenStages PRIVATE ${KOTEKAN_SOURCE_DIR}/lib/stages
                                                        ${KOTEKAN_SOURCE_DIR}/lib/testing)
endif()

add_executable(test_DataType test_DataType.cpp)
target_link_libraries(test_DataType kotekan_metadata libexternal)

# test_frb1IntensityBound - the worst-case FRB1 intensity for given weights (header-only helper)
add_executable(test_frb1IntensityBound test_frb1IntensityBound.cpp)
target_include_directories(test_frb1IntensityBound PRIVATE ${KOTEKAN_SOURCE_DIR}/lib/stages)
target_link_libraries(test_frb1IntensityBound kotekan_metadata libexternal)

# test_frbDishLayout - where the FRB1 kernels place the dishes on their grid (header-only helper)
add_executable(test_frbDishLayout test_frbDishLayout.cpp)
target_link_libraries(test_frbDishLayout PRIVATE kotekan_utils)

add_executable(test_Metadata test_Metadata.cpp)
target_link_libraries(test_Metadata kotekan_metadata)

add_executable(test_metadataObject test_metadataObject.cpp)
target_link_libraries(test_metadataObject kotekan_metadata kotekan_utils libexternal)

add_executable(test_NDArray test_NDArray.cpp)
target_link_libraries(test_NDArray libexternal kotekan_metadata)

add_executable(test_Symbol test_Symbol.cpp)
target_link_libraries(test_Symbol libexternal kotekan_metadata)

add_executable(test_div test_div.cpp)
target_link_libraries(test_div PRIVATE kotekan_utils)

add_executable(test_timeUtil test_timeUtil.cpp)
target_link_libraries(test_timeUtil PRIVATE kotekan_utils)
target_compile_definitions(test_timeUtil PRIVATE TEST_SCRIPT_DIR="${PROJECT_BINARY_DIR}")

add_custom_command(
    OUTPUT ${PROJECT_BINARY_DIR}/timeUtil.py
    DEPENDS ${PROJECT_SOURCE_DIR}/timeUtil.py
    COMMAND ${CMAKE_COMMAND} ARGS -E copy ${PROJECT_SOURCE_DIR}/timeUtil.py
            ${PROJECT_BINARY_DIR}/timeUtil.py
    COMMENT "Copying timeUtil.py script into destination")
add_custom_target(
    test_timeUtil_script ALL
    DEPENDS ${PROJECT_BINARY_DIR}/timeUtil.py
    COMMENT "Generating timeUtil.py script")

# visFileData unit test + end-to-end writer test (HDF5 backend)
if(HDF5_FOUND
   AND HighFive_FOUND
   AND HDF5Plugin_PLUGIN_DIR)
    add_executable(test_hdf5N2Write test_hdf5N2Write.cpp)
    target_link_libraries(
        test_hdf5N2Write
        PRIVATE libexternal
                kotekan_stages
                kotekan_libs
                kotekan_utils
                kotekan_core
                ${HDF5_HL_LIBRARIES}
                ${HDF5_LIBRARIES}
                HighFive::HighFive)
    target_include_directories(
        test_hdf5N2Write PRIVATE ${KOTEKAN_SOURCE_DIR}/lib/stages ${KOTEKAN_SOURCE_DIR}/lib/utils
                                 ${HDF5_INCLUDE_DIRS})
    target_include_directories(test_hdf5N2Write PUBLIC . ${CUDA_INCLUDE_DIR} ${CUDA_INCLUDE_DIRS})
    target_compile_definitions(test_hdf5N2Write
                               PRIVATE TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/testdata")

    # The stages are compiled in, so that they register with the stage factory.
    add_executable(
        test_hdf5FileWrite
        test_hdf5FileWrite.cpp ${KOTEKAN_SOURCE_DIR}/lib/stages/hdf5FileWrite.cpp
        ${KOTEKAN_SOURCE_DIR}/lib/stages/hdf5FileRead.cpp)
    target_link_libraries(
        test_hdf5FileWrite
        PRIVATE libexternal
                kotekan_stages
                kotekan_libs
                kotekan_utils
                kotekan_core
                ${HDF5_HL_LIBRARIES}
                ${HDF5_LIBRARIES}
                HighFive::HighFive)
    target_include_directories(
        test_hdf5FileWrite PRIVATE ${KOTEKAN_SOURCE_DIR}/lib/stages ${KOTEKAN_SOURCE_DIR}/lib/utils
                                   ${HDF5_INCLUDE_DIRS})
endif()

add_executable(test_Telescope test_Telescope.cpp)
if(${CMAKE_SYSTEM_NAME} MATCHES "Darwin")
    target_link_libraries(test_Telescope PRIVATE -Wl,-all_load kotekan_utils kotekan_testing)
else()
    target_link_libraries(test_Telescope PRIVATE -Wl,--whole-archive kotekan_utils kotekan_testing
                                                 -Wl,--no-whole-archive)
endif()

add_executable(test_CHORDTelescope test_CHORDTelescope.cpp)
target_link_libraries(test_CHORDTelescope PRIVATE kotekan_utils)

# test_N2FrameDesc - unit tests for N2FrameDesc product list features
add_executable(test_N2FrameDesc test_N2FrameDesc.cpp)
target_link_libraries(test_N2FrameDesc PRIVATE kotekan_metadata kotekan_utils libexternal)

# test_NDArrayBufferConfig - config-driven NDArray frame descriptors and the `ndarray` buffer type
# in bufferFactory
add_executable(test_NDArrayBufferConfig test_NDArrayBufferConfig.cpp)
if(${CMAKE_SYSTEM_NAME} MATCHES "Darwin")
    target_link_libraries(
        test_NDArrayBufferConfig PRIVATE libexternal kotekan_libs kotekan_utils kotekan_core
                                         -Wl,-all_load kotekan_metadata)
else()
    target_link_libraries(
        test_NDArrayBufferConfig
        PRIVATE libexternal
                kotekan_libs
                kotekan_utils
                kotekan_core
                -Wl,--whole-archive
                kotekan_metadata
                -Wl,--no-whole-archive)
endif()

# test_FrameDescSerialize - FrameDesc JSON serialization round-trip + adversarial input
add_executable(test_FrameDescSerialize test_FrameDescSerialize.cpp)
# Whole-archive, like every other test here that pulls in buffer.cpp: kotekan_core's buffer.cpp
# references e_time from kotekan_utils, and CMake puts core last on the link line, so the archive
# member is already past when the symbol is needed. Repeating kotekan_utils does not help; CMake
# reorders it.
if(${CMAKE_SYSTEM_NAME} MATCHES "Darwin")
    target_link_libraries(
        test_FrameDescSerialize PRIVATE libexternal kotekan_libs kotekan_utils kotekan_core
                                        -Wl,-all_load kotekan_metadata)
else()
    target_link_libraries(
        test_FrameDescSerialize
        PRIVATE libexternal
                kotekan_libs
                kotekan_utils
                -Wl,--whole-archive
                kotekan_core
                kotekan_metadata
                -Wl,--no-whole-archive
                kotekan_utils)
endif()

# test_N2Subset - tests for N2Subset stage
add_executable(test_N2Subset test_N2Subset.cpp)
if(${CMAKE_SYSTEM_NAME} MATCHES "Darwin")
    target_link_libraries(
        test_N2Subset
        PRIVATE libexternal
                kotekan_stages
                kotekan_libs
                kotekan_utils
                kotekan_core
                -Wl,-all_load
                kotekan_metadata)
else()
    target_link_libraries(
        test_N2Subset
        PRIVATE libexternal
                kotekan_stages
                kotekan_libs
                kotekan_utils
                kotekan_core
                -Wl,--whole-archive
                kotekan_metadata
                -Wl,--no-whole-archive)
endif()
target_include_directories(test_N2Subset PRIVATE ${KOTEKAN_SOURCE_DIR}/lib/stages
                                                 ${KOTEKAN_SOURCE_DIR}/lib/utils)

# test_N2Accumulate - tests for N2Accumulate stage
add_executable(test_N2Accumulate test_N2Accumulate.cpp)
if(${CMAKE_SYSTEM_NAME} MATCHES "Darwin")
    target_link_libraries(
        test_N2Accumulate
        PRIVATE libexternal
                kotekan_stages
                kotekan_libs
                kotekan_utils
                kotekan_core
                -Wl,-all_load
                kotekan_metadata)
else()
    target_link_libraries(
        test_N2Accumulate
        PRIVATE libexternal
                kotekan_stages
                kotekan_libs
                kotekan_utils
                kotekan_core
                -Wl,--whole-archive
                kotekan_metadata
                -Wl,--no-whole-archive)
endif()
target_include_directories(test_N2Accumulate PRIVATE ${KOTEKAN_SOURCE_DIR}/lib/stages
                                                     ${KOTEKAN_SOURCE_DIR}/lib/utils)

# test_N2AutoSpectrum - tests for N2AutoSpectrum stage
add_executable(test_N2AutoSpectrum test_N2AutoSpectrum.cpp)
if(${CMAKE_SYSTEM_NAME} MATCHES "Darwin")
    target_link_libraries(
        test_N2AutoSpectrum
        PRIVATE libexternal
                kotekan_stages
                kotekan_libs
                kotekan_utils
                kotekan_core
                -Wl,-all_load
                kotekan_metadata)
else()
    target_link_libraries(
        test_N2AutoSpectrum
        PRIVATE libexternal
                kotekan_stages
                kotekan_libs
                kotekan_utils
                kotekan_core
                -Wl,--whole-archive
                kotekan_metadata
                -Wl,--no-whole-archive)
endif()
target_include_directories(test_N2AutoSpectrum PRIVATE ${KOTEKAN_SOURCE_DIR}/lib/stages
                                                       ${KOTEKAN_SOURCE_DIR}/lib/utils)

# test_TransposeBasebandArray - tests for TransposeBasebandArray stage
add_executable(test_TransposeBasebandArray test_TransposeBasebandArray.cpp)
if(${CMAKE_SYSTEM_NAME} MATCHES "Darwin")
    target_link_libraries(
        test_TransposeBasebandArray
        PRIVATE libexternal
                kotekan_stages
                kotekan_libs
                kotekan_utils
                kotekan_core
                -Wl,-all_load
                kotekan_metadata)
else()
    target_link_libraries(
        test_TransposeBasebandArray
        PRIVATE libexternal
                kotekan_stages
                kotekan_libs
                kotekan_utils
                kotekan_core
                -Wl,--whole-archive
                kotekan_metadata
                -Wl,--no-whole-archive)
endif()
target_include_directories(test_TransposeBasebandArray PRIVATE ${KOTEKAN_SOURCE_DIR}/lib/stages
                                                               ${KOTEKAN_SOURCE_DIR}/lib/utils)

# test_gnss_n2project_mask - GnssN2Project's run-time bad-input mask
add_executable(test_gnss_n2project_mask test_gnss_n2project_mask.cpp)
target_link_libraries(
    test_gnss_n2project_mask
    PRIVATE libexternal
            kotekan_stages
            kotekan_libs
            kotekan_utils
            kotekan_core
            -Wl,--whole-archive
            kotekan_metadata
            -Wl,--no-whole-archive)
target_include_directories(test_gnss_n2project_mask PRIVATE ../../lib/stages ../../lib/stages/gnss
                                                            ../../lib/utils)

# test_bufferBadInputs - tests for bufferBadInputs stage
add_executable(test_bufferBadInputs test_bufferBadInputs.cpp)
if(${CMAKE_SYSTEM_NAME} MATCHES "Darwin")
    target_link_libraries(
        test_bufferBadInputs
        PRIVATE libexternal
                kotekan_stages
                kotekan_libs
                kotekan_utils
                kotekan_core
                -Wl,-all_load
                kotekan_metadata)
else()
    target_link_libraries(
        test_bufferBadInputs
        PRIVATE libexternal
                kotekan_stages
                kotekan_libs
                kotekan_utils
                kotekan_core
                -Wl,--whole-archive
                kotekan_metadata
                -Wl,--no-whole-archive)
endif()
target_include_directories(test_bufferBadInputs PRIVATE ${KOTEKAN_SOURCE_DIR}/lib/stages
                                                        ${KOTEKAN_SOURCE_DIR}/lib/utils)

# test_bufferGains - tests for bufferGains stage
add_executable(test_bufferGains test_bufferGains.cpp)
if(${CMAKE_SYSTEM_NAME} MATCHES "Darwin")
    target_link_libraries(
        test_bufferGains
        PRIVATE libexternal
                kotekan_stages
                kotekan_libs
                kotekan_utils
                kotekan_core
                -Wl,-all_load
                kotekan_metadata)
else()
    target_link_libraries(
        test_bufferGains
        PRIVATE libexternal
                kotekan_stages
                kotekan_libs
                kotekan_utils
                kotekan_core
                -Wl,--whole-archive
                kotekan_metadata
                -Wl,--no-whole-archive)
endif()
target_include_directories(test_bufferGains PRIVATE ${KOTEKAN_SOURCE_DIR}/lib/stages
                                                    ${KOTEKAN_SOURCE_DIR}/lib/utils)

# test_basebandReadout - tests for the basebandReadout stage and the baseband API
add_executable(test_basebandReadout test_basebandReadout.cpp)
if(${CMAKE_SYSTEM_NAME} MATCHES "Darwin")
    target_link_libraries(
        test_basebandReadout
        PRIVATE libexternal
                kotekan_stages
                kotekan_libs
                kotekan_utils
                kotekan_core
                -Wl,-all_load
                kotekan_metadata)
else()
    target_link_libraries(
        test_basebandReadout
        PRIVATE libexternal
                kotekan_stages
                kotekan_libs
                kotekan_utils
                kotekan_core
                -Wl,--whole-archive
                kotekan_metadata
                -Wl,--no-whole-archive)
endif()
target_include_directories(test_basebandReadout PRIVATE ${KOTEKAN_SOURCE_DIR}/lib/stages
                                                        ${KOTEKAN_SOURCE_DIR}/lib/utils)

# test_basebandBeamReadout - tests for the basebandBeamReadout stage and its requests
add_executable(test_basebandBeamReadout test_basebandBeamReadout.cpp)
if(${CMAKE_SYSTEM_NAME} MATCHES "Darwin")
    target_link_libraries(
        test_basebandBeamReadout
        PRIVATE libexternal
                kotekan_stages
                kotekan_libs
                kotekan_utils
                kotekan_core
                -Wl,-all_load
                kotekan_metadata)
else()
    target_link_libraries(
        test_basebandBeamReadout
        PRIVATE libexternal
                kotekan_stages
                kotekan_libs
                kotekan_utils
                kotekan_core
                -Wl,--whole-archive
                kotekan_metadata
                -Wl,--no-whole-archive)
endif()
target_include_directories(test_basebandBeamReadout PRIVATE ${KOTEKAN_SOURCE_DIR}/lib/stages
                                                            ${KOTEKAN_SOURCE_DIR}/lib/utils)

# test_BasebandFileRaw - the baseband dump file: frames written and appended
add_executable(test_BasebandFileRaw test_BasebandFileRaw.cpp)
if(${CMAKE_SYSTEM_NAME} MATCHES "Darwin")
    target_link_libraries(test_BasebandFileRaw PRIVATE libexternal kotekan_libs kotekan_utils
                                                       kotekan_core -Wl,-all_load kotekan_metadata)
else()
    target_link_libraries(
        test_BasebandFileRaw
        PRIVATE libexternal
                kotekan_libs
                kotekan_utils
                kotekan_core
                -Wl,--whole-archive
                kotekan_metadata
                -Wl,--no-whole-archive)
endif()
target_include_directories(test_BasebandFileRaw PRIVATE ${KOTEKAN_SOURCE_DIR}/lib/utils)

# test_bufferRecv - tests for bufferRecv stage
add_executable(test_bufferRecv test_bufferRecv.cpp)
if(${CMAKE_SYSTEM_NAME} MATCHES "Darwin")
    target_link_libraries(
        test_bufferRecv
        PRIVATE libexternal
                kotekan_stages
                kotekan_libs
                kotekan_utils
                kotekan_core
                -Wl,-all_load
                kotekan_metadata)
else()
    target_link_libraries(
        test_bufferRecv
        PRIVATE libexternal
                kotekan_stages
                kotekan_libs
                kotekan_utils
                kotekan_core
                -Wl,--whole-archive
                kotekan_metadata
                -Wl,--no-whole-archive)
endif()
target_include_directories(test_bufferRecv PRIVATE ${KOTEKAN_SOURCE_DIR}/lib/stages)

# test_upchannelizeReference - the serial float32 upchannelization reference. The reference lives in
# lib/cuda, next to its only caller, but has no CUDA dependency of its own. Compile it directly
# rather than linking kotekan_cuda, so these tests still build and run on a machine without CUDA.
add_executable(test_upchannelizeReference test_upchannelizeReference.cpp
                                          ${KOTEKAN_SOURCE_DIR}/lib/cuda/upchannelizeReference.cpp)
target_include_directories(test_upchannelizeReference PRIVATE ${KOTEKAN_SOURCE_DIR}/lib/cuda)

add_executable(test_calcBBPhase test_calcBBPhase.cpp
                                ${KOTEKAN_SOURCE_DIR}/lib/stages/calcBBPhase.cpp)
target_link_libraries(test_calcBBPhase PRIVATE kotekan_core kotekan_metadata kotekan_utils
                                               libexternal)

add_executable(test_setBBBeams test_setBBBeams.cpp ${KOTEKAN_SOURCE_DIR}/lib/stages/setBBBeams.cpp)
target_link_libraries(test_setBBBeams PRIVATE kotekan_core kotekan_metadata kotekan_utils
                                              libexternal)
target_include_directories(test_setBBBeams PRIVATE ${KOTEKAN_SOURCE_DIR}/lib/stages)

add_executable(test_sumBBBeamPower test_sumBBBeamPower.cpp
                                   ${KOTEKAN_SOURCE_DIR}/lib/stages/sumBBBeamPower.cpp)
target_link_libraries(test_sumBBBeamPower PRIVATE kotekan_core kotekan_metadata kotekan_utils
                                                  libexternal)
target_include_directories(test_sumBBBeamPower PRIVATE ${KOTEKAN_SOURCE_DIR}/lib/stages)

add_executable(test_DtvRfiMask test_DtvRfiMask.cpp ${KOTEKAN_SOURCE_DIR}/lib/stages/DtvRfiMask.cpp)
target_link_libraries(test_DtvRfiMask PRIVATE kotekan_core kotekan_metadata kotekan_utils
                                              libexternal pilotproxy_decision)

add_executable(
    test_dtv_mask_enabled test_dtv_mask_enabled.cpp ${KOTEKAN_SOURCE_DIR}/lib/stages/DtvRfiMask.cpp
                          ${KOTEKAN_SOURCE_DIR}/lib/stages/N2Accumulate.cpp)
target_link_libraries(test_dtv_mask_enabled PRIVATE kotekan_core kotekan_metadata kotekan_utils
                                                    libexternal pilotproxy_decision)

add_executable(test_IncoherentBeamPower test_IncoherentBeamPower.cpp
                                        ${KOTEKAN_SOURCE_DIR}/lib/stages/IncoherentBeamPower.cpp)
target_link_libraries(test_IncoherentBeamPower PRIVATE kotekan_core kotekan_metadata kotekan_utils
                                                       libexternal)

add_executable(test_IncoherentBeamSearch test_IncoherentBeamSearch.cpp
                                         ${KOTEKAN_SOURCE_DIR}/lib/stages/IncoherentBeamSearch.cpp)
target_link_libraries(test_IncoherentBeamSearch PRIVATE kotekan_core kotekan_metadata kotekan_utils
                                                        libexternal)
# With HDF5 the test also writes the cutouts with hdf5FileWrite.
if(HDF5_FOUND AND HighFive_FOUND)
    target_sources(test_IncoherentBeamSearch
                   PRIVATE ${KOTEKAN_SOURCE_DIR}/lib/stages/hdf5FileWrite.cpp)
    target_link_libraries(
        test_IncoherentBeamSearch PRIVATE kotekan_stages kotekan_libs ${HDF5_HL_LIBRARIES}
                                          ${HDF5_LIBRARIES} HighFive::HighFive)
    target_include_directories(
        test_IncoherentBeamSearch PRIVATE ${KOTEKAN_SOURCE_DIR}/lib/stages
                                          ${KOTEKAN_SOURCE_DIR}/lib/utils ${HDF5_INCLUDE_DIRS})
endif()

add_executable(test_ProcessPacketMask test_ProcessPacketMask.cpp
                                      ${KOTEKAN_SOURCE_DIR}/lib/stages/ProcessPacketMask.cpp)
target_link_libraries(test_ProcessPacketMask PRIVATE kotekan_core kotekan_metadata kotekan_utils
                                                     libexternal)

# GnssN2RowsSubtract's arithmetic against assemble_epl's rows and a direct projection.
add_executable(test_gnss_rows_subtract test_gnss_rows_subtract.cpp
                                       ../../lib/stages/gnss/gnssEplAssemble.cpp)
target_include_directories(test_gnss_rows_subtract PRIVATE ../../lib/stages ../../lib/stages/gnss)
target_link_libraries(test_gnss_rows_subtract PRIVATE libexternal kotekan_core kotekan_utils)

if(FFTW_FOUND)
    add_executable(test_fftwEngine test_fftwEngine.cpp
                                   ${KOTEKAN_SOURCE_DIR}/lib/stages/fftwEngine.cpp)
    target_include_directories(test_fftwEngine SYSTEM PRIVATE ${FFTW_INCLUDES})
    target_link_libraries(test_fftwEngine PRIVATE kotekan_core kotekan_metadata kotekan_utils
                                                  libexternal ${FFTW_LIBRARIES})
endif()
