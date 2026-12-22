project(kotekan_libs)

set(HDF5_CONDITION
    $<AND:$<BOOL:${HDF5_FOUND}>,$<BOOL:${HighFive_FOUND}>,$<BOOL:${HDF5Plugin_PLUGIN_DIR}>>)

# GNSS signals: the code generators, the signal descriptors, the overlays and the band plan.
# Standard C++ only.
add_library(
    kotekan_gnss_signals
    gnss/beidou3sCode.cpp
    gnss/beidouB1CCode.cpp
    gnss/beidouB1ICode.cpp
    gnss/beidouB2aCode.cpp
    gnss/beidouB2bCode.cpp
    gnss/beidouB3ICode.cpp
    gnss/galileoE1Code.cpp
    gnss/galileoE5aCode.cpp
    gnss/galileoE5bCode.cpp
    gnss/galileoE6Code.cpp
    gnss/glonassCACode.cpp
    gnss/glonassL2OCCode.cpp
    gnss/glonassL3OCCode.cpp
    gnss/glonassPCode.cpp
    gnss/gpsCACode.cpp
    gnss/gpsL1CCode.cpp
    gnss/gpsL2CCode.cpp
    gnss/gpsL5Code.cpp
    gnss/gpsPCode.cpp
    gnss/guowang1202Code.cpp
    gnss/guowang1202Nav.cpp
    gnss/qzssL6Code.cpp
    gnss/gnssSignal.cpp
    gnss/gnssOverlay.cpp
    gnss/gnssBandPlan.cpp)
target_include_directories(kotekan_gnss_signals PUBLIC gnss)

add_library(
    kotekan_stages
    beamformingPostProcess.cpp
    chrxUplink.cpp
    computeDualpolPower.cpp
    fullPacketDump.cpp
    pulsarPostProcess.cpp
    loadFeedGains.cpp
    processFeedGains.cpp
    processFRBFeedGains.cpp
    nDiskFileWrite.cpp
    nDiskFileRead.cpp
    networkPowerStream.cpp
    integratePowerStream.cpp
    monitorBuffer.cpp
    networkInputPowerStream.cpp
    parseReorderDefault.cpp
    rawFileRead.cpp
    rawFileWrite.cpp
    waitingForMaxFrames.cpp
    $<$<BOOL:${ASDF_CXX_FOUND}>:asdfFileRead.cpp>
    $<$<BOOL:${ASDF_CXX_FOUND}>:asdfFileWrite.cpp>
    $<$<BOOL:${GDAL_FOUND}>:gdalFileRead.cpp>
    $<$<BOOL:${GDAL_FOUND}>:gdalFileWrite.cpp>
    $<$<BOOL:${GDAL_FOUND}>:gdalFiles.cpp>
    $<${HDF5_CONDITION}:hdf5N2Write.cpp>
    $<${HDF5_CONDITION}:hdf5FileRead.cpp>
    $<${HDF5_CONDITION}:hdf5FileReadSingleFile.cpp>
    $<${HDF5_CONDITION}:hdf5FileWrite.cpp>
    $<${HDF5_CONDITION}:hdf5Files.cpp>
    vdifStream.cpp
    recvSingleDishVDIF.cpp
    streamSingleDishVDIF.cpp
    accumulate.cpp
    bufferStatus.cpp
    bufferSend.cpp
    bufferRecv.cpp
    simpleAutocorr.cpp
    SampleAutocorr.cpp
    SimpleCrosscorr.cpp
    gnss/gnssChannelizedDespread.cpp
    gnss/GnssQuantize44.cpp
    gnss/GnssCoherentCombiner.cpp
    gnss/gnssCombinerChain.cpp
    gnss/GnssCskDespread.cpp
    gnss/GnssNavSymbols.cpp
    gnss/gnssNavSymbols.cpp
    gnss/GnssNavSymbolSend.cpp
    gnss/gnssNavSym.cpp
    gnss/gnssMirrorRecord.cpp
    gnss/GnssMirrorRecv.cpp
    gnss/GnssPwRecv.cpp
    # The tracker -> broker telemetry transport, outside the FFTW block: the gather half runs on
    # the broker host, which has no F-engine, GPU or FFTW.
    gnss/GnssTelemPack.cpp
    gnss/GnssTelemSend.cpp
    gnss/gnssTelemChain.cpp
    gnss/gnssHostRows.cpp
    gnss/gnssRecRows.cpp
    gnss/GnssTelemGather.cpp
    # The fleet code loop runs in the gather instance beside GnssTelemGather (the only place
    # with the whole fleet at frame rate), so it is in the same no-FFTW block.
    gnss/GnssFleetTrim.cpp
    # The fleet lane plan is made there too, and its frames are sent from both ends.
    gnss/GnssFleetLanePlan.cpp
    gnss/GnssFleetPlanSend.cpp
    # The record stream's sender, for either end, and its sums on the receiving host.
    gnss/GnssRecStreamSend.cpp
    gnss/GnssRecSum.cpp
    gnss/gnssRecSum.cpp
    # The beam-cube archiver's writer runs on the archive host, with no FFTW either.
    gnss/GnssCubeWrite.cpp
    # The gnss interface document is served by every binary.
    gnss/gnssInterface.cpp
    freqSplit.cpp
    FreqSubset.cpp
    prodSubset.cpp
    N2Subset.cpp
    N2AutoSpectrum.cpp
    countCheck.cpp
    visAccumulate.cpp
    visCompression.cpp
    timeDownsample.cpp
    basebandBeamReadout.cpp
    basebandReadout.cpp
    BasebandWriter.cpp
    BaseWriter.cpp
    HFBWriter.cpp
    RawReader.cpp
    VisRawReader.cpp
    VisWriter.cpp
    HFBRawReader.cpp
    restInspectFrame.cpp
    frbNetworkSend.cpp
    pulsarNetworkProcess.cpp
    bufferMerge.cpp
    bufferCopy.cpp
    bufferSwitch.cpp
    bufferDelay.cpp
    bufferQuiet.cpp
    BufferSplit.cpp
    InputSubset.cpp
    setScatterIndices.cpp
    setBBBeams.cpp
    sumBBBeamPower.cpp
    calcBBPhase.cpp
    setUpchanGain.cpp
    setFRB1Phase.cpp
    setFRBBeams.cpp
    calcFRB2Weights.cpp
    # RFI Pipeline Processes
    rfiVDIF.cpp
    rfiAVXVDIF.cpp
    ReceiveFlags.cpp
    valve.cpp
    frameWindowGate.cpp
    visTransform.cpp
    visDebug.cpp
    removeEv.cpp
    HFBAccumulate.cpp
    compressLostSamples.cpp
    lostSamplesToPLMask.cpp
    lostSamplesToN2Counts.cpp
    rfiBroadcast.cpp
    bufferBadInputs.cpp
    bufferGains.cpp
    RfiFrameDrop.cpp
    VisSharedMemWriter.cpp
    DataQuality.cpp
    BeamExtract.cpp
    BeamInspect.cpp
    configTrackerWriter.cpp
    FPGAMonitor.cpp
    givenDataGen.cpp
    testDataGen.cpp
    testDataGenFewHot.cpp
    DPDKShuffleSimulate.cpp
    BadInputFlag.cpp
    hexDump.cpp
    ProcessPacketMask.cpp
    printSparse.cpp
    ExampleProducer.cpp
    ExampleConsumer.cpp
    ExampleDotProduct.cpp
    N2Accumulate.cpp
    N2TimeDownsample.cpp
    TransposeBasebandArray.cpp
    dropAllFrames.cpp
    N2FrameToVisFrame.cpp
    RfiMaskSum.cpp
    DtvRfiMask.cpp
    NDArrayTimeConcat.cpp
    IncoherentBeamPower.cpp
    IncoherentBeamSearch.cpp
    RfiFrameMask.cpp
    RfiSKMetrics.cpp
    CountLostPLSamplesScalar.cpp
    PLMaskExpandedToCompact.cpp
    # Julia
    $<$<BOOL:${Julia_FOUND}>:juliaHelloWorld.cpp>)

target_link_libraries(kotekan_stages PUBLIC kotekan_gnss_signals)
target_include_directories(kotekan_stages PRIVATE . gnss)

if(LIBAIRSPY_FOUND)
    target_sources(kotekan_stages PRIVATE airspyInput.cpp)
    target_include_directories(kotekan_stages SYSTEM PRIVATE ${LIBAIRSPY_INCLUDE_DIR})
    target_link_libraries(kotekan_stages PRIVATE ${LIBAIRSPY_LIBRARIES})
    if(FFTW_FOUND)
        target_sources(kotekan_stages PRIVATE AirspyAlign.cpp)
        target_include_directories(kotekan_stages SYSTEM PRIVATE ${FFTW_INCLUDES})
        target_link_libraries(kotekan_stages PRIVATE ${FFTW_LIBRARIES})
    endif()
endif()

if(LIBBLADERF_FOUND)
    target_sources(kotekan_stages PRIVATE bladeRFInput.cpp)
    target_include_directories(kotekan_stages SYSTEM PRIVATE ${LIBBLADERF_INCLUDE_DIR})
    target_link_libraries(kotekan_stages PRIVATE ${LIBBLADERF_LIBRARIES})
endif()

if(FFTW_FOUND)
    target_sources(
        kotekan_stages
        PRIVATE fftwEngine.cpp
                dspPfbPrototype.cpp
                gnss/gnssChannelizedAcquire.cpp
                gnss/gnssChannelizedReplica.cpp
                gnss/gnssSeedTransport.cpp
                gnss/GnssChannelizedSearch.cpp
                gnss/GnssChordVoltageTap.cpp
                gnss/GnssMirrorLanes.cpp
                gnss/gnssEplAssemble.cpp
                gnss/GnssGpuRecordAssemble.cpp
                gnss/GnssRecStream.cpp
                gnss/gnssRecordChain.cpp
                gnss/GnssChordDequantize.cpp
                gnss/GnssChanAlignMerge.cpp
                gnss/GnssN2Project.cpp
                gnss/GnssN2RowsSubtract.cpp
                gnss/GnssProjBoardTestPub.cpp)
    if(USE_CUDA)
        # gnssPsiTable.cpp builds the Psi tables for cudaGnssPsiSynth's kernels (it includes their
        # CUDA header), so it is compiled with its CUDA users.
        target_sources(
            kotekan_stages PRIVATE gnss/cudaGnssChordTrack.cpp gnss/cudaGnssInject.cpp
                                   gnss/cudaGnssMirrorInject.cpp
                                   gnss/cudaGnssTrack.cpp gnss/gnssPsiTable.cpp
                                   gnss/gnssTrackChain.cpp)
    endif()
    target_include_directories(kotekan_stages SYSTEM PRIVATE ${FFTW_INCLUDES})
    target_link_libraries(kotekan_stages PRIVATE ${FFTW_LIBRARIES})
endif()

if(ASDF_CXX_FOUND)
    target_include_directories(kotekan_stages PRIVATE ${ASDF_CXX_INCLUDE_DIRS})
    target_link_options(kotekan_stages PUBLIC ${ASDF_CXX_LDFLAGS})
    target_link_libraries(kotekan_stages PUBLIC ${ASDF_CXX_LIBRARIES})
endif()

if(GDAL_FOUND)
    target_link_libraries(kotekan_stages PRIVATE GDAL::GDAL)
endif()

if(HDF5_FOUND
   AND HighFive_FOUND
   AND HDF5Plugin_PLUGIN_DIR)
    target_sources(kotekan_stages PRIVATE applyGains.cpp)
    target_include_directories(kotekan_stages SYSTEM PRIVATE ${HDF5_INCLUDE_DIRS})
    target_link_libraries(kotekan_stages PRIVATE ${HDF5_HL_LIBRARIES} ${HDF5_LIBRARIES}
                                                 HighFive::HighFive)
    # applyGains.cpp uses std::atomic<timespec>, which relies on libatomic on some platforms (not
    # needed on macOS where atomics are built into the compiler runtime)
    if(NOT APPLE)
        target_link_libraries(kotekan_stages PRIVATE atomic)
    endif()
endif()

if(${USE_ZARR})
    target_include_directories(kotekan_stages PRIVATE ${ZARR_CXX_INCLUDE_DIRS})
    target_link_options(kotekan_stages PUBLIC ${ZARR_CXX_LDFLAGS})
    target_link_libraries(kotekan_stages PUBLIC ${ZARR_CXX_LIBRARIES})
endif()

if(HDF5_FOUND
   AND HighFive_FOUND
   AND HDF5Plugin_PLUGIN_DIR
   AND OpenMP_FOUND)
    target_sources(kotekan_stages PRIVATE Transpose.cpp VisTranspose.cpp HFBTranspose.cpp)
endif()

if(${Julia_FOUND})
    target_include_directories(kotekan_stages INTERFACE ${JULIA_INCLUDE_DIRS})
    target_link_libraries(kotekan_stages INTERFACE ${JULIA_LIBRARY})
    add_definitions(-DWITH_JULIA)
endif()

if(OpenMP_FOUND)
    target_sources(kotekan_stages PRIVATE VisTruncate.cpp HFBTruncate.cpp)
endif()

if(LAPACKE_FOUND AND BLAZE_FOUND)
    target_sources(kotekan_stages PRIVATE RingMapMaker.cpp EigenN2Iter.cpp)
    target_include_directories(kotekan_stages SYSTEM PRIVATE ${LAPACKE_INCLUDE_DIRS} ${BLAZE_PATH})
    target_link_libraries(kotekan_stages PRIVATE ${LAPACKE_LIBRARIES})
    if(DEFINED OPENBLAS_EXTRA_LIB AND OPENBLAS_EXTRA_LIB)
        target_link_libraries(kotekan_stages PRIVATE ${OPENBLAS_EXTRA_LIB})
    endif()
endif()

# Libevent core&pthreads is required for bufferRecv
find_package(LIBEVENT REQUIRED)
target_link_libraries(
    kotekan_stages
    PUBLIC ${LIBEVENT_CORE}
    PRIVATE ${LIBEVENT_PTHREAD})

target_link_libraries(kotekan_stages PRIVATE kotekan_libs libexternal pilotproxy_decision)

# -lrt is needed for shm_open in VisSharedMemWriter on linux but not Clang
if(NOT ${CMAKE_SYSTEM_NAME} MATCHES "Darwin" AND NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_link_libraries(kotekan_stages PRIVATE rt)
endif()

# -latomic was historically required for applyGains on some platforms, but newer toolchains on
# x86_64 provide the necessary builtins without an extra library.  Add it only when the build system
# requests it explicitly via KOTEKAN_FORCE_LIBATOMIC.
if(KOTEKAN_FORCE_LIBATOMIC)
    target_link_libraries(kotekan_stages PRIVATE atomic)
endif()

if(CUDAToolkit_FOUND)
    target_include_directories(kotekan_stages PUBLIC ${CUDAToolkit_INCLUDE_DIRS})
    message(STATUS "kotekan_stages include dirs: ")
    get_target_property(STAGES_INCLUDES kotekan_stages INCLUDE_DIRECTORIES)
    message(STATUS "${STAGES_INCLUDES}")
endif()

# GPU GNSS stages: only with CUDA; GNSS_CUDA enables the search's device paths. One-way link stages
# -> kotekan_cuda (kernel only).
if(USE_CUDA)
    target_sources(kotekan_stages PRIVATE gnss/GnssCudaDespread.cpp)
    # The device-resident acquisition search; it needs cuFFT.
    target_sources(kotekan_stages PRIVATE gnss/GnssCudaAcquire.cpp)
    target_link_libraries(kotekan_stages PRIVATE kotekan_cuda CUDA::cufft)
    target_compile_definitions(kotekan_stages PRIVATE GNSS_CUDA=1)
endif()
