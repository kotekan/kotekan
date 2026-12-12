project(libkotekan_testing)

add_library(
    kotekan_testing
    applyGenPL.cpp
    chimeMetadataDump.cpp
    constDataCheck.cpp
    fakeGpu.cpp
    fakeGpuPattern.cpp
    FakeVis.cpp
    FakeN2.cpp
    FakeHFB.cpp
    FakeVisPattern.cpp
    gpuSimulate.cpp
    gpuSimulateCudaFRBBeamformer.cpp
    gpuSimulateCudaUpchannelize.cpp
    gpuSimulateN2kCorr.cpp
    gpuSimulateN2kPLExpand.cpp
    gpuSimulateN2kPL1bitCorr.cpp
    gpuSimulatePLMaskAccumulator.cpp
    gpuSimulateRFIS012.cpp
    gpuSimulateRFIS012bar.cpp
    gpuSimulateRFIS012tilde.cpp
    gpuSimulateRFISK.cpp
    inventBFMask.cpp
    inventVoltage.cpp
    inventVoltageCHIME.cpp
    inventPLMask.cpp
    N2FringeStop.cpp
    networkOutputSim.cpp
    simVdifData.cpp
    testDataCheck.cpp
    testDataCheckExpected.cpp
    testDataGenQuad.cpp
    testDataGenFloat.cpp
    testFRB3Tone.cpp
    testLostCountsGen.cpp
    testLostSamplesToPLMask.cpp
    testN2kGen.cpp
    testRFIS012Gen.cpp
    testRFImaskGen.cpp
    testRFIFrameMaskGen.cpp
    testSkySignal.cpp
    TestDropFrames.cpp
    testCHORDTelescope.cpp
    testXpose.cpp
    TimeUtilDump.cpp
    GenHFBFrames.cpp
    pulsarSimProcess.cpp
    visNoise.cpp
    visDrop.cpp
    waitingForAllTests.cpp
    zeroLowerTriangle.cpp
    visTestPattern.cpp)

target_include_directories(kotekan_testing PUBLIC .)

target_link_libraries(kotekan_testing PRIVATE libexternal kotekan_libs)

# testSkySignal uses FFTW for correlated sky noise.
if(FFTW_FOUND)
    target_include_directories(kotekan_testing SYSTEM PUBLIC ${FFTW_INCLUDES})
    target_include_directories(kotekan_testing PRIVATE ../stages)
    target_link_libraries(kotekan_testing PRIVATE ${FFTW_LIBRARIES})
endif()
