project(kotekan_metadata)

add_library(
    kotekan_metadata
    chordMetadata.cpp
    jsonMetadata.cpp
    HFBMetadata.cpp
    BasebandMetadata.cpp
    BeamMetadata.cpp
    SingleBeamMetadata.cpp
    N2Metadata.cpp
    N2Layout.cpp
    N2FrameDesc.cpp
    DataType.cpp
    NDMetadata.cpp
    NDArray.cpp
    FrameDesc.cpp
    Symbol.cpp)

target_link_libraries(kotekan_metadata PRIVATE kotekan_utils)
target_include_directories(kotekan_metadata PUBLIC .)

if(CUDAToolkit_FOUND)
    target_include_directories(kotekan_metadata INTERFACE ${CUDAToolkit_INCLUDE_DIRS})
endif()
