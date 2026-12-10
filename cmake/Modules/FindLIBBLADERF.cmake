# Finds the libbladeRF include path and library. Sets the following if libbladeRF is found:
# LIBBLADERF_FOUND, LIBBLADERF_INCLUDE_DIR, LIBBLADERF_LIBRARIES, LIBBLADERF_VERSION (from
# LIBBLADERF_API_VERSION in libbladeRF.h, so find_package(LIBBLADERF 2.5) rejects older ones).

include(FindPackageHandleStandardArgs)

find_path(
    LIBBLADERF_INCLUDE_DIR
    NAMES libbladeRF.h
    PATHS /usr/include /usr/local/include)

find_library(
    LIBBLADERF_LIBRARIES
    NAMES bladeRF
    PATHS /usr/local/lib /usr/lib)

if(LIBBLADERF_INCLUDE_DIR)
    # (major << 24) | (minor << 16) | (patch << 8). Headers before 1.5 do not define it.
    set(LIBBLADERF_VERSION "0")
    file(STRINGS "${LIBBLADERF_INCLUDE_DIR}/libbladeRF.h" _bladerf_api
         REGEX "^#define LIBBLADERF_API_VERSION")
    string(REGEX MATCH "0x[0-9A-Fa-f]+" _bladerf_api "${_bladerf_api}")
    if(_bladerf_api)
        math(EXPR _bladerf_major "(${_bladerf_api} >> 24) & 0xff")
        math(EXPR _bladerf_minor "(${_bladerf_api} >> 16) & 0xff")
        math(EXPR _bladerf_patch "(${_bladerf_api} >> 8) & 0xff")
        set(LIBBLADERF_VERSION "${_bladerf_major}.${_bladerf_minor}.${_bladerf_patch}")
    endif()
endif()

find_package_handle_standard_args(
    LIBBLADERF
    REQUIRED_VARS LIBBLADERF_LIBRARIES LIBBLADERF_INCLUDE_DIR
    VERSION_VAR LIBBLADERF_VERSION)

mark_as_advanced(LIBBLADERF_INCLUDE_DIR LIBBLADERF_LIBRARIES)
