#include "gpuSimulateCudaUpchannelize.hpp"

#include "Config.hpp"          // for Config
#include "DataType.hpp"        // for float16_t, KOTEKAN_FLOAT16, IWYU pragma: keep
#include "StageFactory.hpp"    // for REGISTER_KOTEKAN_STAGE
#include "buffer.hpp"          // for Buffer
#include "bufferContainer.hpp" // for bufferContainer
#include "kotekanLogging.hpp"  // for INFO, DEBUG
#include "oneHotMetadata.hpp"  // for metadata_is_onehot, get_onehot_frame_counter, get_onehot_...
#include "visUtil.hpp"         // for get4, set4, int4x2_t

#include "fmt.hpp" // for compile_string_to_view, format, format_string

#include <algorithm>  // for max, min
#include <array>      // for array
#include <assert.h>   // for assert
#include <cmath>      // for pow, M_PI, cos, floor
#include <complex>    // for complex, operator*, polar, abs, sin
#include <cstddef>    // for size_t
#include <functional> // for bind, function
#include <stdexcept>  // for runtime_error
#include <utility>    // for pair
#include <vector>     // for vector

using kotekan::bufferContainer;
using kotekan::Config;

REGISTER_KOTEKAN_STAGE(gpuSimulateCudaUpchannelize);

gpuSimulateCudaUpchannelize::gpuSimulateCudaUpchannelize(Config& config,
                                                         const std::string& unique_name,
                                                         bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container,
          std::bind(&gpuSimulateCudaUpchannelize::main_thread, this)) {
    _num_dishes_x = config.get<int>(unique_name, "num_dishes_x");
    _num_dishes_y = config.get<int>(unique_name, "num_dishes_y");
    _num_local_freq = config.get<int>(unique_name, "num_local_freq");
    _samples_per_data_set = config.get<int>(unique_name, "samples_per_data_set");

    voltage_buf = get_buffer("voltage_buf");
    beams_buf = get_buffer("beams_buf");
    voltage_buf->register_consumer(unique_name);
    beams_buf->register_producer(unique_name);
}

gpuSimulateCudaUpchannelize::~gpuSimulateCudaUpchannelize() {}

///////////////////////////////////////////////////////////////////////

void gpuSimulateCudaUpchannelize::main_thread() {
    using namespace kotekan;

    int voltage_frame_id = 0;
    int beams_frame_id = 0;

    const Telescope &tel = Telescope::instance();

    while (!stop_thread) {
        int4x2_swapped_withoffset_t* voltage_in =
            (int4x2_swapped_withoffset_t*)voltage_buf->wait_for_full_frame(unique_name, voltage_frame_id);
        if (voltage_in == nullptr)
            break;
        float16_t beams =
            (float16_t*)beams_buf->wait_for_empty_frame(unique_name, beams_frame_id);
        if (voltage_out == nullptr)
            break;

        const auto metadata = voltage_buf->get_chord_metadata(voltage_frame_id);
        const auto coarse_freq = metadata->get_coarse_freq();
        const auto freq_upchan_factor = get_freq_upchan_factor();

        const double freq = metadata

        const int4x2_swapped_withoffset_t voltage = *voltage_in[idx];

        std::complex<float> Etaubeta{((voltage >> 4) & 0xf) - 8., ((voltage >> 0) & 0xf) - 8.};

        // this implements Eq (2) of the "CHORD FRB beamformer" document
        //
        // \tilde E_{\tau \beta} = \sum_{m=0}^{M-1} \sum_{n=0}^{N-1}
        //   E_{\tau m n} \exp\left(
        //     \frac{2\pi i m}{M} \theta_\beta + \frac{2\pi i n}{N} \theta'_\beta
        //
        // where \theta, \theta' are (footnote 1) given by
        //
        // \theta = \frac{M (\hat n \cdot \sigma)}{\lambda}
        //
        // where \hat n is a unit vector pointing towards the sky location, 
        // \sigma is a 3 vector of the diplacement vector in the NS and EW
        // directions (for \theta, \theta' respectively), and \lambda is the
        // radio wavelength.

        voltage_buf->pass_metadata(voltage_frame_id, beams_buf, output_frame_id);
        voltage_buf->mark_frame_empty(unique_name, voltage_frame_id);
        beams_buf->mark_frame_full(unique_name, beams_frame_id);

        voltage_frame_id = (voltage_frame_id + 1) % voltage_buf->num_frames;
        beams_frame_id = (beams_frame_id + 1) % beam_buf->num_frames;
    }
}
