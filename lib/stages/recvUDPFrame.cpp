#include "recvUDPFrame.hpp"

#include "Config.hpp"          // for Config
#include "DataType.hpp"        // for DataType, KOTEKAN_FLOAT16, float16_t
#include "StageFactory.hpp"    // for REGISTER_KOTEKAN_STAGE
#include "Symbol.hpp"          // for Symbol
#include "Telescope.hpp"       // for Telescope, stream_t
#include "buffer.hpp"          // for Buffer
#include "bufferContainer.hpp" // for bufferContainer
#include "chordMetadata.hpp"   // for chordMetadata, get_chord_metadata, CHORD_META_MAX_FREQ
#include "kotekanLogging.hpp"  // for INFO, DEBUG, ERROR
#include "kotekanTrackers.hpp" // for KotekanTrackers

#include "fmt.hpp" // for compile_string_to_view

#include <algorithm>   // for max
#include <assert.h>    // for assert
#include <cmath>       // for fmod
#include <functional>  // for bind, function, _1, _2
#include <random>      // for mt19937
#include <signal.h>    // for raise, SIGINT
#include <stdexcept>   // for invalid_argument
#include <stdint.h>    // for int8_t, uint32_t, uint8_t, int16_t, int32_t, uint64_t
#include <strings.h>   // for bzero
#include <sys/time.h>  // for gettimeofday, timeval
#include <sys/types.h> // for uint
#include <unistd.h>    // for usleep
#include <vector>      // for vector


using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;

using kotekan::connectionInstance;
using kotekan::HTTP_RESPONSE;
using kotekan::restServer;

REGISTER_KOTEKAN_STAGE(recvUDPFrame);

recvUDPFrame::recvUDPFrame(Config& config, const std::string& unique_name,
                         bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&recvUDPFrame::main_thread, this)) {

    buf = get_buffer("out_buf");
    buf->register_producer(unique_name);

    _value_type = kotekan::string_to_type(config.get_default<std::string>(unique_name, "value_type", "int8"));
    _name = config.get_default<std::string>(unique_name, "name", "E");
    _array_shape = config.get_default<std::vector<int>>(
        unique_name, "array_shape", std::vector<int>({int(buf->frame_size) / type_size}));
    {
        size_t sz = type_size;
        for (int s : _array_shape)
            sz *= s;
        if (sz != buf->frame_size)
            // clang-format off
            throw std::invalid_argument("recvUDPFrame: product of 'array_shape' config setting must equal the buffer frame size");
        // clang-format on
    }
    _dim_name = config.get_default<std::vector<std::string>>(unique_name, "dim_name",
                                                             std::vector<std::string>({"D"}));
    if (_array_shape.size() != _dim_name.size()) {
        throw std::invalid_argument("recvUDPFrame: 'array_shape' and 'dim_name' config "
                                    "settings must be the same length!");
    }

    samples_per_data_set = config.get_default<int>(unique_name, "samples_per_data_set", 32768);
    num_frames = config.get_default<int>(unique_name, "num_frames", -1);
    // TODO: rename this parameter to `num_freq_per_stream` in the config
    _num_freq_in_frame = config.get_default<size_t>(unique_name, "num_local_freq", 1);
    _first_frame_index = config.get_default<uint32_t>(unique_name, "first_frame_index", 0);
    _meta_time_downsample_factor =
        config.get_default<int>(unique_name, "meta_time_downsample_factor", 1);

    _manual_freq_ids = config.get_default<std::vector<uint32_t>>(unique_name, "manual_freq_ids",
                                                                 std::vector<uint32_t>());
}


recvUDPFrame::~recvUDPFrame() { }

void recvUDPFrame::main_thread() {

    int frame_id = 0;
    int frame_id_abs = 0;
    uint64_t seq_num = samples_per_data_set * _first_frame_index;

    auto& telescope = Telescope::instance();
    std::string telescope_type = telescope.get_name();

    while (!stop_thread) {
        void *frame = (void*)buf->wait_for_empty_frame(unique_name, frame_id);
        if (frame == nullptr)
            break;

        buf->allocate_new_metadata_object(frame_id);
        std::shared_ptr<chordMetadata> chordmeta = get_chord_metadata(buf, frame_id);

        chordmeta->set_fpga_seq_num(seq_num);
        chordmeta->set_time_downsampling_fpga(_meta_time_downsample_factor);

        // TODO: Fix this, cannot change from frame to frame (and should not be "now")
        time_t now;
        gettimeofday(&now, nullptr);
        chordmeta->set_first_packet_recv_time(now);

        chordmeta->set_name(_name);
        chordmeta->dims = (int)_array_shape.size();
        for (int d = 0; d < chordmeta->dims; ++d)
            chordmeta->set_array_dimension(d, _array_shape[d], _dim_name[d]);
        chordmeta->set_strides_simple();
        // frame_desc is set only after "type" has been decoded below

        // Set frequency channel metadata

        assert(_num_freq_in_frame <= CHORD_META_MAX_FREQ);
        std::vector<int> coarse_freq(_num_freq_in_frame);
        std::vector<int> freq_upchan_factor(coarse_freq.size());
        std::vector<int> freq_upchan_index(coarse_freq.size());
        for (int f = 0; f < static_cast<int>(coarse_freq.size()); f++) {
            if (_manual_freq_ids.size() > 0)
                coarse_freq[f] = _manual_freq_ids[f % _manual_freq_ids.size()];
            else
                coarse_freq[f] = f;
            freq_upchan_factor[f] = 1;
            freq_upchan_index[f] = 0;
        }

        chordmeta->set_coarse_freq(coarse_freq);
        chordmeta->set_freq_upchan_factor(freq_upchan_factor);
        chordmeta->set_freq_upchan_index(freq_upchan_index);

        chordmeta->set_frame_counter(frame_id_abs);

        chordmeta->type = _value_type;

        // this needs the decoded type
        // could be moved into constructor, but need the bit of code above
        /* new style array description */
        const std::vector<ptrdiff_t> extents(_array_shape.begin(), _array_shape.end());
        const std::vector<kotekan::Symbol> dimnames(_dim_name.begin(), _dim_name.end());

        buf->allocate_ndarray_frame_desc(chordmeta->type, _name, extents, dimnames);
        /* test that things are consistent */
        chordmeta->check_frame_desc(buf->get_ndarray_frame_desc());

        // RECV data

        buf->mark_frame_full(unique_name, frame_id);

        frame_id_abs += 1;
        frame_id = frame_id_abs % buf->num_frames;

        seq_num += samples_per_data_set;
    }
}
