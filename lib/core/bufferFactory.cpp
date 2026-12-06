#include "bufferFactory.hpp"

#include "Config.hpp"         // for Config
#include "FrameDesc.hpp"      // for FrameDesc
#include "HFBFrameView.hpp"   // for HFBFrameView
#include "N2FrameDesc.hpp"    // for N2FrameDesc
#include "NDArray.hpp"        // for GenericNDArray
#include "buffer.hpp"         // for GenericBuffer, Buffer
#include "kotekanLogging.hpp" // for INFO_NON_OO, WARN_NON_OO
#include "metadata.hpp"       // for metadataPool
#include "numaPolicy.hpp"     // for ScopedNumaPolicy
#include "ringbuffer.hpp"     // for RingBuffer
#include "visBuffer.hpp"      // for VisFrameView

#include "fmt.hpp" // for compile_string_to_view, format, fmt

#include <cstdint>   // for int32_t, uint32_t, uint8_t
#include <json.hpp>  // for basic_json, iter_impl, json
#include <stddef.h>  // for size_t
#include <stdexcept> // for runtime_error
#include <vector>    // for vector

using json = nlohmann::json;
using std::map;
using std::string;

namespace kotekan {

bufferFactory::bufferFactory(Config& _config,
                             map<string, std::shared_ptr<metadataPool>>& _metadataPools) :
    config(_config), metadataPools(_metadataPools) {}

bufferFactory::~bufferFactory() {}

map<string, GenericBuffer*> bufferFactory::build_buffers() {
    map<string, GenericBuffer*> buffers;
    // Start parsing tree, put the buffers in the "buffers" map
    build_from_tree(buffers, config.get_full_config_json(), "");
    return buffers;
}

void bufferFactory::build_from_tree(map<string, GenericBuffer*>& buffers, const json& config_tree,
                                    const string& path) {

    for (json::const_iterator it = config_tree.begin(); it != config_tree.end(); ++it) {
        // If the item isn't an object we can just ignore it.
        if (!it.value().is_object()) {
            continue;
        }

        // Check if this is a kotekan_buffer block, and if so create the buffer.
        string buffer_type = it.value().value("kotekan_buffer", "none");
        if (buffer_type != "none") {
            string name = it.key();
            if (buffers.count(name) != 0)
                FATAL_ERROR_NON_OO("The buffer named {:s} has already been defined!", name);
            buffers[name] =
                new_buffer(buffer_type, name, fmt::format(fmt("{:s}/{:s}"), path, it.key()));
            continue;
        }

        // Recursive part.
        // This is a section/scope not a buffer block.
        build_from_tree(buffers, it.value(), fmt::format(fmt("{:s}/{:s}"), path, it.key()));
    }
}

GenericBuffer* bufferFactory::new_buffer(const string& type_name, const string& name,
                                         const string& location) {
    // DEBUG("Creating buffer of type: {:s}, at config tree path: {:s}", name, location);
    string metadataPool_name = config.get_default<std::string>(location, "metadata_pool", "none");
    int32_t numa_node = config.get_default<int32_t>(location, "numa_node", 0);
    std::string s_log_level = config.get<std::string>(location, "log_level");

    // Place the buffer object, its frame descriptor, and everything else built
    // here on the same NUMA node as the frames. The thread building the
    // pipeline is not pinned, so without this they would land wherever it
    // happened to be running.
    ScopedNumaPolicy bind_memory(numa_node);

    std::shared_ptr<metadataPool> pool;
    if (metadataPool_name != "none") {
        if (metadataPools.count(metadataPool_name) != 1) {
            FATAL_ERROR_NON_OO(
                "The buffer {:s} is requesting metadata pool named {:s} but no pool exists.", name,
                metadataPool_name);
        }
        pool = metadataPools[metadataPool_name];
    }

    // See also buffer::is_frame_buffer(), which looks for these frame-buffer type strings
    // ("standard", "vis", "hfb", "N2", "ndarray")
    size_t frame_size = 0;
    std::shared_ptr<kotekan::FrameDesc> frame_desc = nullptr;
    if (type_name == "standard") {
        frame_size = config.get<size_t>(location, "frame_size");
    } else if (type_name == "vis") {
        frame_size = VisFrameView::calculate_frame_size(config, location);
    } else if (type_name == "N2") {
        frame_desc = std::make_shared<N2FrameDesc>(config, location);
        frame_size = frame_desc->get_byte_size();
    } else if (type_name == "ndarray") {
        frame_desc = GenericNDArray::from_config(config, location);
        frame_size = frame_desc->get_byte_size();
    } else if (type_name == "hfb") {
        frame_size = HFBFrameView::calculate_frame_size(config, location);
    }

    GenericBuffer* buf;
    if (frame_size != 0) {
        uint32_t num_frames = config.get<uint32_t>(location, "num_frames");
        bool use_hugepages = config.get_default<bool>(location, "use_hugepages", false);
        bool mlock_frames = config.get_default<bool>(location, "mlock_frames", true);
        bool zero_new_frames = config.get_default<bool>(location, "zero_new_frames", true);
        uint8_t zero_value = config.get_default<uint8_t>(location, "zero_value", 0x00);
        const std::vector<int> cpu_affinity =
            config.get_default<std::vector<int>>(location, "cpu_affinity", {});
        INFO_NON_OO("Creating {:s}Buffer named {:s} with {:d} frames, frame size of {:d} and "
                    "metadata pool {:s} on numa_node {:d}",
                    type_name, name, num_frames, frame_size, metadataPool_name, numa_node);
        const std::string dma_heap = config.get_default<std::string>(location, "dma_heap", "");
        buf = new Buffer(num_frames, frame_size, pool, name, type_name, numa_node, use_hugepages,
                         mlock_frames, cpu_affinity, zero_new_frames, zero_value, dma_heap);

        // Set frame descriptor if one was created
        if (frame_desc) {
            static_cast<Buffer*>(buf)->ensure_frame_desc(frame_desc);
        }

        // peek_hold: defer recycling of the newest full frame until the
        // next one lands, so the /buffer_frame endpoint works on
        // buffers whose consumers drain frames faster than a peek. No
        // copies; costs one occupied frame slot, along with the metadata
        // object that frame holds.
        if (config.get_default<bool>(location, "peek_hold", false))
            static_cast<Buffer*>(buf)->enable_peek_hold();

    } else if (type_name == "ring") {
        size_t ringbuf_size = config.get<size_t>(location, "ring_buffer_size");
        INFO_NON_OO("Creating {:s}Buffer named {:s} with ring buffer size of {:d} and "
                    "metadata pool {:s} on numa_node {:d}",
                    type_name, name, ringbuf_size, metadataPool_name, numa_node);
        buf = new RingBuffer(ringbuf_size, pool, name, type_name);

        // A ring may declare its frame descriptor like an `ndarray` buffer
        if (config.exists(location, "value_type"))
            buf->ensure_frame_desc(GenericNDArray::from_config(config, location));

        // Ring buffers are not peekable yet, so peek_hold would otherwise be
        // read by nothing and leave the buffer quietly unpeekable.
        if (config.get_default<bool>(location, "peek_hold", false))
            WARN_NON_OO("peek_hold is set on ring buffer {:s} and has no effect: ring buffers "
                        "have no /buffer_frame endpoint to hold a frame for",
                        name);

    } else {
        // Unknown buffer type
        FATAL_ERROR_NON_OO("No buffer type named {:s} or buffer size is 0", type_name);
    }

    buf->set_log_level(s_log_level);
    return buf;
}

} // namespace kotekan
