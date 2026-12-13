#define BOOST_TEST_MODULE "test_BasebandFileRaw"

#include "BasebandFileRaw.hpp"       // for BasebandFileRaw
#include "BasebandFrameView.hpp"     // for BasebandFrameView
#include "BasebandMetadata.hpp"      // for BasebandMetadata
#include "Config.hpp"                // for Config
#include "buffer.hpp"                // for Buffer
#include "kotekanLoggingFixture.hpp" // for kotekan_logging_fixture
#include "metadataFactory.hpp"       // for metadataFactory

#include "json.hpp" // for json

#include <boost/test/included/unit_test.hpp> // for BOOST_CHECK_EQUAL, BOOST_REQUIRE
#include <cstdio>                            // for remove
#include <fstream>                           // for ifstream
#include <iterator>                          // for istreambuf_iterator
#include <memory>                            // for shared_ptr, static_pointer_cast
#include <stdint.h>                          // for uint8_t
#include <string>                            // for string, to_string
#include <unistd.h>                          // for getpid
#include <vector>                            // for vector

using kotekan::Config;
using kotekan::metadataFactory;
using json = nlohmann::json;

BOOST_GLOBAL_FIXTURE(kotekan_logging_fixture);

// Two frames to a write, so that the file is written in groups and on close
static const int frame_bytes = BasebandFileRaw::write_bytes / 2 - 200;

static uint8_t sample(int frame, int i) {
    return uint8_t(7 * frame + 3 * i + 1);
}

static void fill_frame(Buffer& buf, int frame) {
    uint8_t* data = buf.wait_for_empty_frame("test", frame);
    BOOST_REQUIRE(data != nullptr);
    for (int i = 0; i < frame_bytes; ++i)
        data[i] = sample(frame, i);
    buf.allocate_new_metadata_object(frame);
    auto meta = std::static_pointer_cast<BasebandMetadata>(buf.get_metadata(frame));
    meta->event_id = 42;
    meta->freq_id = 2048;
    meta->frame_fpga_seq = 1000 * frame;
    meta->valid_to = frame_bytes / 4;
    meta->num_elements = 4;
    buf.mark_frame_full("test", frame);
}

static std::vector<char> read_file(const std::string& name) {
    std::ifstream file(name, std::ios::binary);
    BOOST_REQUIRE(file.good());
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

// The file is the frames in the order written, each its metadata and then its data
static void check_file(const std::string& name, int num_frames) {
    const size_t metadata_size = BasebandMetadata().get_serialized_size();
    const std::vector<char> bytes = read_file(name + ".data");
    BOOST_REQUIRE_EQUAL(bytes.size(), num_frames * (metadata_size + frame_bytes));
    for (int frame = 0; frame < num_frames; ++frame) {
        const char* at = bytes.data() + frame * (metadata_size + frame_bytes);
        BasebandMetadata meta;
        meta.set_from_bytes(at, metadata_size);
        BOOST_CHECK_EQUAL(meta.event_id, 42u);
        BOOST_CHECK_EQUAL(meta.frame_fpga_seq, 1000 * frame);
        bool data_ok = true;
        for (int i = 0; i < frame_bytes; ++i)
            data_ok &= uint8_t(at[metadata_size + i]) == sample(frame, i);
        BOOST_CHECK_MESSAGE(data_ok, "wrong data in frame " << frame);
    }
}

BOOST_AUTO_TEST_CASE(test_write_and_append) {
    json cfg;
    cfg["baseband_pool"] = {{"kotekan_metadata_pool", "BasebandMetadata"},
                            {"num_metadata_objects", 16}};
    Config config;
    config.update_config(cfg);
    metadataFactory mfac(config);
    auto pools = mfac.build_pools();
    Buffer buf(8, frame_bytes, pools["baseband_pool"], "dump", "standard", 0, false, false,
               std::vector<int>{}, true);
    buf.register_producer("test");
    // A buffer without a consumer drops its frames
    buf.register_consumer("test");
    for (int frame = 0; frame < 5; ++frame)
        fill_frame(buf, frame);

    const std::string name = "/tmp/test_BasebandFileRaw_" + std::to_string(getpid());
    std::remove((name + ".data").c_str());
    const size_t metadata_size = BasebandMetadata().get_serialized_size();
    {
        BasebandFileRaw file(name, metadata_size + frame_bytes);
        for (int frame = 0; frame < 3; ++frame)
            BOOST_CHECK_EQUAL(file.write_frame({&buf, frame}), 1);
    }
    check_file(name, 3);

    // A file that exists is appended to
    {
        BasebandFileRaw file(name, metadata_size + frame_bytes);
        for (int frame = 3; frame < 5; ++frame)
            BOOST_CHECK_EQUAL(file.write_frame({&buf, frame}), 1);
    }
    check_file(name, 5);
    std::remove((name + ".data").c_str());
}
