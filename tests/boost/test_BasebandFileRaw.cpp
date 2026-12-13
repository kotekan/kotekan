#define BOOST_TEST_MODULE "test_BasebandFileRaw"

#include "BasebandFileRaw.hpp"       // for BasebandFileRaw
#include "BasebandFrameView.hpp"     // for BasebandFrameView
#include "BasebandMetadata.hpp"      // for BasebandMetadata
#include "Config.hpp"                // for Config
#include "buffer.hpp"                // for Buffer
#include "kotekanLogging.hpp"        // for log_event_hook, log_event_handler
#include "kotekanLoggingFixture.hpp" // for kotekan_logging_fixture
#include "metadataFactory.hpp"       // for metadataFactory

#include "json.hpp" // for json

#include <boost/test/included/unit_test.hpp> // for BOOST_CHECK_EQUAL, BOOST_REQUIRE
#include <cstdio>                            // for remove
#include <fstream>                           // for ifstream, ofstream
#include <iterator>                          // for istreambuf_iterator
#include <map>                               // for map
#include <memory>                            // for shared_ptr, unique_ptr, static_pointer_cast
#include <signal.h>                          // for signal, SIGXFSZ, SIG_IGN, SIG_DFL
#include <stddef.h>                          // for size_t
#include <stdint.h>                          // for uint8_t
#include <string>                            // for string, to_string
#include <sys/resource.h> // for rlimit, rlim_t, getrlimit, setrlimit, RLIMIT_FSIZE
#include <sys/stat.h>     // for stat
#include <unistd.h>       // for getpid
#include <vector>         // for vector

using kotekan::Config;
using kotekan::metadataFactory;
using json = nlohmann::json;

BOOST_GLOBAL_FIXTURE(kotekan_logging_fixture);

static const size_t metadata_size = BasebandMetadata().get_serialized_size();

// Two frames to a write, so that the file is written in groups and on close
static const int small_frame_bytes = BasebandFileRaw::write_bytes / 2 - 200;
// A frame that is written by itself
static const int large_frame_bytes = BasebandFileRaw::write_bytes;

static uint8_t sample(int frame, int i) {
    return uint8_t(7 * frame + 3 * i + 1);
}

// A buffer of `num_frames` full frames of `frame_bytes`
struct Frames {
    Frames(int frame_bytes, int num_frames) : frame_bytes(frame_bytes) {
        json cfg;
        cfg["baseband_pool"] = {{"kotekan_metadata_pool", "BasebandMetadata"},
                                {"num_metadata_objects", 16}};
        config.update_config(cfg);
        metadataFactory mfac(config);
        pools = mfac.build_pools();
        buf = std::make_unique<Buffer>(8, frame_bytes, pools["baseband_pool"], "dump", "standard",
                                       0, false, false, std::vector<int>{}, true);
        buf->register_producer("test");
        // A buffer without a consumer drops its frames
        buf->register_consumer("test");
        for (int frame = 0; frame < num_frames; ++frame) {
            uint8_t* data = buf->wait_for_empty_frame("test", frame);
            BOOST_REQUIRE(data != nullptr);
            for (int i = 0; i < frame_bytes; ++i)
                data[i] = sample(frame, i);
            buf->allocate_new_metadata_object(frame);
            auto meta = std::static_pointer_cast<BasebandMetadata>(buf->get_metadata(frame));
            meta->event_id = 42;
            meta->freq_id = 2048;
            meta->frame_fpga_seq = 1000 * frame;
            meta->valid_to = frame_bytes / 4;
            meta->num_elements = 4;
            buf->mark_frame_full("test", frame);
        }
    }

    // The bytes of a frame in the file
    size_t frame_size() const {
        return metadata_size + frame_bytes;
    }

    // The file is the frames in the order written, each its metadata and then its data
    void check_file(const std::string& name, int num_frames) const {
        std::ifstream file(name + ".data", std::ios::binary);
        BOOST_REQUIRE(file.good());
        const std::vector<char> bytes{std::istreambuf_iterator<char>(file),
                                      std::istreambuf_iterator<char>()};
        BOOST_REQUIRE_EQUAL(bytes.size(), num_frames * frame_size());
        for (int frame = 0; frame < num_frames; ++frame) {
            const char* at = bytes.data() + frame * frame_size();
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

    const int frame_bytes;
    Config config;
    std::map<std::string, std::shared_ptr<metadataPool>> pools;
    std::unique_ptr<Buffer> buf;
};

// While one exists, an error is logged and not thrown by the fixture
struct expect_errors {
    kotekan::log_event_handler hook = kotekan::log_event_hook.exchange(nullptr);
    ~expect_errors() {
        kotekan::log_event_hook.store(hook);
    }
};

static const std::string test_dir = "/tmp/";

// The name of a test's file, without its extension
static std::string test_file(const std::string& test) {
    return "test_BasebandFileRaw_" + test + "_" + std::to_string(getpid());
}

static std::string lock_file(const std::string& file) {
    return test_dir + "." + file + ".lock";
}

static bool exists(const std::string& path) {
    struct stat st;
    return stat(path.c_str(), &st) == 0;
}

static size_t file_bytes(const std::string& name) {
    struct stat st;
    BOOST_REQUIRE_EQUAL(stat((name + ".data").c_str(), &st), 0);
    return st.st_size;
}

BOOST_AUTO_TEST_CASE(test_write_in_groups_and_append) {
    Frames frames(small_frame_bytes, 5);
    const size_t frame_size = frames.frame_size();
    BOOST_REQUIRE(2 * frame_size <= BasebandFileRaw::write_bytes);
    BOOST_REQUIRE(3 * frame_size > BasebandFileRaw::write_bytes);

    const std::string file_name = test_file("groups");
    const std::string name = test_dir + file_name;
    std::remove((name + ".data").c_str());
    {
        BasebandFileRaw file(name, frame_size);
        BOOST_CHECK(exists(lock_file(file_name)));
        // A group goes to the file when it is full
        const size_t in_file[] = {0, 2, 2};
        for (int frame = 0; frame < 3; ++frame) {
            BOOST_CHECK_EQUAL(file.write_frame({frames.buf.get(), frame}), 1);
            BOOST_CHECK_EQUAL(file_bytes(name), in_file[frame] * frame_size);
        }
        // and the rest when the file is closed
        BOOST_CHECK(file.close());
        BOOST_CHECK(!exists(lock_file(file_name)));
        frames.check_file(name, 3);
    }
    frames.check_file(name, 3);

    // A file that exists is appended to, also when the destructor closes it
    {
        BasebandFileRaw file(name, frame_size);
        for (int frame = 3; frame < 5; ++frame)
            BOOST_CHECK_EQUAL(file.write_frame({frames.buf.get(), frame}), 1);
    }
    BOOST_CHECK(!exists(lock_file(file_name)));
    frames.check_file(name, 5);
    std::remove((name + ".data").c_str());
}

BOOST_AUTO_TEST_CASE(test_large_frames_are_written_one_by_one) {
    Frames frames(large_frame_bytes, 3);
    const std::string name = test_dir + test_file("large");
    std::remove((name + ".data").c_str());
    {
        BasebandFileRaw file(name, frames.frame_size());
        for (int frame = 0; frame < 3; ++frame) {
            BOOST_CHECK_EQUAL(file.write_frame({frames.buf.get(), frame}), 1);
            BOOST_CHECK_EQUAL(file_bytes(name), (frame + 1) * frames.frame_size());
        }
    }
    frames.check_file(name, 3);
    std::remove((name + ".data").c_str());
}

BOOST_AUTO_TEST_CASE(test_corrupt_file_is_left_alone) {
    Frames frames(small_frame_bytes, 2);
    const std::string file_name = test_file("corrupt");
    const std::string name = test_dir + file_name;
    // Not a whole number of frames
    std::ofstream(name + ".data", std::ios::binary | std::ios::trunc) << "x";
    {
        expect_errors expected;
        BasebandFileRaw file(name, frames.frame_size());
        for (int frame = 0; frame < 2; ++frame)
            BOOST_CHECK_EQUAL(file.write_frame({frames.buf.get(), frame}), -1);
        // Nothing failed, but the frames are not in the file
        BOOST_CHECK(file.close());
    }
    BOOST_CHECK_EQUAL(file_bytes(name), 1u);
    BOOST_CHECK(exists(lock_file(file_name)));
    std::remove((name + ".data").c_str());
    std::remove(lock_file(file_name).c_str());
}

// While one exists, a file of this process cannot grow past `bytes`: a write past that fails
struct file_size_limit {
    file_size_limit(rlim_t bytes) {
        BOOST_REQUIRE_EQUAL(getrlimit(RLIMIT_FSIZE, &old_limit), 0);
        struct rlimit limit = old_limit;
        limit.rlim_cur = bytes;
        BOOST_REQUIRE_EQUAL(setrlimit(RLIMIT_FSIZE, &limit), 0);
        // fail the write with EFBIG, not the process with SIGXFSZ
        old_handler = signal(SIGXFSZ, SIG_IGN);
    }
    ~file_size_limit() {
        setrlimit(RLIMIT_FSIZE, &old_limit);
        signal(SIGXFSZ, old_handler);
    }
    struct rlimit old_limit;
    void (*old_handler)(int);
};

BOOST_AUTO_TEST_CASE(test_failed_close_keeps_the_lock_file) {
    Frames frames(small_frame_bytes, 1);
    const std::string file_name = test_file("failed");
    const std::string name = test_dir + file_name;
    std::remove((name + ".data").c_str());
    {
        BasebandFileRaw file(name, frames.frame_size());
        BOOST_CHECK_EQUAL(file.write_frame({frames.buf.get(), 0}), 1);
        expect_errors expected;
        // The frame is written on close, and that write fails
        file_size_limit limit(100);
        BOOST_CHECK(!file.close());
    }
    BOOST_CHECK(exists(lock_file(file_name)));
    std::remove((name + ".data").c_str());
    std::remove(lock_file(file_name).c_str());
}

BOOST_AUTO_TEST_CASE(test_failed_write_of_a_large_frame_keeps_the_lock_file) {
    Frames frames(large_frame_bytes, 1);
    const std::string file_name = test_file("failed_large");
    const std::string name = test_dir + file_name;
    std::remove((name + ".data").c_str());
    {
        BasebandFileRaw file(name, frames.frame_size());
        expect_errors expected;
        {
            file_size_limit limit(100);
            BOOST_CHECK_EQUAL(file.write_frame({frames.buf.get(), 0}), 0);
        }
        BOOST_CHECK(!file.close());
    }
    BOOST_CHECK(exists(lock_file(file_name)));
    std::remove((name + ".data").c_str());
    std::remove(lock_file(file_name).c_str());
}
