// A file of record stream frames through the sums of GnssRecSum (gnssRecSum.hpp), for tests and for
// recorded data.
//
//   gnss_rec_sum_file CONFIG.json FRAMES
//
// CONFIG.json is the stage's block without in_buf. FRAMES holds stream frames back to back, each
// StreamHeader::bytes long, in the order they arrived. The clock is the UTC of the end of the frame
// just read, so the files are cut by the data's time. The last line printed is the state as JSON.

#include "gnssRecStream.hpp" // for frame_length, StreamHeader
#include "gnssRecSum.hpp"    // for RecSum, SumConfig, RECORD_SAMPLES

#include "json.hpp" // for json

#include <cmath>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: gnss_rec_sum_file CONFIG.json FRAMES\n";
        return 2;
    }
    try {
        std::ifstream config(argv[1]), frames(argv[2], std::ios::binary);
        if (!config || !frames)
            throw std::runtime_error("cannot open the config or the frames");
        gnss_rec::RecSum sum(gnss_rec::SumConfig::read(nlohmann::json::parse(config)), "file",
                             [](bool warning, const std::string& what) {
                                 std::cerr << (warning ? "WARN " : "INFO ") << what << "\n";
                             });
        std::vector<uint8_t> f;
        double clock = 0;
        gnss_rec::StreamHeader h;
        while (frames.read((char*)&h, sizeof(h))) {
            if (h.magic != gnss_rec::STREAM_MAGIC || h.bytes < sizeof(h))
                throw std::runtime_error("no frame at byte "
                                         + std::to_string((long long)frames.tellg() - sizeof(h)));
            f.resize(h.bytes);
            std::copy_n((const uint8_t*)&h, sizeof(h), f.begin());
            if (!frames.read((char*)f.data() + sizeof(h), (long)(h.bytes - sizeof(h))))
                throw std::runtime_error("the last frame is cut short");
            const double end =
                h.utc0 + (double)(h.seq0 + h.n_rec * gnss_rec::RECORD_SAMPLES) / h.sample_rate;
            if (std::isfinite(end))
                clock = end;
            sum.frame(f.data(), f.size(), clock);
        }
        sum.stop(clock);
        std::cout << sum.state(clock).dump() << std::endl;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
    return 0;
}
