#include "beamUtil.hpp"

#include "fmt.hpp"  // for fmt
#include "json.hpp" // for nlohmann::json

#include <iostream>
#include <stdexcept> // for invalid_argument

namespace Beams {

std::string format_as(const FRBBeam& b) {
    return fmt::format("FRBBeam(id: {:d}, x_dir_grid: {:f}, y_dir_grid: {:f})", b.id, b.x_dir_grid,
                       b.y_dir_grid);
}

std::string format_as(const FixedBBBeam& b) {
    return fmt::format("FixedBBBeam(id: {:d}, x_dir_grid: {:f}, y_dir_grid: {:f})", b.id,
                       b.x_dir_grid, b.y_dir_grid);
}

std::string format_as(const TrackingBBBeam& b) {
    if (b.fixed)
        return fmt::format("TrackingBBBeam(id: {:d}, az_deg: {:f}, el_deg: {:f}, active: {})", b.id,
                           b.az_deg, b.el_deg, b.active);
    return fmt::format(
        "TrackingBBBeam(id: {:d}, ra_cirs_deg: {:f}, dec_cirs_deg: {:f}, active: {})", b.id,
        b.ra_cirs_deg, b.dec_cirs_deg, b.active);
}


std::ostream& operator<<(std::ostream& os, const FRBBeam& b) {
    os << format_as(b);
    return os;
}

std::ostream& operator<<(std::ostream& os, const FixedBBBeam& b) {
    os << format_as(b);
    return os;
}

std::ostream& operator<<(std::ostream& os, const TrackingBBBeam& b) {
    os << format_as(b);
    return os;
}

void to_json(nlohmann::json& j, const FRBBeam& b) {
    j = {};
    j.emplace("id", b.id);
    j.emplace("x_dir_grid", b.x_dir_grid);
    j.emplace("y_dir_grid", b.y_dir_grid);
}

void to_json(nlohmann::json& j, const FixedBBBeam& b) {
    j = {};
    j.emplace("id", b.id);
    j.emplace("x_dir_grid", b.x_dir_grid);
    j.emplace("y_dir_grid", b.y_dir_grid);
}

void to_json(nlohmann::json& j, const TrackingBBBeam& b) {
    j = {};
    j.emplace("id", b.id);
    if (b.fixed) {
        j.emplace("az_deg", b.az_deg);
        j.emplace("el_deg", b.el_deg);
    } else {
        j.emplace("ra_cirs_deg", b.ra_cirs_deg);
        j.emplace("dec_cirs_deg", b.dec_cirs_deg);
    }
    j.emplace("active", b.active);
}

void from_json(const nlohmann::json& j, FRBBeam& b) {
    b.id = j.at("id");
    b.x_dir_grid = j.at("x_dir_grid");
    b.y_dir_grid = j.at("y_dir_grid");
}

void from_json(const nlohmann::json& j, FixedBBBeam& b) {
    b.id = j.at("id");
    b.x_dir_grid = j.at("x_dir_grid");
    b.y_dir_grid = j.at("y_dir_grid");
}

void from_json(const nlohmann::json& j, TrackingBBBeam& b) {
    b.id = j.at("id");
    b.fixed = j.contains("az_deg") || j.contains("el_deg");
    if (b.fixed) {
        if (j.contains("ra_cirs_deg") || j.contains("dec_cirs_deg"))
            throw std::invalid_argument(
                fmt::format("Beam {:d} has both a fixed pointing and a target", b.id));
        b.az_deg = j.at("az_deg");
        b.el_deg = j.at("el_deg");
        b.ra_cirs_deg = b.dec_cirs_deg = 0;
    } else {
        b.ra_cirs_deg = j.at("ra_cirs_deg");
        b.dec_cirs_deg = j.at("dec_cirs_deg");
        b.az_deg = b.el_deg = 0;
    }
    b.active = j.value("active", true);
}
}
