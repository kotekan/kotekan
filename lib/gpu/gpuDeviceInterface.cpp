#include "gpuDeviceInterface.hpp"

#include "NDArray.hpp"         // for GenericNDArray
#include "gpuMemoryClaims.hpp" // for classify_gpu_memory_claim, gpuClaimResult

#include "fmt.hpp"  // for compile_string_to_view, format, format_string
#include "json.hpp" // for json

#include <assert.h>   // for assert
#include <exception>  // for exception
#include <functional> // for bind, _1
#include <stdexcept>  // for runtime_error
#include <thread>     // for this_thread::get_id
#include <utility>    // for pair

using kotekan::Config;
using kotekan::connectionInstance;
using kotekan::restServer;

gpuDeviceInterface::gpuDeviceInterface(Config& config, const std::string& unique_name,
                                       int32_t gpu_id) :
    config(config), unique_name(unique_name), gpu_id(gpu_id),
    memory_endpoint(fmt::format(fmt("/gpu_memory/gpu_{:d}"), gpu_id)) {
    restServer::instance().register_get_callback(
        memory_endpoint,
        std::bind(&gpuDeviceInterface::memory_callback, this, std::placeholders::_1));
}

gpuDeviceInterface::~gpuDeviceInterface() {
    restServer::instance().remove_get_callback(memory_endpoint);
}

void gpuDeviceInterface::memory_callback(connectionInstance& conn) {
    // Copy the blocks so that serializing the metadata does not hold gpu_memory_mutex.
    std::map<std::string, gpuMemoryBlock> blocks;
    {
        std::lock_guard<std::recursive_mutex> lock(gpu_memory_mutex);
        blocks = gpu_memory;
    }

    nlohmann::json reply = nlohmann::json::object();
    for (auto& [name, block] : blocks) {
        nlohmann::json metadata = nlohmann::json::array();
        for (auto& mc : block.metadata_pointers)
            metadata.push_back(mc ? mc->to_json() : nlohmann::json());
        const std::shared_ptr<const kotekan::FrameDesc> desc = get_gpu_memory_desc(name);
        reply[name] = {{"len", block.len},
                       {"depth", block.gpu_pointers.size()},
                       {"view_source", block.view_source},
                       {"frame_desc", desc ? desc->to_json() : nlohmann::json()},
                       {"metadata", metadata}};
    }
    conn.send_json_reply(reply);
}

std::optional<gpuMemoryInfo> gpuDeviceInterface::get_gpu_memory_info(const std::string& name) {
    std::lock_guard<std::recursive_mutex> lock(gpu_memory_mutex);
    auto it = gpu_memory.find(name);
    if (it == gpu_memory.end())
        return std::nullopt;
    return gpuMemoryInfo{it->second.len, it->second.gpu_pointers.size()};
}

void gpuDeviceInterface::ensure_gpu_memory_desc(const std::string& name,
                                                std::shared_ptr<const kotekan::FrameDesc> desc) {
    std::lock_guard<std::recursive_mutex> lock(gpu_memory_mutex);
    std::shared_ptr<const kotekan::FrameDesc>& cur = gpu_memory_desc[name];
    if (!cur) {
        cur = std::move(desc);
        return;
    }
    auto cur_array = std::dynamic_pointer_cast<const kotekan::GenericNDArray>(cur);
    auto new_array = std::dynamic_pointer_cast<const kotekan::GenericNDArray>(desc);
    if (cur_array && new_array) {
        try {
            if (auto merged = kotekan::GenericNDArray::reconcile(*cur_array, *new_array))
                cur = std::move(merged);
        } catch (const std::exception& e) {
            FATAL_ERROR("GPU[{:d}] memory {:s}: frame description mismatch (existing vs new): "
                        "{:s}",
                        gpu_id, name, e.what());
        }
        return;
    }
    if (*cur != *desc)
        FATAL_ERROR("GPU[{:d}] memory {:s}: frame description mismatch (existing vs new): {:s}",
                    gpu_id, name, cur->describe_mismatch(*desc));
}

std::shared_ptr<const kotekan::FrameDesc>
gpuDeviceInterface::get_gpu_memory_desc(const std::string& name) {
    std::lock_guard<std::recursive_mutex> lock(gpu_memory_mutex);
    auto it = gpu_memory_desc.find(name);
    return it == gpu_memory_desc.end() ? nullptr : it->second;
}

void gpuDeviceInterface::cleanup_memory() {
    std::lock_guard<std::recursive_mutex> lock(gpu_memory_mutex);
    for (auto it = gpu_memory.begin(); it != gpu_memory.end(); it++) {
        for (void* mem : it->second.gpu_pointers_to_free) {
            if (mem)
                free_gpu_memory(mem);
        }
    }
}

void gpuDeviceInterface::begin_memory_owner(const std::string& owner) {
    std::lock_guard<std::recursive_mutex> lock(gpu_memory_mutex);
    if (!_constructing_owner.empty())
        FATAL_ERROR("GPU[{:d}]: {:s} began constructing while {:s} still was; stages are built "
                    "one at a time, so this is a bug in the caller, not the config",
                    gpu_id, owner, _constructing_owner);
    _constructing_owner = owner;
}

void gpuDeviceInterface::end_memory_owner() {
    std::lock_guard<std::recursive_mutex> lock(gpu_memory_mutex);
    _constructing_owner.clear();
}

void gpuDeviceInterface::claim_memory_owner_thread(const std::string& owner) {
    std::lock_guard<std::recursive_mutex> lock(gpu_memory_mutex);
    _thread_owner[std::this_thread::get_id()] = owner;
}

void gpuDeviceInterface::register_gpu_memory_name(const std::string& name) {
    check_memory_claim(name);
}

void gpuDeviceInterface::declare_shared_gpu_memory(const std::string& name,
                                                   const std::string& handshake) {
    std::lock_guard<std::recursive_mutex> lock(gpu_memory_mutex);
    const std::string& owner = current_memory_owner();
    if (owner.empty())
        FATAL_ERROR("GPU[{:d}] memory: \"{:s}\" was declared shared outside any stage; a share "
                    "belongs to the stage that declares it",
                    gpu_id, name);
    auto& mine = _shared_declared[name];
    const auto prior = mine.find(owner);
    if (prior != mine.end() && prior->second != handshake)
        FATAL_ERROR("GPU[{:d}] memory: {:s} declared \"{:s}\" shared through {:s} and again "
                    "through {:s}; one region cannot be ordered by two different things",
                    gpu_id, owner, name, prior->second, handshake);
    mine[owner] = handshake;
}

const std::string& gpuDeviceInterface::current_memory_owner() const {
    // Caller holds gpu_memory_mutex. A registered enqueuing thread wins over the construction
    // scope; in practice the two are never live at once (stages are all built before any runs).
    const auto thread = _thread_owner.find(std::this_thread::get_id());
    if (thread != _thread_owner.end())
        return thread->second;
    return _constructing_owner;
}

void gpuDeviceInterface::check_memory_claim(const std::string& name) {
    std::lock_guard<std::recursive_mutex> lock(gpu_memory_mutex);
    const std::string& owner = current_memory_owner();
    if (owner.empty())
        return; // no stage to attribute to (a REST callback outside construction); nothing to check
    const auto existing = _memory_owner.find(name);
    if (existing == _memory_owner.end()) {
        _memory_owner[name] = owner;
        return;
    }
    const std::string* have = &existing->second;
    const std::string* have_hs = nullptr;
    const std::string* want_hs = nullptr;
    const auto decl = _shared_declared.find(name);
    if (decl != _shared_declared.end()) {
        const auto h = decl->second.find(*have);
        const auto w = decl->second.find(owner);
        have_hs = (h == decl->second.end()) ? nullptr : &h->second;
        want_hs = (w == decl->second.end()) ? nullptr : &w->second;
    }
    switch (classify_gpu_memory_claim(have, owner, have_hs, want_hs)) {
        case gpuClaimResult::first_claim:
        case gpuClaimResult::same_owner:
        case gpuClaimResult::shared:
            return;
        case gpuClaimResult::conflict:
            if (have_hs && want_hs)
                FATAL_ERROR("GPU[{:d}] memory: \"{:s}\" is used by both {:s} and {:s}, declared "
                            "shared through different rings ({:s} vs {:s}): two ring buffers "
                            "were given one backing store.",
                            gpu_id, name, *have, owner, *have_hs, *want_hs);
            FATAL_ERROR("GPU[{:d}] memory: \"{:s}\" is used by both {:s} and {:s}{:s}. A named "
                        "region belongs to one stage; GPU memory crosses between stages only "
                        "through a GPU ring buffer, which declares the share itself. Give one "
                        "of them its own name, or pass the data through a ring buffer.",
                        gpu_id, name, *have, owner,
                        have_hs   ? fmt::format(" (only {:s} declared it)", *have)
                        : want_hs ? fmt::format(" (only {:s} declared it)", owner)
                                  : "");
    }
}

void* gpuDeviceInterface::get_gpu_memory(const std::string& name, const size_t len) {
    std::lock_guard<std::recursive_mutex> lock(gpu_memory_mutex);

    // Check if the memory isn't yet allocated
    if (gpu_memory.count(name) == 0) {
        void* ptr = alloc_gpu_memory(len);
        INFO("Allocating GPU[{:d}] memory: {:s}, len: {:d}, ptr: {:p}", gpu_id, name, len, ptr);
        gpu_memory[name].len = len;
        gpu_memory[name].view_source = "";
        gpu_memory[name].gpu_pointers.push_back(ptr);
        gpu_memory[name].gpu_pointers_to_free.push_back(ptr);
        gpu_memory[name].metadata_pointers.push_back(nullptr);
    }
    // The size must match what has already been allocated.
    if (len != gpu_memory[name].len)
        FATAL_ERROR("GPU[{:d}] memory: {:s}, requested len: {:d}, have len: {:d}", gpu_id, name,
                    len, gpu_memory[name].len);
    // Another user allocated this name as an array; returning frame 0 would
    // silently alias whatever its instance 0 reads.
    if (gpu_memory[name].gpu_pointers.size() != 1)
        FATAL_ERROR("GPU[{:d}] memory: {:s}, implicitly requested 1 frame, have {:d}", gpu_id, name,
                    gpu_memory[name].gpu_pointers.size());

    // A region a second stage takes without declaring the share is a data race waiting for
    // its streams to diverge; refuse it by name. See gpuMemoryClaims.hpp.
    check_memory_claim(name);

    // Return the requested memory.
    return gpu_memory[name].gpu_pointers[0];
}

void* gpuDeviceInterface::get_gpu_memory_array(const std::string& name, const uint32_t index_,
                                               const uint32_t buffer_depth, const size_t len) {
    uint32_t index = index_ % buffer_depth;

    std::lock_guard<std::recursive_mutex> lock(gpu_memory_mutex);
    // Check if the memory isn't yet allocated
    if (gpu_memory.count(name) == 0) {
        // Allocate arrays contiguously so that they can be used as ring buffer
        void* base_ptr = alloc_gpu_memory(buffer_depth * len);
        gpu_memory[name].gpu_pointers_to_free.push_back(base_ptr);
        for (uint32_t i = 0; i < buffer_depth; ++i) {
            void* ptr = (unsigned char*)base_ptr + i * len;
            INFO("Allocating GPU[{:d}] memory: {:s}, len: {:d}, ptr: {:p}", gpu_id, name, len, ptr);
            gpu_memory[name].len = len;
            gpu_memory[name].view_source = "";
            gpu_memory[name].gpu_pointers.push_back(ptr);
            gpu_memory[name].metadata_pointers.push_back(nullptr);
        }
    }
    // The size must match what has already been allocated.
    if (len != gpu_memory[name].len)
        FATAL_ERROR("get_gpu_memory_array failed: requested name \"{:s}\" size {:d} index {:d}, "
                    "but existing memory is size {:d}",
                    name, len, index, gpu_memory[name].len);
    // Make sure we aren't asking for an index past the end of the array. This
    // also catches another user having allocated the name as a single frame.
    if (index >= gpu_memory[name].gpu_pointers.size())
        FATAL_ERROR("get_gpu_memory_array failed: requested name \"{:s}\" index {:d}, but only "
                    "{:d} frame(s) are allocated",
                    name, index, gpu_memory[name].gpu_pointers.size());
    // Return the requested memory.
    check_memory_claim(name); // same rule as get_gpu_memory; see gpuMemoryClaims.hpp
    return gpu_memory[name].gpu_pointers[index];
}

void* gpuDeviceInterface::create_gpu_memory_view(const std::string& source_name,
                                                 const size_t source_len,
                                                 const std::string& dest_name, const size_t offset,
                                                 const size_t dest_len) {
    check_memory_claim(dest_name);   // a view is a second name for the source, so both
    check_memory_claim(source_name); // belong to the stage that makes it
    std::lock_guard<std::recursive_mutex> lock(gpu_memory_mutex);
    // Ensure that the view doesn't already exist
    if (gpu_memory.count(dest_name) > 0)
        throw std::runtime_error(
            fmt::format("Tried to create_gpu_memory_view {:s} that already exists.", dest_name));
    // Get source
    void* source = get_gpu_memory(source_name, source_len);

    // Create dest entry
    INFO("Creating GPU memory view {:s} with length {:d}, view on {:s} + offset {:d}", dest_name,
         dest_len, source_name, offset);
    assert(offset + dest_len < source_len);
    gpu_memory[dest_name].len = dest_len;
    gpu_memory[dest_name].view_source = source_name;
    void* dest = (void*)((unsigned char*)source + offset);
    gpu_memory[dest_name].gpu_pointers.push_back(dest);
    gpu_memory[dest_name].gpu_pointers_to_free.push_back(nullptr);
    return dest;
}

void gpuDeviceInterface::create_gpu_memory_array_view(const std::string& source_name,
                                                      const size_t source_len,
                                                      const std::string& dest_name,
                                                      const size_t offset, const size_t dest_len,
                                                      const uint32_t buffer_depth) {
    check_memory_claim(dest_name);   // a view is a second name for the source, so both
    check_memory_claim(source_name); // belong to the stage that makes it
    std::lock_guard<std::recursive_mutex> lock(gpu_memory_mutex);
    INFO("Creating GPU memory array view {:s} with length {:d}, view on {:s} + offset {:d}",
         dest_name, dest_len, source_name, offset);
    // Ensure that the view doesn't already exist
    if (gpu_memory.count(dest_name) > 0)
        throw std::runtime_error(fmt::format(
            "Tried to create_gpu_memory_array_view {:s} that already exists.", dest_name));
    assert(offset + dest_len <= source_len);

    for (uint32_t i = 0; i < buffer_depth; ++i) {
        // Get source
        void* source = get_gpu_memory_array(source_name, i, buffer_depth, source_len);
        // Create dest entry
        gpu_memory[dest_name].len = dest_len;
        gpu_memory[dest_name].view_source = source_name;
        gpu_memory[dest_name].gpu_pointers.push_back((unsigned char*)source + offset);
        gpu_memory[dest_name].gpu_pointers_to_free.push_back(nullptr);
        gpu_memory[dest_name].metadata_pointers.push_back(nullptr);
    }
}

void gpuDeviceInterface::create_gpu_memory_ringbuffer(const std::string& source_name,
                                                      const size_t source_len,
                                                      const std::string& dest_name,
                                                      const size_t offset, const size_t dest_len,
                                                      const uint32_t buffer_depth) {
    std::lock_guard<std::recursive_mutex> lock(gpu_memory_mutex);
    INFO("Creating GPU memory ringbuffer view {:s} with length {:d}, view on {:s} + offset {:d}",
         dest_name, dest_len, source_name, offset);
    // Ensure that the view doesn't already exist
    if (gpu_memory.count(dest_name) > 0)
        throw std::runtime_error(fmt::format(
            "Tried to create_gpu_memory_ringbuffer {:s} that already exists.", dest_name));
    assert(offset + dest_len * buffer_depth <= source_len);

    // Get/create the full buffer ("source")
    void* source = get_gpu_memory(source_name, source_len);

    // Create "dest" entries (views)
    gpu_memory[dest_name].len = dest_len;
    gpu_memory[dest_name].view_source = source_name;
    for (uint32_t i = 0; i < buffer_depth; ++i) {
        gpu_memory[dest_name].gpu_pointers.push_back((unsigned char*)source + offset
                                                     + i * dest_len);
        gpu_memory[dest_name].gpu_pointers_to_free.push_back(nullptr);
        gpu_memory[dest_name].metadata_pointers.push_back(nullptr);
    }
}

std::shared_ptr<metadataObject>
gpuDeviceInterface::get_gpu_memory_array_metadata(const std::string& name, const uint32_t index_) {
    std::lock_guard<std::recursive_mutex> lock(gpu_memory_mutex);
    // Memory array must be allocated already
    if (gpu_memory.count(name) == 0) {
        FATAL_ERROR("get_gpu_memory_array_metadata for name \"{:s}\": does not exist yet.", name);
    }
    // mod the index by the array size (buffer depth)
    uint32_t depth = gpu_memory[name].metadata_pointers.size();
    if (depth == 0) {
        FATAL_ERROR("get_gpu_memory_array_metadata for name \"{:s}\": depth is zero.", name);
    }
    assert(depth > 0);
    uint32_t index = index_ % depth;
    // If view, recurse
    if (is_view_of_same_size(name))
        return get_gpu_memory_array_metadata(gpu_memory[name].view_source, index);
    // Return the requested memory (may be NULL)
    std::shared_ptr<metadataObject> mem = gpu_memory[name].metadata_pointers[index];
    return mem;
}

std::shared_ptr<metadataObject>
gpuDeviceInterface::create_gpu_memory_array_metadata(const std::string& name, const uint32_t index_,
                                                     std::weak_ptr<metadataPool> pool) {
    std::lock_guard<std::recursive_mutex> lock(gpu_memory_mutex);
    // Memory array must be allocated already
    if (gpu_memory.count(name) == 0) {
        FATAL_ERROR("create_gpu_memory_array_metadata for name \"{:s}\": does not exist yet.",
                    name);
    }
    // mod the index by the array size (buffer depth)
    uint32_t depth = gpu_memory[name].metadata_pointers.size();
    uint32_t index = index_ % depth;
    // If view, recurse
    if (is_view_of_same_size(name))
        return create_gpu_memory_array_metadata(gpu_memory[name].view_source, index, pool);
    // Allocate new metadata obj
    std::shared_ptr<metadataPool> realpool = pool.lock();
    if (!realpool)
        FATAL_ERROR("create_gpu_memory_array_metadata for name \"{:s}\": metadata pool is null.",
                    name);
    std::shared_ptr<metadataObject> mc = realpool->request_metadata_object();
    assert(mc);
    // Plug it in!
    gpu_memory[name].metadata_pointers[index] = mc;
    return mc;
}

bool gpuDeviceInterface::is_view_of_same_size(const std::string& name) {
    return gpu_memory[name].view_source.size()
           && (gpu_memory[gpu_memory[name].view_source].metadata_pointers.size()
               == gpu_memory[name].metadata_pointers.size());
}

void gpuDeviceInterface::claim_gpu_memory_array_metadata(const std::string& name,
                                                         const uint32_t index_,
                                                         std::shared_ptr<metadataObject> mc) {
    std::lock_guard<std::recursive_mutex> lock(gpu_memory_mutex);
    // Memory array must be allocated already
    if (gpu_memory.count(name) == 0) {
        FATAL_ERROR("claim_gpu_memory_array_metadata for name \"{:s}\": does not exist yet.", name);
    }
    // mod the index by the array size (buffer depth)
    uint32_t depth = gpu_memory[name].metadata_pointers.size();
    uint32_t index = index_ % depth;
    // If view of an array of the same size, recurse
    // (in "ringbuffer" views, the source is a singleton)
    if (is_view_of_same_size(name))
        return claim_gpu_memory_array_metadata(gpu_memory[name].view_source, index, mc);
    gpu_memory[name].metadata_pointers[index] = mc;
}
