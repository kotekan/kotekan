/**
 * @file
 * @brief The core kotekan buffer objects for data transfer between stages
 *  - GenericBuffer
 *  - Buffer
 *  - StageInfo (producers/consumers)
 */
#ifndef KOTEKAN_BUFFER_HPP
#define KOTEKAN_BUFFER_HPP

#include "DataType.hpp"       // for type_to_string, DataType
#include "FrameDesc.hpp"      // for FrameDesc
#include "NDArray.hpp"        // for GenericNDArray, NDArray
#include "PipelineGraph.hpp"  // for BufferState
#include "Symbol.hpp"         // for Symbol, operator!=, operator==
#include "kotekanLogging.hpp" // for FATAL_ERROR, ERROR, kotekanLogging
#include "metadata.hpp"       // for metadataObject, metadataPool

#include "fmt.hpp"  // for compile_string_to_view, join, format, format_string, join_...
#include "json.hpp" // for json

#include <algorithm>          // for copy, equal
#include <array>              // for array
#include <condition_variable> // for condition_variable_any
#include <cstddef>            // for size_t, ptrdiff_t
#include <map>                // for map
#include <memory>             // for shared_ptr, __shared_ptr_access, dynamic_pointer_cast, mak...
#include <mutex>              // for recursive_mutex, lock_guard
#include <sched.h>            // for cpu_set_t
#include <stdint.h>           // for uint8_t
#include <string>             // for string, basic_string
#include <utility>            // for move
#include <vector>             // for vector, operator!=

#ifdef MAC_OSX
#include "osxBindCPU.hpp"
#endif

/// The system page size, this might become more dynamic someday
#define PAGESIZE_MEM 4096

/**
 * @struct StageInfo
 * @brief Internal structure for tracking consumer and producer names and status.
 */
class StageInfo {
public:
    StageInfo(const std::string& _name, int _num_frames) :
        name(_name), num_frames(_num_frames), last_frame_acquired(-1), last_frame_released(-1),
        is_done(_num_frames) {}
    // No copies or moves allowed
    StageInfo(StageInfo&&) = delete;
    StageInfo& operator=(StageInfo&&) = delete;
    StageInfo(const StageInfo&) = delete;
    StageInfo& operator=(const StageInfo&) = delete;

    /// The name of the stage (consumer or producer)
    const std::string name;

    /// The number of frames being processed by this object
    int num_frames;

    /// Last frame acquired with a call to wait_for_*
    int last_frame_acquired;

    /// Last frame to be released with a call to mark_frame_*
    int last_frame_released;

    // Is this producer/consumer done with each frame?
    std::vector<bool> is_done;
};

/**
 * @brief Top-level generic (abstract) buffer type.  This has the concept
 * of multiple producers and consumers, metadata, and signals to be
 * used between producers and consumers.
 *
 * Buffers are the central method for passing data between kotekan stages
 * in a pipeline.
 *
 * All the public functions here are thread safe, and if used correctly
 * tested to be deadlock free.
 *
 * There can be more than one producer or consumer attached to each buffer, but
 * each one must register with the buffer separately.
 *
 * Consumers must only read data from frames and not write anything back to them.
 * More than one producer can write to a given frame in a multi-producer setup,
 * but in that case they must coordinate their address space to not overwrite
 * each others' values.  Because of this, multi-producers are somewhat rare.
 * Producers also generally shouldn't read from frames, although there is
 * nothing wrong with doing so, it just normally doesn't make sense to do so.
 *
 * Note that if no consumer is registered for on a buffer, then
 * kotekan will drop the frames and log an INFO statement to notify
 * the user that the data is being dropped.
 */
class GenericBuffer : public kotekan::kotekanLogging {
public:
    /**
     * @brief Common-core buffer class.
     *
     * @param buffer_name Unique name for this buffer based on location in config file
     * @param buffer_type Type name, eg "standard", "hfb", "vis", "N2", "ring"
     * @param num_frames The buffer depth (for subclasses that have that concept)
     * @param pool The metadata pool associated with the buffer
     */
    GenericBuffer(const std::string& buffer_name, const std::string& buffer_type,
                  std::shared_ptr<metadataPool> pool, int num_frames);

    virtual ~GenericBuffer();

    /**
     * @brief Prints a summary the frames and state of the producers and consumers.
     */
    virtual void print_full_status() {}

    /**
     * @brief Prints a picture of this buffer.
     */
    virtual void print_buffer_status() {}

    /**
     * @brief Tells the buffers to stop returning full/empty frames to consumers/producers
     *
     * This function should only be called by the framework, and not by stages.
     * Once called it will cause all @c wait_for_empty_frame() and @c wait_for_full_frame()
     * calls to wake up and return NULL; or NULL on the next time they are called.
     */
    void send_shutdown_signal();

    /**
     * @brief Register a consumer with a given name.
     *
     * In order to use a buffer a consumer must first register its name so that
     * the buffer object can track which consumers have signed off on each frame.
     *
     * Stages register as the pipeline is built, and may unregister while it
     * runs (see @c unregister_consumer()), so once frames are flowing these
     * lists only ever shrink. Code that reads a count and then acts on it,
     * rather than holding the lock across both, relies on that.
     *
     * @param[in] name The name of the consumer.
     */
    virtual void register_consumer(const std::string& name);

    /**
     * @brief Removes the consumer with the given name
     *
     * In some cases it may make sense to stop being a consumer of a given
     * buffer while the pipeline is running.  However this is likely an edge
     * case for most pipelines.  In general it is not expected for stages
     * to unregister when they close.
     *
     * @param name The name of the consumer to unregister
     * @param leave_last Optional, do not unregister if you are the last consumer.
     */
    virtual void unregister_consumer(const std::string& name, bool leave_last = false);

    /**
     * @brief Register a producer with a given name.
     *
     * In order to use a buffer a producer must first register its name so that
     * the buffer object can track which producers have signed off on each frame.
     *
     * @param[in] name The name of the producer.
     */
    virtual void register_producer(const std::string& name);

    /**
     * @brief Get the number of consumers on this buffer
     *
     * @return int The number of consumers on the buffer
     */
    int get_num_consumers();

    /**
     * @brief Get the number of producers for this buffer
     *
     * @return int The number of producers on this buffer
     */
    int get_num_producers();

    /**
     * @brief The names of the consumers registered to this buffer.
     *
     * A copy taken under the buffer lock: a stage may unregister while the
     * pipeline runs, so @c consumers cannot be walked from another thread.
     * The producer names are a separate copy, so a caller reading both sees
     * the two taken a moment apart rather than as one snapshot.
     *
     * @return The registered consumer names, sorted by name.
     */
    std::vector<std::string> get_consumer_names();

    /**
     * @brief The names of the producers registered to this buffer.
     *
     * @return The registered producer names, sorted by name.
     */
    std::vector<std::string> get_producer_names();

    /**
     * @brief Allocates a new metadata object from the associated pool
     *
     * Needs to be called by the first producer in a chain, or by a producer
     * generating a new type of metadata for the next stage.  If the producer is
     * just passing the metadata down stream from the input buffer use @c pass_metadata()
     *
     * The metadata type is based on the pool type associated with the buffer object
     *
     * @param[in] frame_id The frame ID to assign a metadata object
     * to. (Zero for subclasses that have no such concept)
     */
    void allocate_new_metadata_object(int frame_id);

    /**
     * @brief Sets the metadata object for the given frame index, replacing any object already
     * there.
     */
    void set_metadata(int frame_id, std::shared_ptr<metadataObject> meta);

    /**
     * @brief Gets the metadata block for the given frame
     *
     * Returns a shared_ptr to metadataObject which can then be cast as the
     * the metadata type associated with the buffer.
     *
     * @warning Only call this function for a @c frame_id for which you have
     * access via a call to @c wait_for_full_frame() and use this metadata before
     * calling @p mark_frame_empty(), because it could be dereferenced and returned
     * to the metadata pool after that call.
     * If you are adding a new metadata object, please *also* call
     * @c allocate_new_metadata_object() before asking for the metadata object.
     *
     * @param[in] frame_id The frame to return the metadata for.
     * @returns A pointer to the metadata object
     */
    std::shared_ptr<metadataObject> get_metadata(int frame_id);

    /**
     * @brief Transfers metadata from one buffer to another for a given frame.
     *
     * This function is used by threads which are both consumers and producers
     * and need to pass the metadata down the pipeline.
     *
     * It should be called only after acquiring both a full frame to read from
     * and an empty frame to copy into. Using @c wait_for_full_frame and @c wait_for_empty_frame
     *
     * Note it doesn't actually copy the metadata, instead it just copies the pointer
     * and uses reference counting to track which buffers (and frames) have registered
     * access to this metadata object.  The stage releases the metadata implicitly
     * when the @c mark_frame_empty() function is called, which decrements
     * the reference counter. Once it reaches zero, the the metadata is returned to the
     * pool.
     *
     * @param[in] from_ID The frame ID to copy the metadata from
     * @param[in] to_buf The buffer to copy the metadata into
     * @param[in] to_ID The frame ID in the @c to_buf to copy the metadata into
     */
    void pass_metadata(int from_ID, GenericBuffer* to_buf, int to_ID);

    /**
     * @brief Makes a fully deep copy of the metadata from one object to another
     *
     * Unlike pass_metadata this doesn't remove the metadata from the @c from_buf
     * and requires that the @c to_buf has a metadata object to be copied into.
     *
     * @param[in] from_frame_id The frame ID to copy the metadata from
     * @param[in] to_buf The buffer to copy the metadata into
     * @param[in] to_frame_id The frame ID in the @c to_buf to copy the metadata into
     */
    void copy_metadata(int from_frame_id, GenericBuffer* to_buf, int to_frame_id);

    /**
     * @brief Populates a JSON description of this buffer.
     *
     * @param buf_json The JSON object to populate.
     */
    virtual void json_description(nlohmann::json& buf_json);

    /**
     * @brief Returns this buffer's description for the automatic pipeline graphs,
     *        as one plain-text line per entry.
     *
     * The lines are escaped and joined by the graph renderer, so implementations
     * must not add markup of their own.
     */
    virtual std::vector<std::string> dot_label_lines(const kotekan::GraphOptions& options);

    /**
     * @brief How busy this buffer is, for the pipeline graph.
     *
     * Reported by the buffer itself because only it knows what "full" means for
     * the way it stores data.
     */
    virtual kotekan::BufferState dot_buffer_state();

    /**
     * @brief The fraction of this buffer's capacity holding data not yet read,
     *        from 0 to 1, for the pipeline graph. NaN if the buffer cannot say.
     */
    virtual double dot_occupancy();

    /**
     * @brief Requires that a frame descriptor is attached to this buffer
     *        (fatal if not), then ensures it conforms to @p desc.
     *
     * Stages should use this method to rigidly enforce that a frame
     * descriptor is (already) attached to the buffer and conforms to their
     * requirements. This fatals if no descriptor has been attached -- i.e. the
     * buffer was not declared with a described type.
     *
     * Called with no argument it performs only the existence check: the idiom
     * for a stage that then reads the descriptor with @c get_frame_desc<T>() or
     * @c require_frame_desc<T>() and hand-validates the specific fields it
     * depends on. Pass @p desc to additionally cross-check a full expected
     * descriptor, in which case this method reconciles frame descriptors as in
     * @c ensure_frame_desc; any unset (empty) fields are filled in from the
     * other side, and values on both sides must agree; any conflict is fatal.
     *
     * See also @c ensure_frame_desc(). The difference is that `require` fatals on a
     * missing or incompatible descriptor, whereas `ensure` attaches @p desc when
     * none is present. Use `require` when a missing config declaration is an error;
     * use `ensure` when the stage may legitimately originate the descriptor (e.g. a
     * runtime-discovered GPU copy-out writing an undeclared buffer).
     *
     * Thread-safe.
     */
    void require_frame_desc(std::shared_ptr<const kotekan::FrameDesc> desc = nullptr) {
        buffer_lock lock(mutex);
        if (!frames_desc)
            FATAL_ERROR(
                "Buffer {:s} has no frame descriptor to validate against; declare the buffer "
                "with a described buffer type (e.g. `kotekan_buffer: ndarray`) in the config",
                buffer_name);
        if (desc)
            _ensure_frame_desc_locked(std::move(desc));
    }

    /**
     * @brief Ensures the buffer's frame descriptor conforms to @p new_desc:
     *        attaches it if none is present, otherwise reconciles the two.
     *
     * If no descriptor is attached yet, @p new_desc is recorded. Otherwise the
     * existing and given descriptors are reconciled: their structural fields
     * (value_type, extents, and hence byte size) must match, any unset (empty)
     * labels (quantity_name, dimnames) are filled in from the other side, and
     * labels set on both sides must agree -- any conflict is fatal. For
     * non-NDArray descriptors reconciliation is a strict equality check. The
     * reconciled descriptor replaces the stored one.
     *
     * See also @c require_frame_desc(). The difference is that `require` fatals on a
     * missing or incompatible descriptor, whereas `ensure` attaches @p desc when
     * none is present. Use `require` when a missing config declaration is an error;
     * use `ensure` when the stage may legitimately originate the descriptor (e.g. a
     * runtime-discovered GPU copy-out writing an undeclared buffer).
     *
     * Thread-safe.
     */
    void ensure_frame_desc(std::shared_ptr<const kotekan::FrameDesc> new_desc) {
        buffer_lock lock(mutex);
        _ensure_frame_desc_locked(std::move(new_desc));
    }

    /**
     * @brief provides read access to the frame description
     * @return The data structure describing the frame, cast to T. Returns
     *         nullptr if no descriptor is attached or it is not a T.
     */
    template<typename T = kotekan::FrameDesc>
    std::shared_ptr<const T> get_frame_desc() {
        buffer_lock lock(mutex);
        return std::dynamic_pointer_cast<const T>(frames_desc);
    }

    /**
     * @brief Like @c get_frame_desc<T>(), but fatal if the buffer has no
     *        descriptor attached or the attached descriptor is not a @c T.
     *
     * Use this when a stage depends on the buffer having been declared (in the
     * config) with a described type it can read: it guarantees a non-null,
     * correctly typed descriptor, so the caller can then hand-validate whatever
     * specific fields it requires. Prefer it over @c get_frame_desc<T>() at
     * sites that immediately dereference the result, to avoid a null-pointer
     * crash when the buffer was left undeclared or declared with another type.
     *
     * This is the mirror of @c get_frame_desc<T>() (which returns nullptr
     * instead of fataling) and of the non-typed @c require_frame_desc() (which
     * only checks that a descriptor exists). It does not reconcile against an
     * expected descriptor -- the buffer factory already validated byte size and
     * structure against the config when it attached the descriptor.
     *
     * Thread-safe.
     *
     * @return The frame descriptor cast to @c T (never nullptr).
     */
    template<typename T>
    std::shared_ptr<const T> require_frame_desc() {
        buffer_lock lock(mutex);
        if (!frames_desc)
            FATAL_ERROR("Buffer {:s} has no frame descriptor; declare the buffer with a "
                        "described buffer type (e.g. `kotekan_buffer: ndarray`) in the config",
                        buffer_name);
        auto typed = std::dynamic_pointer_cast<const T>(frames_desc);
        if (!typed)
            FATAL_ERROR("Buffer {:s} frame descriptor is not of the type required by a consumer",
                        buffer_name);
        return typed;
    }

    /// The layout of the data, see @c ensure_frame_desc(). For a @c Buffer it
    /// describes one frame; for a @c RingBuffer it describes the whole ring, with
    /// the ring's capacity as the extent of the slowest dimension.
    std::shared_ptr<const kotekan::FrameDesc> frames_desc;

    /// The number of frames kept by this object
    int num_frames;

    /// Should we shut down (stop returning new frames)?
    bool shutdown_signal;

    /// The list of consumer names registered to this buffer
    std::map<std::string, StageInfo> consumers;

    /// Incremented (under @c mutex) whenever an entry is erased from
    /// @c consumers, so that waiters can detect their own unregistration
    /// without re-looking their entry up on every wake.
    uint64_t consumers_epoch = 0;

    /// The list of producer names registered to this buffer
    std::map<std::string, StageInfo> producers;

    /// The name of the buffer for use in debug messages.
    std::string buffer_name;

    /// The type of the buffer for use in writing data.
    std::string buffer_type;

    /// The pool of info objects
    std::shared_ptr<metadataPool> metadata_pool;

    /// Array of buffer info objects, for tracking information about each buffer.
    std::vector<std::shared_ptr<metadataObject>> metadata;

protected:
    typedef std::lock_guard<std::recursive_mutex> buffer_lock;
    /// The main lock for frame state management
    mutable std::recursive_mutex mutex;

    /// The condition variable for calls to @c wait_for_full_buffer
    std::condition_variable_any full_cond;

    /// The condition variable for calls to @c wait_for_empty_buffer
    std::condition_variable_any empty_cond;

    void private_copy_metadata(int dest_frame_id, GenericBuffer* src, int src_frame_id);

private:
    /**
     * @brief Internal: attach @p new_desc, or reconcile it with the existing
     *        descriptor, assuming the buffer @c mutex is already held.
     *
     * Shared, lock-free implementation of @c ensure_frame_desc() and
     * @c require_frame_desc(). If no descriptor is attached, @p new_desc is
     * recorded. Otherwise the two are reconciled: for NDArray descriptors the
     * structural fields must match, unset labels are filled in and set labels
     * validated (see @c kotekan::GenericNDArray::reconcile()), and the stored
     * descriptor is replaced only when labels are completed; any other descriptor
     * is compared for strict equality. A label/structural conflict, or a byte size
     * that disagrees with @c frame_desc_byte_size(), is fatal.
     *
     * It does not take the lock; call @c ensure_frame_desc() or
     * @c require_frame_desc() instead.
     *
     * @param[in] new_desc The descriptor to attach or reconcile against.
     */
    void _ensure_frame_desc_locked(std::shared_ptr<const kotekan::FrameDesc> new_desc) {
        if (new_desc->get_byte_size() != frame_desc_byte_size()) {
            FATAL_ERROR("Buffer {:s} frame description size ({:d}) does not match the buffer "
                        "size ({:d})",
                        buffer_name, new_desc->get_byte_size(), frame_desc_byte_size());
        }
        if (!frames_desc) {
            frames_desc = std::move(new_desc);
            return;
        }
        auto cur = std::dynamic_pointer_cast<const kotekan::GenericNDArray>(frames_desc);
        auto inc = std::dynamic_pointer_cast<const kotekan::GenericNDArray>(new_desc);
        if (cur && inc) {
            try {
                // reconcile() returns a completed descriptor when @p new_desc
                // fills in labels, or nullptr when nothing changes (keep ours).
                if (auto merged = kotekan::GenericNDArray::reconcile(*cur, *inc))
                    frames_desc = std::move(merged);
            } catch (const std::exception& e) {
                FATAL_ERROR("Buffer {:s} frame description mismatch (existing vs new): {:s}",
                            buffer_name, e.what());
            }
            return;
        }
        if (*frames_desc != *new_desc) {
            FATAL_ERROR("Buffer {:s} frame description mismatch (existing vs new): {:s}",
                        buffer_name, frames_desc->describe_mismatch(*new_desc));
        }
    }

    /// The byte size a frame descriptor must have: one frame, or the whole ring.
    virtual std::size_t frame_desc_byte_size() const = 0;
};

/**
 * @brief Kotekan's core multi-producer, multi-consumer ring buffer with metadata.
 *
 * It provides a fixed size RING buffer which can have multiple producers and
 * consumers attached to it.   The idea is that individual stages do not need
 * to worry about how to manage data transfer between them, it is taken care of by
 * this class.  All the public functions here are thread safe, and if used correctly
 * tested to be deadlock free.
 *
 * The terminology here is a "frame" is a block of memory of size @c frame_size
 * and the buffer consists of a ring with @c num_frames independent frames.
 * When a frame is available for producers to add data to, it is considered "empty"
 * When a frame is ready to be read by consumers is it considered "full"
 * Therefore a producer asks for an "empty" frame, and marks it as "full" when done.
 * Likewise a consumer asks for a "full" frame and marks it as "empty" when done.
 *
 * There can be more than one producer or consumer attached to each buffer, but
 * each one must register with the buffer separately.
 *
 * Consumers must only read data from frames and not write anything back to them.
 * More than one producer can write to a given frame in a multi-producer setup,
 * but in that case they must coordinate their address space to not overwrite
 * each others' values.  Because of this, multi-producers are somewhat rare.
 * Producers also generally shouldn't read from frames, although there is
 * nothing wrong with doing so, it just normally doesn't make sense to do so.
 *
 * Unless the function @c zero_frames() is called on the buffer object, the
 * default behaviour is not to zero the memory of the frames between uses.
 * Therefore it is normally up to the producer(s) to ensure all memory
 * values are either given new data, or zeroed.
 *
 * In the config file a buffer is created with a <tt>kotekan_buffer: standard</tt>
 * named block.   The buffer name becomes the path name of that config block.
 *
 * Note that if no consumer is registered for on a buffer, then it will drop
 * the frames and log an INFO statement to notify the user that the data
 * is being dropped (unless @c peek_hold keeps the newest frame).
 *
 * @conf frame_size The size of the individual ring frames in bytes
 * @conf num_frames The buffer depth of size of the ring
 * @conf metadata_pool The name of the metadata pool to associate with the buffer
 * @conf numa_node The NUMA node the frames, and the buffer itself, are allocated on.
 *                 Default: 0
 * @conf use_hugepages Allocate 2MB huge pages for the frames. Default: false
 * @conf mlock_frames Lock the frame pages with mlock Default: true
 * @conf dma_heap Allocate each frame as a dma-buf from /dev/dma_heap/<name> (e.g. "system",
 *                "system-uncached") and mmap it, so a device (a V4L2 capture driver with
 *                @c V4L2_MEMORY_DMABUF, a GPU via dma-buf import) can use the frame memory directly;
 *                @c get_dmabuf_fd() gives the frame's file descriptor. Empty (default): ordinary memory.
 *                Excludes use_hugepages; frames of such a buffer cannot be swapped.
 * @conf peek_hold Keep the newest full frame peekable by deferring its empty
 *                 transition until the next frame is marked full; see
 *                 @c enable_peek_hold(). Requires num_frames >= 2. Default: false
 *
 * See metadata.h for more information on metadata pools
 *
 * @author Andre Renard
 */
class Buffer : public GenericBuffer {
public:
    /**
     * @brief Construct a Buffer
     *
     * @param num_frames - number of "frames" in this ring buffer
     * @param len - length in bytes of each frame
     * @param pool The metadata pool associated with the buffer
     * @param buffer_name: unique name for this buffer, from the config file declaration
     * @param buffer_type: "standard", "vis", "hfb", "N2", "ring"
     * @param numa_node The NUMA domain to mbind the memory into
     * @param use_hugepages Allocate 2MB huge pages for the frames
     * @param mlock_frames Lock the frame pages with mlock
     * @param cpu_affinity The CPU affinity for the zeroing threads
     * @param zero_new_frames Manually zero the frames when they are allocated
     * @param zero_value The byte value to use when zeroing frames (default 0x00)
     * @param dma_heap If not empty, allocate the frames as dma-bufs from /dev/dma_heap/<dma_heap>
     */
    Buffer(int num_frames, size_t len, std::shared_ptr<metadataPool> pool,
           const std::string& buffer_name, const std::string& buffer_type, int numa_node,
           bool use_hugepages, bool mlock_frames, const std::vector<int>& cpu_affinity,
           bool zero_new_frames, uint8_t zero_value = 0x00, const std::string& dma_heap = "");

    /**
     * @brief The dma-buf file descriptor of frame @p frame_id, or -1 if the buffer is not
     *        allocated from a DMA heap (see the @c dma_heap config option). The buffer owns it.
     */
    int get_dmabuf_fd(int frame_id) const {
        return dmabuf_fds.empty() ? -1 : dmabuf_fds[frame_id];
    }
    ~Buffer() override;

    /**
     * @brief Unregisters the named consumer from this buffer.
     * Signals producers if this causes the buffer to become free for
     * writing.
     *
     * @param name unique name of consumer to unregister
     * @param leave_last if true, do not unregister the last consumer.
     */
    void unregister_consumer(const std::string& name, bool leave_last = false) override;

    /**
     * @brief Prints a summary the frames and state of the producers and consumers.
     */
    void print_full_status() override;

    /**
     * @brief Zero all frames after all consumers have marked them as empty
     */
    void zero_frames();

    /**
     * @brief Marks a buffer frame as full.
     *
     * This function is used by a producer to sign off that it will no longer write
     * data to this frame.
     *
     * @param[in] producer_name The name of the producer registered with @c register_producer()
     * @param[in] frame_id The frame ID to be marked as full
     */
    void mark_frame_full(const std::string& producer_name, const int frame_id);

    /**
     * @brief Marks a buffer frame as empty
     *
     * Used by a consumer to sign off that it will no longer read data from this frame.
     *
     * @param[in] consumer_name The name of the consumer registered with @c register_consumer()
     * @param[in] frame_id The frame ID to be marked as empty
     */
    void mark_frame_empty(const std::string& consumer_name, const int frame_id);

    /**
     * @brief Blocks until the frame requested by frame_id is empty.
     *
     * This blocking function will return only when the frame_id request is marked
     * as empty internally, or the function @c send_shutdown_signal() is called, which
     * causes the function to return a @c NULL pointer.
     * Generally a stage should exit and cleanup if NULL is returned.
     *
     * @param[in] producer_name The name of the registered producer requesting the frame_id
     * @param[in] frame_id The id of the frame to wait for.
     * @returns A pointer to the frame, or NULL if the buffer is shutting down.
     * @warning After calling this function for a given producer and frame_id it
     *          should not be called again on that frame_id until after
     *          a call to @c mark_frame_full() with that producer and frame_id
     */
    uint8_t* wait_for_empty_frame(const std::string& producer_name, const int frame_id);

    /**
     * @brief Blocks until the frame requested by frame_id is full.
     *
     * This blocking function will return only when the frame_id request is marked
     * as full internally, or the function @c send_shutdown_signal() is called, which
     * causes the function to return a @c NULL pointer.
     * @c NULL is also returned if @p consumer_name is not (or no longer)
     * registered as a consumer of this buffer, e.g. after the stage called
     * @c unregister_consumer() on itself.
     * Generally a stage should exit and cleanup if NULL is returned.
     *
     * @param[in] consumer_name The name of the registered consumer requesting the frame_id
     * @param[in] frame_id The id of the frame to wait for.
     * @returns A pointer to the frame, or NULL if the buffer is shutting down
     *          or the consumer is not registered.
     * @warning After calling this function for a given consumer and frame_id it
     *          should not be called again on that frame_id until after
     *          a call to @c mark_frame_empty() with that consumer and frame_id
     */
    uint8_t* wait_for_full_frame(const std::string& consumer_name, const int frame_id);

    /**
     * @brief Wait for a full frame on the given buffer up to timeout.
     *
     * This function will timeout after `wait` seconds.
     *
     * @param[in] name Name of the stage.
     * @param[in] ID Frame ID to wait at.
     * @param[in] timeout Exit after this we exceed this *absolute* time.
     *
     * @return Return status:
     *   - `0`: Success! We have a new frame.
     *   - `1`: Failure! We timed out waiting.
     *   - `-1`: Failure! We received the thread exit signal, or the consumer
     *     is not (or no longer) registered on this buffer.
     **/
    int wait_for_full_frame_timeout(const std::string& name, const int ID,
                                    const struct timespec timeout);

    /**
     * @brief Checks if the requested buffer is empty.
     *
     * Returns true if the buffer is empty, and false if the frame is full.
     *
     * @param[in] frame_id The id of the frame to check.
     * @warning This should not be used to gain access to an empty frame, use @c
     * wait_for_empty_frame()
     */
    bool is_frame_empty(const int frame_id);

    /**
     * @brief Returns the number of currently full frames.
     *
     * @returns The number of currently full frames in the buffer
     */
    int get_num_full_frames();

    /**
     * @brief Copies the data and metadata of the most recently filled frame
     *        that is still full, without taking part in the producer/consumer
     *        protocol.
     *
     * Intended for inspection/debugging (e.g. the REST `/buffer_frame`
     * endpoint): the caller does not need to be a registered consumer, and
     * calling this never consumes frames. The copy runs with the buffer
     * unlocked, so producers and consumers on other frames are unaffected.
     * Only the copied frame is held: its empty transition is deferred until
     * the copy finishes, which is what keeps a producer out of it. The frame
     * counts as full (and keeps its metadata object) for that long. The frame
     * copied is the newest full one, which is the last one the producer comes
     * back to, so the hold is only felt if the copy outlasts a lap of the
     * ring -- reachable on a shallow buffer asked for a whole frame, not much
     * else. A producer that gets there waits, except one that sheds load on a
     * full ring (bufferRecv, Valve), which drops the data instead.
     *
     * The copy is best effort, not a consistent snapshot. A frame already
     * being zeroed by @c zero_frames, or handed to another buffer by
     * @c swap_frames() while the copy runs, can be observed part way through
     * the write; peek again for a clean frame.
     *
     * @param[out] data_out Resized to the copy length and filled with the
     *                      leading bytes of the frame; cleared when -1 is
     *                      returned.
     * @param[in] max_len Maximum number of bytes of frame data to copy; the
     *                    copy length is min(max_len, frame_size).
     * @param[out] metadata_out Set to the frame's metadata object, or nullptr
     *                          if the frame has none.
     * @return The frame ID that was copied, or -1 if the buffer currently
     *         contains no full frame.
     */
    int peek_newest_full_frame(std::vector<uint8_t>& data_out, size_t max_len,
                               std::shared_ptr<metadataObject>& metadata_out);

    /**
     * @brief Keeps the newest full frame peekable (the ``peek_hold``
     *        buffer config option).
     *
     * When enabled, the frame most recently marked full never transitions
     * to empty: its empty transition (consumer reset, metadata release,
     * optional zeroing) is deferred until the *next* frame is marked full.
     * The newest frame therefore always stays in the full state -- with
     * its metadata -- so @c peek_newest_full_frame() keeps working on
     * buffers whose consumers otherwise drain frames faster than an
     * observer can peek.
     *
     * This costs no copies and no producer stalls: a producer only
     * returns to a frame after filling every other frame in the ring, and
     * filling any frame releases the previous hold -- so the hold is
     * always long gone by the time its slot is wanted again. The visible
     * costs are one permanently occupied frame slot (an otherwise-idle
     * buffer reports one full frame) and one metadata object kept out of
     * the pool. Data served from a held frame can be arbitrarily old if
     * production has stopped; consult the metadata's timestamps rather
     * than presenting it as live.
     *
     * Shuts kotekan down (@c FATAL_ERROR, which throws @c FatalError) for a
     * single-frame buffer: with ``num_frames == 1`` the producer would
     * deadlock waiting for the held frame whose release requires the
     * producer. Warns, but continues, below @c peek_hold_shallow_frames,
     * where the held slot is a large share of the buffer's depth.
     */
    void enable_peek_hold();

    /**
     * @brief Buffer depth below which @c enable_peek_hold() warns.
     *
     * The hold occupies one frame for the lifetime of the pipeline. On a deep
     * buffer that is a rounding error; at three frames or fewer it is a third
     * or more of the depth the buffer has to absorb jitter with, which is
     * worth saying out loud at startup rather than leaving to be found in a
     * throughput plot.
     */
    static constexpr int peek_hold_shallow_frames = 4;

    /**
     * @brief Swaps the provided frame of memory with the internal frame
     *        given by @c frame_id
     *
     * @warning The frame returned will no longer be controlled by this buffer,
     *          and so must be freeded by the system taking it.  Also the frame
     *          given will be used and freed by the buffer, so the providing system
     *          must not attempt to free it.
     * @warning This function should only be used by single producer stages.
     * @warning The extra frame provided to this function must be allocated with
     *          @c buffer_malloc() and the frame returned by this function must be
     *          freed with @c buffer_free()
     * @warning Take care when using this function!
     *
     * @param frame_id The frame to swap
     * @param external_frame The extra frame to use in place of the existing internal frame.
     * @return The internal frame
     */
    uint8_t* swap_external_frame(int frame_id, uint8_t* external_frame);

    /**
     * @brief Swaps frames between two buffers with identical size for the given frame_ids
     *
     * This function does not swap metadata.  That should be passed with the @c pass_metadata
     * function
     *
     * @warning This function should only be used with a single consumer @c from_buf, and given to a
     *          single producer @c to_buf.
     * @warning The buffer sizes must be identical.
     * @warning Take care with this function!
     *
     * @param from_frame_id The frame ID to move to the @c to_buf
     * @param to_buf The buffer to take the frame from @c from_buf
     * @param to_frame_id The frame to replace with the frame from @c from_buf
     */
    void swap_frames(int from_frame_id, Buffer* to_buf, int to_frame_id);

    /**
     * @brief Swaps a frame or performs a deep copy depending on the number of consumers on the
     *        source buffer.
     *
     * Like @c swap_frames(), but doesn't fail if there is more than one consumer on the source
     * buffer. Does not pass or copy metadata.
     *
     * @param[in] src_frame_id The source frame ID
     * @param[in] dest_buf The destination buffer
     * @param[in] dest_frame_id The destination frame ID
     */
    void safe_swap_frame(int src_frame_id, Buffer* dest_buf, int dest_frame_id);

    /**
     * @brief Returns the last time a frame was marked as full
     * @return A double (with units: seconds) containing the unix time of the last frame arrival
     */
    double get_last_arrival_time();

    /**
     * @brief The measured rate at which frames are arriving in this buffer.
     *
     * A decaying average of the interval between arrivals, so a buffer that has
     * stalled reports the rate falling rather than the rate it once had. This
     * is what the frames are actually doing, as opposed to what the config says
     * they should.
     *
     * @return Frames per second, or 0 before two frames have arrived.
     */
    double get_arrival_rate();

    /// @return The number of frames that have been marked full since startup.
    uint64_t get_frames_arrived();

    /**
     * @brief Prints a picture of the frames which are currently full.
     */
    void print_buffer_status() override;

    void json_description(nlohmann::json& buf_json) override;

    std::vector<std::string> dot_label_lines(const kotekan::GraphOptions& options) override;

    kotekan::BufferState dot_buffer_state() override;

    // don't call this, it's for internal use only
    void _impl_zero_frame(const int ID);

    // protected:
    /// The size of each frame in bytes.
    size_t frame_size;

    /**
     * @brief The padded frame size.
     * Each frame is padded out to a page aligned size,
     * your operation wants to do things paged aligned
     * you can use this size instead, but data shouldn't
     * be placed past the end of frame_size.  This is just for padding.
     */
    size_t aligned_frame_size;

    /// Flag set to indicate if the frames should be zeroed between uses
    bool _zero_frames;

    /// The CPU affinity of the zeroing threads
    cpu_set_t _cpu_set_zero;

    /// The array of frames (the actual data we are carrying)
    std::vector<uint8_t*> frames;

    /**
     * @brief Flag variables to say which frames are full
     * A false at index I means the frame at index I is not full, true means it is full.
     */
    std::vector<bool> is_full;

    /**
     * @brief The index of the frame most recently marked full, or -1 if no
     * frame has been filled yet. Frames fill in ring order, so scanning
     * backwards from here finds the newest still-full frame; used by
     * @c peek_newest_full_frame().
     */
    int last_frame_filled = -1;

    /// True once enable_peek_hold() has enabled newest-frame holding.
    bool peek_hold_enabled = false;

    /**
     * @brief The frame whose empty transition is deferred by peek_hold,
     * or -1 if none. Set when the newest full frame would otherwise go
     * empty; the deferred transition runs when the next frame is marked
     * full. At most one frame is ever deferred, since only the newest
     * frame qualifies and a newer fill releases the previous hold first.
     */
    int hold_deferred_id = -1;

    /**
     * @brief The number of peeks copying out of each frame with the buffer
     * unlocked. While this is non-zero for a frame, that frame's empty
     * transition is deferred, so it stays full and no producer can acquire
     * it (see @c peek_newest_full_frame()).
     */
    std::vector<int> peek_in_progress;

    /**
     * @brief Frames whose empty transition was deferred by a peek still
     * reading them. The deferred transition runs when the last peek on that
     * frame finishes.
     */
    std::vector<bool> peek_deferred_empty;

    /// The last time a frame was marked as full (used for arrival rate)
    double last_arrival_time;

    /// The number of frames marked full since startup.
    uint64_t frames_arrived = 0;

    /// Decaying average of the interval between arrivals, in seconds; 0 until a
    /// second frame has arrived to measure an interval against.
    double mean_arrival_period = 0.0;

    /// This buffer use huge pages for its frames if the following is true
    bool use_hugepages;

    /// The buffer has page locked memory frames
    bool mlock_frames;

    /// DMA heap the frames come from (empty: ordinary memory)
    std::string dma_heap;

    /// Per-frame dma-buf file descriptors when @c dma_heap is set (empty otherwise)
    std::vector<int> dmabuf_fds;

    /// The NUMA node the frames are allocated in
    int numa_node;

private:
    std::size_t frame_desc_byte_size() const override {
        return frame_size;
    }

    void private_mark_producer_done(const std::string& name, const int ID);
    // Returns true if all producers are done for the given ID.
    bool private_producers_done(const int ID);
    // Resets the list of producers for the given ID
    void private_reset_producers(const int ID);
    // Returns true if all consumers are done for the given ID.
    bool private_consumers_done(const int ID);
    /**
     * @brief Marks a frame as empty and if the buffer requires zeroing then it starts
     *        the zeroing thread and delays marking it as empty until the zeroing is done.
     * @param ID The ID of the frame to mark as empty.
     * @return True if the frame was marked as empty, false if the transition was
     *         handed to the zeroing thread or deferred (peek_hold, in-flight peek).
     */
    bool private_mark_frame_empty(const int ID);
    /**
     * @brief Finishes a frame's empty transition: clears is_full, resets the
     *        consumers and releases the metadata. Every path that empties a
     *        frame funnels through here, so a frame a peek is copying (with
     *        the buffer unlocked) is never handed to a producer: the
     *        transition is deferred until the last peek unpins, which calls
     *        back in. Callers hold the buffer lock.
     * @param ID The ID of the frame to finish emptying.
     * @return True if the frame emptied and producers need waking, false if
     *         the transition was deferred to a peek.
     */
    bool private_finish_frame_empty(const int ID);
    // Resets the list of consumers for the given ID
    void private_reset_consumers(const int ID);

    void private_copy_frame(int dest_frame_id, Buffer* src, int src_frame_id);
};

/**
 * @brief Returns true if the given GenericBuffer is a Buffer.
 */
bool is_frame_buffer(GenericBuffer* buf);

/**
 * @brief Allocates a frame with the required malloc method
 *
 * @param len The size of the frame to allocate in bytes.
 * @param numa_node The CPU NUMA region to allocate the memory in.
 * @param use_huge_pages Use mmap to allocate huge pages for frames
 * @param memlock_frames Use mlock to lock frame pages
 * @param zero_new_frames If true, new frames are zeroed with memset
 * @param zero_value The byte value to use when zeroing frames (default 0x00)
 * @return A pointer to the new memory, or @c NULL if allocation failed.
 */
uint8_t* buffer_malloc(size_t len, int numa_node, bool use_huge_pages, bool memlock_frames,
                       bool zero_new_frames, uint8_t zero_value = 0x00);

/**
 * @brief Deallocate a frame of memory with the required free method.
 *
 * @param frame_pointer The pointer to the memory to free.
 * @param size The size of the memory space to free (needed for NUMA)
 * @param use_huge_pages Toggles the type of "free" call used, must match @c buffer_malloc type
 */
void buffer_free(uint8_t* frame_pointer, size_t size, bool use_huge_pages);

#endif
