/**
 * @file
 * @brief The core of the DPDK packet capture code in kotekan
 *  - dpdkRXhandler
 *  - dpdkCore
 */

#ifndef DPDK_BASE_HPP
#define DPDK_BASE_HPP

#include "Config.hpp"            // for Config
#include "Stage.hpp"             // for Stage
#include "bufferContainer.hpp"   // for bufferContainer
#include "kotekanLogging.hpp"    // for kotekanLogging
#include "prometheusMetrics.hpp" // for Metrics, MetricFamily, Gauge

#include "fmt.hpp" // for format

#include <atomic>          // for atomic
#include <cinttypes>       // for uint32_t, int32_t, uint8_t
#include <memory>          // for unique_ptr
#include <rte_ethdev.h>    // for rte_eth_conf
#include <rte_ring_core.h> // for rte_ring
#include <string>          // for string, allocator, basic_string
#include <vector>          // for vector

#ifdef DPDK_EXTRA_STATS
/**
 * @brief Timing of the rx poll loop on one port.
 *
 * Written by the lcore that polls the port, and read then reset by the main thread once per
 * stats period. A port whose rx ring overflows is then either an lcore that paused (a long
 * poll interval) or one that cannot keep up (short poll intervals, full bursts and a rising
 * ring occupancy). Times are TSC cycles. A maximum stored while the main thread resets it
 * carries into the next period, which is harmless.
 */
struct alignas(64) rxLoopStats {
    /// Longest interval between two consecutive @c rte_eth_rx_burst calls
    std::atomic<uint64_t> max_poll_interval_cycles{0};
    /// Longest single @c rte_eth_rx_burst call
    std::atomic<uint64_t> max_burst_cycles{0};
    /// Longest time spent handling the packets of one burst
    std::atomic<uint64_t> max_handle_cycles{0};
    /// Highest rx ring occupancy seen, in descriptors
    std::atomic<uint32_t> max_queue_count{0};
    /// Number of @c rte_eth_rx_burst calls, how many returned packets, how many were full
    std::atomic<uint64_t> polls{0};
    std::atomic<uint64_t> bursts{0};
    std::atomic<uint64_t> full_bursts{0};
    /// TSC at the previous poll, used only by the lcore
    uint64_t last_poll_cycles = 0;
};
#endif

/**
 * @brief Abstract object for processing packets that come from a given NIC port
 *
 * Implement a subclass of this object to make your own packet handlers
 *
 * @author Andre Renard
 */
class dpdkRXhandler : public kotekan::kotekanLogging {
public:
    /**
     * @brief Default constructor for the handler.
     *
     * This should be called by any subclass implementaion,
     * with a constructor that takes the same arugments
     *
     * @param config A reference to the config
     * @param unique_name The unique name of the handler, set by the config path.
     * @param buffer_container The container with all the named buffers
     * @param port The NIC port which this hander is attached to
     */
    dpdkRXhandler(kotekan::Config& config, const std::string& unique_name,
                  kotekan::bufferContainer& buffer_container, int port) :
        config(config), unique_name(unique_name), buffer_container(buffer_container), port(port) {

        set_log_level(config.get<std::string>(unique_name, "log_level"));
    };

    /**
     * @brief Default virtual destructor.
     */
    virtual ~dpdkRXhandler(){};

    /**
     * @brief Abstract function which is called each time a new packet comes in from the NIC
     *
     * Implement your own packet processing in the subclass of this object.
     *
     * @param mbuf Pointer to the DPDK rte_mbuf object containing the packet
     * @return int 0 to continue. Any other value ends this lcore's loop without stopping
     *             kotekan (e.g. capture complete, or a buffer shut down); use FATAL_ERROR
     *             for an error that requires shutdown.
     */
    virtual int handle_packet(struct rte_mbuf* mbuf) = 0;

    /**
     * @brief Called each time a poll of this handler's port returns no packets.
     *
     * Lets a handler make progress on a port that has gone quiet, e.g. one with no link.
     *
     * @return int 0 to continue, any other value ends this lcore's loop, as for @c handle_packet.
     */
    virtual int handle_idle() {
        return 0;
    }

    /**
     * @brief Returns true if this handler is a distributor.
     *
     * Distributor handlers take ownership of the mbuf (either enqueuing it into
     * a worker ring or freeing it on drop) and must NOT have rte_pktmbuf_free
     * called on them by the caller after handle_packet returns.
     *
     * @return bool True if this handler is a distributor, false otherwise.
     */
    virtual bool is_distributor() const {
        return false;
    }

    /**
     * @brief Called every 1 second to update stats
     *
     * Implement any stat updates, like prometheus metrics, here.
     */
    virtual void update_stats() = 0;

    // Allow internal access to handlers from dpdkCore
    friend class dpdkCore;

protected:
    /// The system config
    kotekan::Config& config;

    /// The unique name of this handler
    std::string unique_name;

    /// The container of buffers
    kotekan::bufferContainer& buffer_container;

    /// The NIC port which this handler is attached to.
    uint32_t port;
};

/**
 * @brief The core interface between DPDK enabled NICs and the kotekan framework.
 *
 * The idea of this objection is to deal with all the boiler plate which is needed
 * to setup DPDK on enabled NICs and map all the ports to lcores (DPDK threads).
 *
 * In the end anyone should be able to use this class with their own subclass of the
 * @c dpdkRXhandler without understanding all the details about setting up the DPDK framework.
 *
 * @conf   lcore_cpu_map    Array of CPU IDs which should be used for lcores (DPDK threads locked
 *                          to a CPU core).  For example [0,6] would create 2 lcores mapped
 *                          to the 1st and 7th CPU core.
 * @conf   lcore_port_map   Array of arrays mapping ports to lcores (DPDK threads locked to CPU
 *                          code) Format is index = lcore, value = array of port IDs
 *                          so @c [[0,1],[2,3]] maps lcore 0 to service ports 0 and 1,
 *                          and lcore 1 to service ports 2 and 3.
 *                          Note there is aways one handler per port, so that means
 *                          there can be more than one handler per lcore.
 * @conf   handlers         Array of json objections which each contain the config
 *                          line @c dpdk_handler:\<handler_name\> which names the hander
 *                          to use for the NIC port at its index in the handlers array.
 *                          Addational config for each handler can be given within each of
 *                          these objects.  For example:
 *                          handlers:
 *                             - dpdk_handler: myHandler # Handler for port 0
 *                                in_buf: my_buf_0
 *                              - dpdk_handler: myHandler # Handler for port 1
 *                                in_buf: my_buf_1
 *                          Note that if a port isn't being used it must be denoted by
 *                          `- dpdk_handler: none`.   The number of handlers much match the number
 *                          of ports in the system, even if they aren't being used by the current
 *                          config. There must be a valid handler for every port
 *                          referenced in @c lcore_port_map
 * @conf   main_lcore_cpu The CPU ID of the main lcore (which just handles simple things like
 *                          updating stats, and other low volume operatings)
 *
 * @par Optional config, don't change unless you know what you are doing.
 * @conf   num_mbufs        Int. Default 1024  The size of the mbuf pool
 * @conf   mbuf_cache_size  Int. Default 250   The number of mbufs to cache
 *                                             Basically this is to try and keep mbufs always in l3
 *                                             by reducing the number of mbufs used by default.
 * @conf   burst_size       Int. Default 32    The maximum number of packets returned by
 *                                             @c rte_eth_rx_burst
 * @conf   rx_ring_size     Int. Default 512   The size of the Receive ring
 * @conf   tx_ring_size     Int. Default 512   The size of the Transmit ring
 * @conf   max_rx_pkt_len   Int. Default 9000  The max packet size.
 * @conf   jumbo_frame      Bool. Default true Enable support for Jumbo frames
 * @conf   num_mem_channels Int. Default 4     The number of system memory channels
 * @conf   init_mem_alloc   Int.  Default 256  The initial memory allocation in MB
 * @conf   pcie_block_list  Array of strings.  List of PCIe devices to block DPDK from using.
 * @conf   lcore_start_delay Int. Default 40   Seconds to wait after port start before the
 *                                             lcore RX loop begins. Required on E810 NICs
 *                                             to allow ports to become ready.
 * @conf   pause_frames     Bool. Default false. Enable Ethernet pause frames (IEEE 802.3x link
 *                                             flow control) on every port, so a port asks its
 *                                             link partner to stop sending while its receive
 *                                             packet buffer is nearly full. The link partner
 *                                             must have flow control enabled too. Startup
 *                                             fails if the NIC driver cannot set it; the ice
 *                                             driver (E810) needs DPDK 26.11 or later. Every
 *                                             port in @c lcore_port_map must have a handler.
 *
 * @par Metrics
 * NIC hardware counters, each with a @c port label. The counters after
 * @c kotekan_dpdk_nic_link_up are driver extended stats (xstats), and are not exported for
 * a port whose driver lacks them.
 * @metric kotekan_dpdk_nic_rx_packets_total
 *         The number of packets received
 * @metric kotekan_dpdk_nic_rx_bytes_total
 *         The number of bytes received
 * @metric kotekan_dpdk_nic_rx_missed_total
 *         Packets the NIC dropped, the sum of the two reasons below
 * @metric kotekan_dpdk_nic_rx_packet_buffer_dropped_packets_total
 *         Packets discarded in the NIC receive packet buffer because the NIC could not
 *         DMA them to host memory in time. Needs the driver's rx_dropped_packets stat
 *         (ice, i40e); not exported without it.
 * @metric kotekan_dpdk_nic_rx_ring_full_dropped_packets_total
 *         Packets dropped because the rx ring had no free descriptor, i.e. the lcore did
 *         not service the port in time. Without the packet buffer stat this is all of
 *         kotekan_dpdk_nic_rx_missed_total.
 * @metric kotekan_dpdk_nic_rx_errors_total
 *         Bad frames dropped (CRC, size, fragment and jabber errors)
 * @metric kotekan_dpdk_nic_rx_nombuf_total
 *         The number of rx mbuf allocation failures
 * @metric kotekan_dpdk_nic_link_up
 *         1 if the link is up, 0 if not
 * @metric kotekan_dpdk_nic_rx_crc_errors_total
 *         Frames with a bad CRC
 * @metric kotekan_dpdk_nic_rx_oversize_errors_total
 *         Frames longer than the maximum frame size (see @c max_rx_pkt_len) with a valid CRC
 * @metric kotekan_dpdk_nic_rx_undersized_errors_total
 *         Frames shorter than 64 bytes with a valid CRC
 * @metric kotekan_dpdk_nic_rx_fragmented_errors_total
 *         Frames shorter than 64 bytes with a bad CRC
 * @metric kotekan_dpdk_nic_rx_jabber_errors_total
 *         Frames longer than the maximum frame size with a bad CRC
 * @metric kotekan_dpdk_nic_mac_local_errors_total
 *         MAC local faults: the NIC lost the incoming signal
 * @metric kotekan_dpdk_nic_mac_remote_errors_total
 *         MAC remote faults: the link partner lost the signal from the NIC
 * @metric kotekan_dpdk_nic_tx_xoff_packets_total
 *         Pause frames sent, each asking the link partner to stop sending. The NIC repeats
 *         them for as long as its receive packet buffer stays nearly full (see
 *         @c pause_frames).
 * @metric kotekan_dpdk_nic_tx_xon_packets_total
 *         Pause frames sent with a pause time of zero, each letting the link partner resume
 *
 * @par Rx loop metrics
 * Timing of the rx poll loop, with a @c port label, to tell an lcore that paused from one
 * that cannot keep up. The @c max gauges cover the last stats period (~1 s). Only built with
 * @c -DDPDK_EXTRA_STATS=ON, since timing the loop costs two @c rdtsc per poll.
 * @metric kotekan_dpdk_rx_loop_max_poll_interval_us
 *         Longest interval between two consecutive rte_eth_rx_burst calls
 * @metric kotekan_dpdk_rx_loop_max_burst_us
 *         Longest single rte_eth_rx_burst call
 * @metric kotekan_dpdk_rx_loop_max_handle_us
 *         Longest time spent handling the packets of one burst
 * @metric kotekan_dpdk_rx_loop_max_queue_count
 *         Highest rx ring occupancy seen, in descriptors, sampled every 1024 polls
 * @metric kotekan_dpdk_rx_loop_polls_total
 *         Number of rte_eth_rx_burst calls
 * @metric kotekan_dpdk_rx_loop_bursts_total
 *         Number of rte_eth_rx_burst calls that returned packets
 * @metric kotekan_dpdk_rx_loop_full_bursts_total
 *         Number of rte_eth_rx_burst calls that returned burst_size packets
 *
 * @author Andre Renard
 */
class dpdkCore : public kotekan::Stage {
public:
    dpdkCore(kotekan::Config& config, const std::string& unique_name,
             kotekan::bufferContainer& buffer_container);
    ~dpdkCore();

    void main_thread() override;

    /// Adds the DPDK ports and their handlers to the pipeline graph
    void add_graph_details(kotekan::PipelineGraph& graph) const override;

private:
    /**
     * @brief The actual DPDK runtime lcore function
     *
     * @param args A pointer to the dpdkCore object
     * @return int Always returns 0
     */
    static int lcore_rx(void* args);

    /**
     * @brief The function launched on each lcore: runs @c lcore_rx, and returns -1 if it
     *        throws a FatalError.
     *
     * An exception that leaves an lcore function ends in std::terminate. FATAL_ERROR has
     * already started the shutdown when it throws, so the lcore only returns, as
     * Stage::start does for a stage thread.
     *
     * @param args A pointer to the dpdkCore object
     */
    static int lcore_main(void* args);

    /**
     * @brief Starts the DPDK framework (ELA)
     *
     * @param lcore_cpu_map The mapping of lcores to CPU cores
     * @param main_lcore_cpu The main core CPU ID to bind too
     */
    void dpdk_init(std::vector<int> lcore_cpu_map, uint32_t main_lcore_cpu);

    /**
     * @brief Sets up a port for use with DPDK
     *
     * @param port The port ID to setup.
     * @param lcore_id The lcore which the port is being handled by.
     * @return  0 if it worked, and an error value if it failed.
     */
    int32_t port_init(uint8_t port, uint32_t lcore_id);

    /**
     * @brief Stops every port in the lcore port mapping.
     *
     * A started port that no lcore polls fills its rx ring, and with @c pause_frames it then
     * pauses its link partner. The lcores must have ended.
     */
    void stop_ports();

    /**
     * @brief Creates the handers for the ports
     *
     * @param buffer_container The buffer contain to pass onto the handlers.
     */
    void create_handlers(kotekan::bufferContainer& buffer_container);

    void create_workers(kotekan::bufferContainer& buffer_container);

    /**
     * @brief Polls the per-port NIC hardware counters and link state.
     *
     * Logs link state changes, NIC-level packet drops (e.g. rx ring overflows
     * when an lcore stalls) and rx poll loop pauses, and exports them as prometheus
     * metrics. Runs on the main thread, so it keeps working even if the rx lcores are stuck.
     */
    void update_port_stats();

#ifdef DPDK_EXTRA_STATS
    /// Timing of the rx poll loop, one per system port, written by the lcores.
    std::unique_ptr<rxLoopStats[]> rx_loop_stats;

    /// TSC frequency, for converting @c rxLoopStats cycles to microseconds.
    uint64_t tsc_hz;

    /// Prometheus metrics for the rx poll loop timing, one per field of @c rxLoopStats
    struct {
        kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>* max_poll_interval;
        kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>* max_burst;
        kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>* max_handle;
        kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>* max_queue_count;
        kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>* polls;
        kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>* bursts;
        kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>* full_bursts;
    } rx_loop_metrics;
#endif

    /// The NIC hardware stats at the last poll, per port, for computing deltas.
    std::vector<struct rte_eth_stats> last_eth_stats;

    /// The link state at the last poll, per port.
    std::vector<bool> link_is_up;

    /// Prometheus metrics for NIC-level (hardware) counters
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& nic_rx_packets_total_metric;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& nic_rx_bytes_total_metric;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& nic_rx_missed_total_metric;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>&
        nic_rx_packet_buffer_dropped_metric;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& nic_rx_ring_full_dropped_metric;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& nic_rx_errors_total_metric;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& nic_rx_nombuf_total_metric;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& nic_link_up_metric;

    /// Prometheus metrics for the NIC extended stats, one per name in @c nic_xstat_names.
    std::vector<kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>*> nic_xstat_metrics;

    /// The driver ids of the NIC extended stats exported for each port, found at port init.
    std::vector<std::vector<uint64_t>> nic_xstat_ids;

    /// The metric for each id in @c nic_xstat_ids, per port.
    std::vector<std::vector<kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>*>>
        nic_xstat_port_metrics;

    /// The driver id of the NIC packet buffer discard stat (rx_dropped_packets), per port,
    /// or -1 if the driver has none.
    std::vector<int64_t> packet_buffer_xstat_id;

    /// The NIC packet buffer discard count at the last poll, per port, for computing deltas.
    std::vector<uint64_t> last_packet_buffer_dropped;

    /// The rx ring full drop count last exported, per port. It only decreases on a NIC
    /// counter reset.
    std::vector<uint64_t> ring_full_dropped;

    /// The pool of DPDK mbufs, one per numa node
    std::vector<struct rte_mempool*> mbuf_pools;

    /// Internal DPDK configuration struct
    struct rte_eth_conf port_conf;

    /// Number of lcores to run.
    uint32_t num_lcores;

    /// Number of ports handled
    uint32_t num_ports;

    /// The number of ports the system has (can be different from num_ports)
    uint32_t num_system_ports;

    /// The maximum number of packets returned by @c rte_eth_rx_burst
    uint32_t burst_size;

    /// The size of the Receive ring
    uint32_t rx_ring_size;

    /// The size of the Transmit ring
    uint32_t tx_ring_size;

    /// Map of ports to lcores (DPDK threads)
    std::vector<std::vector<uint32_t>> lcore_port_list;

    /// Number of memory channels
    uint32_t num_mem_channels;

    /// Initial memory allocation in MB
    std::string init_mem_alloc;

    /// Seconds to wait after port start before the lcore RX loop begins
    uint32_t lcore_start_delay;

    /// Enable Ethernet pause frames (link flow control) on every port
    bool pause_frames;

    /// One of these exists per system port
    dpdkRXhandler** handlers;

    /// Worker rings for passing packets between lcores
    std::vector<rte_ring*> worker_rings;

    /// Worker handlers for processing packets on worker rings
    std::vector<dpdkRXhandler*> workers;

    /// Active workers (exit when all have stopped)
    std::atomic<int32_t> active_workers;
};


#endif /* DPDK_BASE_HPP */
