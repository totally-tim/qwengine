#include "comm/rdma_transport.h"
#include "comm/idle_heartbeat.h"

#include <arpa/inet.h>
#include <cuda_runtime.h>
#include <infiniband/verbs.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>

#if defined(__linux__)
#include <sched.h>
#endif

namespace qwengine::comm {
namespace {

constexpr std::uint32_t kHandshakeMagic   = 0x51575450u; // "QWTP"
constexpr std::uint32_t kHandshakeVersion = 4u;          // v4: packed 64-bit trailer_tag + TP=2 lockstep
constexpr std::uint32_t kBarrierMagic     = 0x51574252u; // "QWBR"
constexpr std::uint32_t kQpMaxSendWr      = 512u;
constexpr std::uint32_t kQpMaxRecvWr      = 16u;
constexpr std::uint32_t kCqSize           = 1024u;
constexpr std::uint32_t kReqInlineData    = 64u;
constexpr std::uint64_t kSignalInterval   = 16ull;
constexpr std::uint64_t kMaxInflightOps   = 128ull; // 256 WRs < kQpMaxSendWr (512)
constexpr int kOobConnectTimeoutSec       = 60;

struct RailWireInfo {
    std::uint64_t slab_addr;
    std::uint32_t active;
    std::uint32_t qpn;
    std::uint32_t psn;
    std::uint32_t rkey;
    std::uint16_t lid;
    std::uint16_t mtu;
    std::uint32_t pad;
    std::uint8_t gid[16];
};
static_assert(sizeof(RailWireInfo) == 48, "RailWireInfo must have no implicit padding");

struct HandshakeMsg {
    std::uint32_t magic;
    std::uint32_t version;
    std::uint64_t slab_bytes;
    std::uint32_t dual_rail_threshold_bytes;
    std::uint32_t pad;
    RailWireInfo rail_a;
    RailWireInfo rail_b;
};

struct RailContext {
    std::string dev_name;
    ibv_context* ctx           = nullptr;
    ibv_pd* pd                 = nullptr;
    ibv_mr* mr                 = nullptr;
    ibv_cq* cq                 = nullptr;
    ibv_qp* qp                 = nullptr;
    ibv_gid local_gid{};
    ibv_mtu active_mtu         = IBV_MTU_4096;
    std::uint16_t local_lid    = 0;
    std::uint32_t local_psn    = 0;
    std::uint32_t max_inline   = 0;
    bool can_inline_trailer    = false;
    bool initialized           = false;

    // Peer connection state populated during handshake.
    std::uint64_t remote_slab_addr = 0;
    std::uint32_t remote_rkey      = 0;

    // Proxy-thread-only SQ/CQ tracking.
    std::uint64_t posted_ops    = 0;
    std::uint64_t completed_ops = 0;
};

bool is_zero_gid(const ibv_gid& gid) noexcept {
    for (unsigned char b : gid.raw) {
        if (b != 0) { return false; }
    }
    return true;
}

void destroy_rail(RailContext& rail) noexcept {
    if (rail.qp != nullptr) {
        (void)ibv_destroy_qp(rail.qp);
        rail.qp = nullptr;
    }
    if (rail.cq != nullptr) {
        (void)ibv_destroy_cq(rail.cq);
        rail.cq = nullptr;
    }
    if (rail.mr != nullptr) {
        (void)ibv_dereg_mr(rail.mr);
        rail.mr = nullptr;
    }
    if (rail.pd != nullptr) {
        (void)ibv_dealloc_pd(rail.pd);
        rail.pd = nullptr;
    }
    if (rail.ctx != nullptr) {
        (void)ibv_close_device(rail.ctx);
        rail.ctx = nullptr;
    }
    rail.initialized = false;
}

void send_all(int fd, const void* data, std::size_t bytes) {
    const auto* ptr   = static_cast<const std::uint8_t*>(data);
    std::size_t total = 0;
    while (total < bytes) {
        const ssize_t n = ::send(fd, ptr + total, bytes - total, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) { continue; }
            throw std::runtime_error(std::string("OOB TCP send failed: ") + std::strerror(errno));
        }
        if (n == 0) { throw std::runtime_error("OOB TCP send: peer closed connection"); }
        total += static_cast<std::size_t>(n);
    }
}

void recv_all(int fd, void* data, std::size_t bytes) {
    auto* ptr         = static_cast<std::uint8_t*>(data);
    std::size_t total = 0;
    while (total < bytes) {
        const ssize_t n = ::recv(fd, ptr + total, bytes - total, 0);
        if (n < 0) {
            if (errno == EINTR) { continue; }
            throw std::runtime_error(std::string("OOB TCP recv failed: ") + std::strerror(errno));
        }
        if (n == 0) { throw std::runtime_error("OOB TCP recv: peer closed connection"); }
        total += static_cast<std::size_t>(n);
    }
}

void set_tcp_nodelay(int fd) {
    int one = 1;
    if (::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one)) != 0) {
        std::fprintf(stderr, "[qwengine::comm] warn: setsockopt(TCP_NODELAY) failed: %s\n",
                     std::strerror(errno));
    }
}

sockaddr_in resolve_master(const std::string& master_addr, int port) {
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(static_cast<std::uint16_t>(port));

    if (::inet_pton(AF_INET, master_addr.c_str(), &addr.sin_addr) != 1) {
        addrinfo hints{};
        hints.ai_family   = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        addrinfo* res     = nullptr;
        const int gai     = ::getaddrinfo(master_addr.c_str(), nullptr, &hints, &res);
        if (gai != 0 || res == nullptr) {
            throw std::runtime_error("OOB getaddrinfo(" + master_addr +
                                     ") failed: " + gai_strerror(gai));
        }
        addr.sin_addr = reinterpret_cast<sockaddr_in*>(res->ai_addr)->sin_addr;
        ::freeaddrinfo(res);
    }

    return addr;
}

int open_oob_server(const std::string& master_addr, int port) {
    sockaddr_in addr = resolve_master(master_addr, port);
    const int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd < 0) {
        throw std::runtime_error(std::string("OOB socket() failed: ") + std::strerror(errno));
    }

    int one = 1;
    if (::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one)) != 0) {
        const int err = errno;
        ::close(listen_fd);
        throw std::runtime_error(std::string("OOB setsockopt(SO_REUSEADDR) failed: ") +
                                 std::strerror(err));
    }

    timeval tv{};
    tv.tv_sec = kOobConnectTimeoutSec;
    (void)::setsockopt(listen_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        const int err = errno;
        ::close(listen_fd);
        throw std::runtime_error("OOB bind(port=" + std::to_string(port) +
                                 ") failed: " + std::strerror(err));
    }
    if (::listen(listen_fd, 4) != 0) {
        const int err = errno;
        ::close(listen_fd);
        throw std::runtime_error(std::string("OOB listen() failed: ") + std::strerror(err));
    }

    int peer_fd = -1;
    while (true) {
        peer_fd = ::accept(listen_fd, nullptr, nullptr);
        if (peer_fd >= 0) { break; }
        if (errno == EINTR) { continue; }
        const int err = errno;
        ::close(listen_fd);
        throw std::runtime_error("OOB accept(port=" + std::to_string(port) +
                                 ") failed: " + std::strerror(err));
    }

    ::close(listen_fd);
    set_tcp_nodelay(peer_fd);
    return peer_fd;
}

int open_oob_client(const std::string& master_addr, int port) {
    sockaddr_in addr = resolve_master(master_addr, port);

    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(kOobConnectTimeoutSec);
    int last_err = 0;
    while (std::chrono::steady_clock::now() < deadline) {
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) {
            throw std::runtime_error(std::string("OOB socket() failed: ") + std::strerror(errno));
        }
        if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
            set_tcp_nodelay(fd);
            return fd;
        }
        last_err = errno;
        ::close(fd);
        if (last_err == EINTR) { continue; }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    throw std::runtime_error("OOB connect(" + master_addr + ":" + std::to_string(port) +
                             ") timed out after " + std::to_string(kOobConnectTimeoutSec) +
                             "s; last error: " + std::strerror(last_err));
}

bool init_rail_local(RailContext& rail,
                     const std::string& dev_name,
                     int gid_index,
                     int rank,
                     std::uint32_t rail_idx,
                     void* slab_host,
                     std::size_t slab_bytes,
                     bool required) {
    rail.dev_name = dev_name;

    int num_devs         = 0;
    ibv_device** devlist = ibv_get_device_list(&num_devs);
    if (devlist == nullptr || num_devs <= 0) {
        if (devlist != nullptr) { ibv_free_device_list(devlist); }
        if (required) { throw std::runtime_error("ibv_get_device_list returned no RDMA devices"); }
        return false;
    }

    ibv_device* matched = nullptr;
    for (int i = 0; i < num_devs; ++i) {
        const char* name = ibv_get_device_name(devlist[i]);
        if (name != nullptr && dev_name == name) {
            matched = devlist[i];
            break;
        }
    }

    if (matched == nullptr) {
        ibv_free_device_list(devlist);
        if (required) {
            throw std::runtime_error("RDMA device '" + dev_name + "' not found");
        }
        std::fprintf(stderr,
                     "[qwengine::comm] warn: optional rail device '%s' not found; falling back\n",
                     dev_name.c_str());
        return false;
    }

    rail.ctx = ibv_open_device(matched);
    ibv_free_device_list(devlist);
    if (rail.ctx == nullptr) {
        if (required) {
            throw std::runtime_error("ibv_open_device('" + dev_name + "') failed");
        }
        return false;
    }

    ibv_port_attr port_attr{};
    if (ibv_query_port(rail.ctx, 1, &port_attr) != 0) {
        destroy_rail(rail);
        if (required) {
            throw std::runtime_error("ibv_query_port('" + dev_name + "', 1) failed");
        }
        return false;
    }
    if (port_attr.state != IBV_PORT_ACTIVE) {
        destroy_rail(rail);
        if (required) {
            throw std::runtime_error("RDMA device '" + dev_name + "' port 1 is not ACTIVE (state=" +
                                     std::to_string(static_cast<int>(port_attr.state)) + ")");
        }
        std::fprintf(stderr,
                     "[qwengine::comm] warn: optional rail '%s' port 1 not active; falling back\n",
                     dev_name.c_str());
        return false;
    }

    if (ibv_query_gid(rail.ctx, 1, gid_index, &rail.local_gid) != 0 ||
        is_zero_gid(rail.local_gid)) {
        destroy_rail(rail);
        if (required) {
            throw std::runtime_error("ibv_query_gid('" + dev_name + "', gid_index=" +
                                     std::to_string(gid_index) + ") returned invalid/zero GID");
        }
        std::fprintf(stderr,
                     "[qwengine::comm] warn: optional rail '%s' gid[%d] invalid; falling back\n",
                     dev_name.c_str(), gid_index);
        return false;
    }

    rail.active_mtu = port_attr.active_mtu;
    rail.local_lid  = port_attr.lid;
    rail.local_psn  = (0x123456u ^ (static_cast<std::uint32_t>(rank) << 12) ^ (rail_idx << 4)) &
                     0xffffffu;

    rail.pd = ibv_alloc_pd(rail.ctx);
    if (rail.pd == nullptr) {
        destroy_rail(rail);
        if (required) { throw std::runtime_error("ibv_alloc_pd('" + dev_name + "') failed"); }
        return false;
    }

    rail.mr = ibv_reg_mr(rail.pd, slab_host, slab_bytes,
                         IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    if (rail.mr == nullptr) {
        const int err = errno;
        destroy_rail(rail);
        if (required) {
            throw std::runtime_error("ibv_reg_mr('" + dev_name + "', " +
                                     std::to_string(slab_bytes) +
                                     " bytes) failed: " + std::strerror(err));
        }
        return false;
    }

    rail.cq = ibv_create_cq(rail.ctx, static_cast<int>(kCqSize), nullptr, nullptr, 0);
    if (rail.cq == nullptr) {
        destroy_rail(rail);
        if (required) { throw std::runtime_error("ibv_create_cq('" + dev_name + "') failed"); }
        return false;
    }

    ibv_qp_init_attr qp_init{};
    qp_init.send_cq             = rail.cq;
    qp_init.recv_cq             = rail.cq;
    qp_init.qp_type             = IBV_QPT_RC;
    qp_init.sq_sig_all          = 0; // selective signaling
    qp_init.cap.max_send_wr     = kQpMaxSendWr;
    qp_init.cap.max_recv_wr     = kQpMaxRecvWr;
    qp_init.cap.max_send_sge    = 2;
    qp_init.cap.max_recv_sge    = 1;
    qp_init.cap.max_inline_data = kReqInlineData;

    rail.qp = ibv_create_qp(rail.pd, &qp_init);
    if (rail.qp == nullptr) {
        destroy_rail(rail);
        if (required) { throw std::runtime_error("ibv_create_qp('" + dev_name + "') failed"); }
        return false;
    }

    rail.max_inline         = qp_init.cap.max_inline_data;
    rail.can_inline_trailer = (rail.max_inline >= sizeof(std::uint64_t));

    ibv_qp_attr init_attr{};
    init_attr.qp_state        = IBV_QPS_INIT;
    init_attr.pkey_index      = 0;
    init_attr.port_num        = 1;
    init_attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;

    const int rc = ibv_modify_qp(
        rail.qp, &init_attr,
        IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
    if (rc != 0) {
        destroy_rail(rail);
        if (required) {
            throw std::runtime_error("ibv_modify_qp(INIT, '" + dev_name +
                                     "') failed: " + std::strerror(rc));
        }
        return false;
    }

    rail.initialized = true;
    return true;
}

RailWireInfo pack_wire_info(const RailContext& rail, void* slab_host) noexcept {
    RailWireInfo info{};
    if (!rail.initialized) { return info; }
    info.active    = 1u;
    info.qpn       = rail.qp->qp_num;
    info.psn       = rail.local_psn;
    info.rkey      = rail.mr->rkey;
    info.lid       = rail.local_lid;
    info.mtu       = static_cast<std::uint16_t>(rail.active_mtu);
    info.slab_addr = reinterpret_cast<std::uint64_t>(slab_host);
    std::memcpy(info.gid, rail.local_gid.raw, sizeof(info.gid));
    return info;
}

void connect_rail_rtr_rts(RailContext& rail, const RailWireInfo& remote, int gid_index) {
    rail.remote_slab_addr = remote.slab_addr;
    rail.remote_rkey      = remote.rkey;

    ibv_qp_attr rtr{};
    rtr.qp_state              = IBV_QPS_RTR;
    rtr.path_mtu              = std::min(rail.active_mtu, static_cast<ibv_mtu>(remote.mtu));
    rtr.dest_qp_num           = remote.qpn;
    rtr.rq_psn                = remote.psn;
    rtr.max_dest_rd_atomic    = 1;
    rtr.min_rnr_timer         = 12;
    rtr.ah_attr.is_global     = 1;
    std::memcpy(rtr.ah_attr.grh.dgid.raw, remote.gid, sizeof(remote.gid));
    rtr.ah_attr.grh.sgid_index    = static_cast<std::uint8_t>(gid_index);
    rtr.ah_attr.grh.hop_limit     = 64;
    rtr.ah_attr.grh.traffic_class = 0;
    rtr.ah_attr.grh.flow_label    = 0;
    rtr.ah_attr.dlid              = remote.lid;
    rtr.ah_attr.sl                = 0;
    rtr.ah_attr.src_path_bits     = 0;
    rtr.ah_attr.port_num          = 1;

    int rc = ibv_modify_qp(
        rail.qp, &rtr,
        IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
            IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER);
    if (rc != 0) {
        throw std::runtime_error("ibv_modify_qp(RTR, '" + rail.dev_name +
                                 "') failed: " + std::strerror(rc));
    }

    ibv_qp_attr rts{};
    rts.qp_state      = IBV_QPS_RTS;
    rts.timeout       = 14;
    rts.retry_cnt     = 7;
    rts.rnr_retry     = 7;
    rts.sq_psn        = rail.local_psn;
    rts.max_rd_atomic = 1;

    rc = ibv_modify_qp(
        rail.qp, &rts,
        IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
            IBV_QP_MAX_QP_RD_ATOMIC);
    if (rc != 0) {
        throw std::runtime_error("ibv_modify_qp(RTS, '" + rail.dev_name +
                                 "') failed: " + std::strerror(rc));
    }
}

void pin_current_thread_to_cpu(int cpu_id) noexcept {
#if defined(__linux__)
    if (cpu_id < 0) { return; }
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(cpu_id, &cpuset);
    const int rc = pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
    if (rc != 0) {
        std::fprintf(stderr,
                     "[qwengine::comm] warn: failed to pin proxy thread to cpu %d: %s\n",
                     cpu_id, std::strerror(rc));
    }
#else
    static_cast<void>(cpu_id);
#endif
}

} // namespace

struct RdmaTransport::Impl {
    TpConfig config;
    SlabLayout layout = make_slab_layout();
    DeviceCommHandle handle{};

    void* slab_host        = nullptr;
    void* slab_device      = nullptr;
    bool mlocked           = false;
    bool cuda_registered   = false;
    bool dual_rail_active  = false;
    bool is_shutdown       = false;

    int peer_fd = -1;
    std::mutex peer_close_mu;
    IdleHeartbeat idle_heartbeat;
    RailContext rail_a{};
    RailContext rail_b{};

    std::atomic<bool> stop_flag{false};
    std::atomic<bool> proxy_ready{false};
    std::atomic<std::uint64_t> posted_proxy_seq{0};
    std::atomic<bool> fatal_error{false};
    mutable std::mutex fatal_mu;
    std::string fatal_msg;

    std::thread proxy_thread;

    void record_fatal(const std::string& msg) noexcept {
        {
            std::lock_guard<std::mutex> lock(fatal_mu);
            if (fatal_msg.empty()) { fatal_msg = msg; }
        }
        fatal_error.store(true, std::memory_order_release);
        // shutdown_all joins the proxy before closing the socket.
        if (peer_fd >= 0) ::shutdown(peer_fd, SHUT_RDWR);
        std::fprintf(stderr, "[qwengine::comm] FATAL: %s\n", msg.c_str());
    }

    bool drain_cq(RailContext& rail) noexcept {
        if (!rail.initialized) { return true; }
        ibv_wc wcs[16];
        const int n = ibv_poll_cq(rail.cq, 16, wcs);
        if (n < 0) {
            record_fatal("ibv_poll_cq failed on " + rail.dev_name);
            return false;
        }
        for (int i = 0; i < n; ++i) {
            if (wcs[i].status != IBV_WC_SUCCESS) {
                record_fatal("RDMA WC error on " + rail.dev_name + ": " +
                             ibv_wc_status_str(wcs[i].status) + " (vendor_err=" +
                             std::to_string(wcs[i].vendor_err) + ")");
                return false;
            }
            if (wcs[i].wr_id > rail.completed_ops) { rail.completed_ops = wcs[i].wr_id; }
        }
        return true;
    }

    bool post_rail_write(RailContext& rail,
                         std::size_t src_off,
                         std::size_t dst_off,
                         std::uint32_t payload_bytes,
                         std::size_t trailer_off,
                         std::uint32_t ring_idx) noexcept {
        // Ensure SQ credits are available before posting 2 chained WRs.
        while ((rail.posted_ops - rail.completed_ops) >= kMaxInflightOps) {
            if (!drain_cq(rail)) { return false; }
            if (stop_flag.load(std::memory_order_relaxed)) { return false; }
        }

        const auto local_slab_base = reinterpret_cast<std::uintptr_t>(slab_host);
        const std::size_t tag_off =
            layout.ring_offset + static_cast<std::size_t>(ring_idx) * sizeof(RingCmd) +
            offsetof(RingCmd, trailer_tag);

        ibv_sge sge_payload{};
        sge_payload.addr   = static_cast<std::uint64_t>(local_slab_base + src_off);
        sge_payload.length = payload_bytes;
        sge_payload.lkey   = rail.mr->lkey;

        ibv_sge sge_trailer{};
        sge_trailer.addr   = static_cast<std::uint64_t>(local_slab_base + tag_off);
        sge_trailer.length = sizeof(std::uint64_t);
        sge_trailer.lkey   = rail.mr->lkey;

        const std::uint64_t next_op = rail.posted_ops + 1;
        const bool signal_this      = ((next_op % kSignalInterval) == 0);

        ibv_send_wr wr_trailer{};
        wr_trailer.wr_id                 = next_op;
        wr_trailer.next                  = nullptr;
        wr_trailer.sg_list               = &sge_trailer;
        wr_trailer.num_sge               = 1;
        wr_trailer.opcode                = IBV_WR_RDMA_WRITE;
        wr_trailer.send_flags            = (rail.can_inline_trailer ? IBV_SEND_INLINE : 0u) |
                                           (signal_this ? IBV_SEND_SIGNALED : 0u);
        wr_trailer.wr.rdma.remote_addr   = rail.remote_slab_addr + trailer_off;
        wr_trailer.wr.rdma.rkey          = rail.remote_rkey;

        ibv_send_wr wr_payload{};
        wr_payload.wr_id                 = next_op;
        wr_payload.next                  = &wr_trailer;
        wr_payload.sg_list               = &sge_payload;
        wr_payload.num_sge               = 1;
        wr_payload.opcode                = IBV_WR_RDMA_WRITE;
        wr_payload.send_flags            = (payload_bytes <= rail.max_inline) ? IBV_SEND_INLINE : 0u;
        wr_payload.wr.rdma.remote_addr   = rail.remote_slab_addr + dst_off;
        wr_payload.wr.rdma.rkey          = rail.remote_rkey;

        ibv_send_wr* bad_wr = nullptr;
        const int rc        = ibv_post_send(rail.qp, &wr_payload, &bad_wr);
        if (rc != 0) {
            record_fatal("ibv_post_send failed on " + rail.dev_name + ": " + std::strerror(rc));
            return false;
        }
        rail.posted_ops = next_op;
        return true;
    }

    void proxy_loop() noexcept {
        pin_current_thread_to_cpu(config.proxy_cpu);
        auto* ring = reinterpret_cast<RingCmd*>(static_cast<std::uint8_t*>(slab_host) +
                                                layout.ring_offset);

        proxy_ready.store(true, std::memory_order_release);

        std::uint64_t expected_seq = 1;
        std::uint32_t idle_spins   = 0;

        while (true) {
            const std::uint32_t idx = ring_index(expected_seq);
            RingCmd* cmd            = &ring[idx];

            const std::uint64_t observed = __atomic_load_n(&cmd->seq, __ATOMIC_ACQUIRE);
            if (observed == expected_seq) {
                idle_spins = 0;

                const std::uint32_t slot     = cmd->slot;
                const std::uint32_t bytes    = cmd->bytes;
                const std::uint32_t flags    = cmd->flags;
                const bool sub_stripe        = (flags & kRingFlagSubStripe) != 0u;
                const std::uint32_t byte_off = sub_stripe ? cmd->byte_offset : 0u;
                const std::uint32_t t_slot   = sub_stripe ? cmd->trailer_slot : slot;

                if (!is_valid_slot(slot) || !is_valid_slot(t_slot) || bytes == 0 ||
                    static_cast<std::size_t>(byte_off) + bytes > slot_capacity(slot)) {
                    record_fatal("Invalid RingCmd seq=" + std::to_string(expected_seq) +
                                 " slot=" + std::to_string(slot) +
                                 " trailer_slot=" + std::to_string(t_slot) +
                                 " byte_offset=" + std::to_string(byte_off) +
                                 " bytes=" + std::to_string(bytes));
                    return;
                }

                const std::size_t tx_off        = layout.tx_offset(slot) + byte_off;
                const std::size_t rx_off        = layout.rx_offset(slot) + byte_off;
                const std::size_t trailer_a_off = layout.trailer_a_offset_for(t_slot);
                const bool use_dual             = ((flags & kRingFlagDualRail) != 0u) &&
                                                  dual_rail_active;
                const std::uint64_t expected_tag = make_trailer_tag(expected_seq, bytes, use_dual);
                if (cmd->trailer_tag != expected_tag) {
                    record_fatal("RingCmd trailer_tag mismatch seq=" +
                                 std::to_string(expected_seq) + " got=" +
                                 std::to_string(cmd->trailer_tag) + " expected=" +
                                 std::to_string(expected_tag));
                    return;
                }

                if (!use_dual) {
                    if (!post_rail_write(rail_a, tx_off, rx_off, bytes, trailer_a_off, idx)) {
                        return;
                    }
                } else {
                    const DualRailSplit split = compute_dual_rail_split(
                        bytes, static_cast<std::uint32_t>(config.dual_rail_threshold_bytes), true);
                    const std::size_t trailer_b_off = layout.trailer_b_offset_for(t_slot);

                    if (!post_rail_write(rail_a, tx_off, rx_off, split.rail_a_bytes, trailer_a_off,
                                         idx)) {
                        return;
                    }
                    if (!post_rail_write(rail_b, tx_off + split.rail_b_offset,
                                         rx_off + split.rail_b_offset, split.rail_b_bytes,
                                         trailer_b_off, idx)) {
                        return;
                    }
                }

                posted_proxy_seq.store(expected_seq, std::memory_order_release);
                ++expected_seq;
                continue;
            }

            // Off-critical-path housekeeping while polling for the next GPU RingCmd.
            ++idle_spins;
            if ((idle_spins & 63u) == 0u) {
                if (!drain_cq(rail_a)) { return; }
                if (dual_rail_active && !drain_cq(rail_b)) { return; }
                if (stop_flag.load(std::memory_order_acquire)) { return; }
            }
        }
    }

    void init_distributed() {
        // 1. Allocate page-aligned coherent slab, advise 2 MiB THP to minimize ConnectX-7 MTT &
        //    GPU/IOMMU TLB entries across the 320 MiB slab, mlock, and register with CUDA.
        const char* thp_env     = std::getenv("QWENGINE_RDMA_THP");
        const bool use_thp      = (thp_env == nullptr || std::strcmp(thp_env, "0") != 0);
        constexpr std::size_t kHugeAlign = 2ULL * 1024ULL * 1024ULL;
        const std::size_t alloc_align    = use_thp ? kHugeAlign : kPageAlign;
        const std::size_t alloc_bytes =
            use_thp ? align_up(layout.total_bytes, kHugeAlign) : layout.total_bytes;

        const int pm_rc = ::posix_memalign(&slab_host, alloc_align, alloc_bytes);
        if (pm_rc != 0 || slab_host == nullptr) {
            throw std::runtime_error("posix_memalign(" + std::to_string(alloc_bytes) +
                                     ") failed: " + std::strerror(pm_rc));
        }
#if defined(MADV_HUGEPAGE)
        if (use_thp) {
            (void)::madvise(slab_host, alloc_bytes, MADV_HUGEPAGE);
        }
#endif
        std::memset(slab_host, 0, layout.total_bytes);

        if (::mlock(slab_host, layout.total_bytes) != 0) {
            throw std::runtime_error("mlock(" + std::to_string(layout.total_bytes) +
                                     ") failed (check ulimit -l): " + std::strerror(errno));
        }
        mlocked = true;

        cudaError_t cerr = cudaHostRegister(
            slab_host, layout.total_bytes, cudaHostRegisterMapped | cudaHostRegisterPortable);
        if (cerr != cudaSuccess) {
            throw std::runtime_error(std::string("cudaHostRegister failed: ") +
                                     cudaGetErrorName(cerr) + ": " + cudaGetErrorString(cerr));
        }
        cuda_registered = true;

        cerr = cudaHostGetDevicePointer(&slab_device, slab_host, 0);
        if (cerr != cudaSuccess) {
            throw std::runtime_error(std::string("cudaHostGetDevicePointer failed: ") +
                                     cudaGetErrorName(cerr) + ": " + cudaGetErrorString(cerr));
        }

        // 2. Open Rail A (required) and Rail B (optional when fallback enabled).
        init_rail_local(rail_a, config.rail_a_dev, config.gid_index, config.rank, 0u, slab_host,
                        layout.total_bytes, /*required=*/true);

        const bool want_rail_b = !config.rail_b_dev.empty();
        if (want_rail_b) {
            init_rail_local(rail_b, config.rail_b_dev, config.gid_index, config.rank, 1u, slab_host,
                            layout.total_bytes, /*required=*/!config.allow_single_rail_fallback);
        } else if (!config.allow_single_rail_fallback) {
            throw std::runtime_error("rail_b_dev is empty and allow_single_rail_fallback=false");
        }

        // 3. Establish OOB TCP control socket.
        if (config.rank == 0) {
            peer_fd = open_oob_server(config.master_addr, config.master_port);
        } else {
            peer_fd = open_oob_client(config.master_addr, config.master_port);
        }

        // Bound rank 1's blocking receive if rank 0 disappears without a FIN.
        const int enabled = 1, idle = 3, interval = 3, probes = 3;
        if (::setsockopt(peer_fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof(idle)) < 0 ||
            ::setsockopt(peer_fd, IPPROTO_TCP, TCP_KEEPINTVL, &interval, sizeof(interval)) < 0 ||
            ::setsockopt(peer_fd, IPPROTO_TCP, TCP_KEEPCNT, &probes, sizeof(probes)) < 0 ||
            ::setsockopt(peer_fd, SOL_SOCKET, SO_KEEPALIVE, &enabled, sizeof(enabled)) < 0) {
            throw std::system_error(errno, std::generic_category(), "OOB TCP keepalive");
        }

        // 4. Exchange RDMA handshake metadata.
        HandshakeMsg local_msg{};
        local_msg.magic                     = kHandshakeMagic;
        local_msg.version                   = kHandshakeVersion;
        local_msg.slab_bytes                = layout.total_bytes;
        local_msg.dual_rail_threshold_bytes = static_cast<std::uint32_t>(
            config.dual_rail_threshold_bytes);
        local_msg.rail_a                    = pack_wire_info(rail_a, slab_host);
        local_msg.rail_b                    = pack_wire_info(rail_b, slab_host);

        HandshakeMsg remote_msg{};
        if (config.rank == 0) {
            send_all(peer_fd, &local_msg, sizeof(local_msg));
            recv_all(peer_fd, &remote_msg, sizeof(remote_msg));
        } else {
            recv_all(peer_fd, &remote_msg, sizeof(remote_msg));
            send_all(peer_fd, &local_msg, sizeof(local_msg));
        }

        if (remote_msg.magic != kHandshakeMagic || remote_msg.version != kHandshakeVersion) {
            throw std::runtime_error("RDMA handshake magic/version mismatch with peer");
        }
        if (remote_msg.slab_bytes != layout.total_bytes) {
            throw std::runtime_error("RDMA slab_bytes mismatch with peer");
        }
        if (remote_msg.dual_rail_threshold_bytes != local_msg.dual_rail_threshold_bytes) {
            throw std::runtime_error("dual_rail_threshold_bytes mismatch between rank 0 and rank 1");
        }
        if (remote_msg.rail_a.active == 0u) {
            throw std::runtime_error("Peer Rail A is not active");
        }

        dual_rail_active = rail_b.initialized && (remote_msg.rail_b.active != 0u);
        if (!dual_rail_active && !config.allow_single_rail_fallback) {
            throw std::runtime_error("Dual-rail unavailable on peer and fallback is disabled");
        }
        if (rail_b.initialized && !dual_rail_active) {
            std::fprintf(stderr,
                         "[qwengine::comm] warn: peer Rail B inactive; dropping local Rail B\n");
            destroy_rail(rail_b);
        }

        // 5. Transition QPs INIT -> RTR -> RTS.
        connect_rail_rtr_rts(rail_a, remote_msg.rail_a, config.gid_index);
        if (dual_rail_active) {
            connect_rail_rtr_rts(rail_b, remote_msg.rail_b, config.gid_index);
        }

        // 6. Populate immutable DeviceCommHandle.
        auto* d_base                     = static_cast<std::uint8_t*>(slab_device);
        handle.d_slab_base               = d_base;
        handle.d_ring                    = reinterpret_cast<RingCmd*>(d_base + layout.ring_offset);
        handle.d_rx_trailer_a            = reinterpret_cast<SlotTrailer*>(d_base +
                                                                          layout.trailer_a_offset);
        handle.d_rx_trailer_b            = reinterpret_cast<SlotTrailer*>(d_base +
                                                                          layout.trailer_b_offset);
        handle.d_ar_seq                  = &reinterpret_cast<DeviceSeqState*>(
                                                d_base + layout.seq_state_offset)
                                                ->ar_seq;
        handle.layout                    = layout;
        handle.dual_rail_threshold_bytes = static_cast<std::uint32_t>(
            config.dual_rail_threshold_bytes);
        handle.dual_rail_active          = dual_rail_active ? 1u : 0u;
        handle.rank                      = config.rank;
        handle.world_size                = config.world_size;

        // 7. Barrier over TCP so both sides are guaranteed in RTS before proxy starts.
        oob_barrier();

        // 8. Spawn pinned proxy thread and wait until it enters polling loop.
        proxy_thread = std::thread([this]() { proxy_loop(); });
        while (!proxy_ready.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
    }

    void oob_barrier() {
        if (config.world_size <= 1) { return; }
        if (peer_fd < 0) { throw std::logic_error("OOB control socket is not connected"); }
        const std::uint32_t tx = kBarrierMagic;
        std::uint32_t rx       = 0;
        if (config.rank == 0) {
            send_all(peer_fd, &tx, sizeof(tx));
            recv_all(peer_fd, &rx, sizeof(rx));
        } else {
            recv_all(peer_fd, &rx, sizeof(rx));
            send_all(peer_fd, &tx, sizeof(tx));
        }
        if (rx != kBarrierMagic) {
            throw std::runtime_error("OOB barrier magic mismatch");
        }
    }

    void shutdown_all() noexcept {
        if (is_shutdown) { return; }
        is_shutdown = true;

        stop_flag.store(true, std::memory_order_release);
        if (proxy_thread.joinable()) { proxy_thread.join(); }

        {
            std::lock_guard lock(peer_close_mu);
            if (peer_fd >= 0) {
                ::shutdown(peer_fd, SHUT_RDWR);
                ::close(peer_fd);
                peer_fd = -1;
            }
        }

        destroy_rail(rail_b);
        destroy_rail(rail_a);

        if (cuda_registered && slab_host != nullptr) {
            const cudaError_t cerr = cudaHostUnregister(slab_host);
            if (cerr != cudaSuccess) {
                std::fprintf(stderr, "[qwengine::comm] cudaHostUnregister failed: %s\n",
                             cudaGetErrorString(cerr));
            }
            cuda_registered = false;
            slab_device     = nullptr;
        }
        if (mlocked && slab_host != nullptr) {
            if (::munlock(slab_host, layout.total_bytes) != 0) {
                std::fprintf(stderr, "[qwengine::comm] munlock failed: %s\n",
                             std::strerror(errno));
            }
            mlocked = false;
        }
        if (slab_host != nullptr) {
            std::free(slab_host);
            slab_host = nullptr;
        }

        handle = DeviceCommHandle{};
        handle.rank       = config.rank;
        handle.world_size = config.world_size;
        dual_rail_active  = false;
    }
};

RdmaTransport::RdmaTransport(const TpConfig& config) : impl_(std::make_unique<Impl>()) {
    validate_tp_config(config);
    impl_->config             = config;
    impl_->handle.rank        = config.rank;
    impl_->handle.world_size  = config.world_size;
    impl_->handle.layout      = impl_->layout;
    impl_->handle.dual_rail_threshold_bytes =
        static_cast<std::uint32_t>(config.dual_rail_threshold_bytes);

    if (config.world_size == 1) { return; }

    try {
        impl_->init_distributed();
    } catch (...) {
        impl_->shutdown_all();
        throw;
    }
}

RdmaTransport::~RdmaTransport() {
    if (impl_) { impl_->shutdown_all(); }
}

const TpConfig& RdmaTransport::config() const noexcept { return impl_->config; }

int RdmaTransport::rank() const noexcept { return impl_->config.rank; }

int RdmaTransport::world_size() const noexcept { return impl_->config.world_size; }

bool RdmaTransport::is_distributed() const noexcept { return impl_->config.world_size > 1; }

bool RdmaTransport::dual_rail_active() const noexcept { return impl_->dual_rail_active; }

const SlabLayout& RdmaTransport::layout() const noexcept { return impl_->layout; }

DeviceCommHandle RdmaTransport::device_handle() const noexcept { return impl_->handle; }

void* RdmaTransport::device_tx_buf(std::uint32_t slot) const {
    if (!is_valid_slot(slot)) {
        throw std::out_of_range("RdmaTransport::device_tx_buf: invalid slot " +
                                std::to_string(slot));
    }
    if (impl_->slab_device == nullptr) { return nullptr; }
    return impl_->handle.tx_buf(slot);
}

void* RdmaTransport::device_rx_buf(std::uint32_t slot) const {
    if (!is_valid_slot(slot)) {
        throw std::out_of_range("RdmaTransport::device_rx_buf: invalid slot " +
                                std::to_string(slot));
    }
    if (impl_->slab_device == nullptr) { return nullptr; }
    return impl_->handle.rx_buf(slot);
}

void* RdmaTransport::host_tx_buf(std::uint32_t slot) const {
    if (!is_valid_slot(slot)) {
        throw std::out_of_range("RdmaTransport::host_tx_buf: invalid slot " +
                                std::to_string(slot));
    }
    if (impl_->slab_host == nullptr) { return nullptr; }
    return static_cast<std::uint8_t*>(impl_->slab_host) + impl_->layout.tx_offset(slot);
}

void* RdmaTransport::host_rx_buf(std::uint32_t slot) const {
    if (!is_valid_slot(slot)) {
        throw std::out_of_range("RdmaTransport::host_rx_buf: invalid slot " +
                                std::to_string(slot));
    }
    if (impl_->slab_host == nullptr) { return nullptr; }
    return static_cast<std::uint8_t*>(impl_->slab_host) + impl_->layout.rx_offset(slot);
}

std::uint64_t RdmaTransport::posted_proxy_seq() const noexcept {
    return impl_->posted_proxy_seq.load(std::memory_order_acquire);
}

std::uint64_t RdmaTransport::device_ar_seq() const noexcept {
    if (impl_->slab_host == nullptr) { return 0; }
    const auto* st = reinterpret_cast<const DeviceSeqState*>(
        static_cast<const std::uint8_t*>(impl_->slab_host) + impl_->layout.seq_state_offset);
    return __atomic_load_n(&st->ar_seq, __ATOMIC_ACQUIRE);
}

bool RdmaTransport::has_fatal_error() const noexcept {
    return impl_->fatal_error.load(std::memory_order_acquire);
}

std::string RdmaTransport::fatal_error_message() const {
    std::lock_guard<std::mutex> lock(impl_->fatal_mu);
    return impl_->fatal_msg;
}

void RdmaTransport::send_control(const void* data, std::size_t bytes) {
    if (bytes == 0) { return; }
    if (impl_->config.world_size <= 1 || impl_->peer_fd < 0) {
        throw std::logic_error("RdmaTransport::send_control requires world_size == 2");
    }
    send_all(impl_->peer_fd, data, bytes);
}

void RdmaTransport::recv_control(void* data, std::size_t bytes) {
    if (bytes == 0) { return; }
    if (impl_->config.world_size <= 1 || impl_->peer_fd < 0) {
        throw std::logic_error("RdmaTransport::recv_control requires world_size == 2");
    }
    recv_all(impl_->peer_fd, data, bytes);
}

void RdmaTransport::barrier() { impl_->oob_barrier(); }

void RdmaTransport::tick_idle_heartbeat() {
    impl_->idle_heartbeat.tick(impl_->peer_fd, IdleHeartbeat::Clock::now());
}

void RdmaTransport::reply_idle_heartbeat() {
    IdleHeartbeat::reply(impl_->peer_fd);
}

void RdmaTransport::abort_control() noexcept {
    if (!impl_) { return; }
    impl_->stop_flag.store(true, std::memory_order_release);
    std::lock_guard lock(impl_->peer_close_mu);
    if (impl_->peer_fd >= 0) { ::shutdown(impl_->peer_fd, SHUT_RDWR); }
}

void RdmaTransport::shutdown() noexcept {
    if (impl_) { impl_->shutdown_all(); }
}

} // namespace qwengine::comm
