//! Cluster state held by the daemon, and the shared handle every connection
//! thread works through. All state is soft: it is rebuilt from registrations,
//! never persisted.

use std::collections::HashMap;
use std::io::Write;
use std::net::TcpStream;
#[cfg(unix)]
use std::os::fd::{AsRawFd, RawFd};
use std::sync::{Arc, Condvar, Mutex};

use serde_json::{json, Value};

use crate::proto::{write_frame, Frame, Msg};

pub type ClientId = String;
pub type AgentId = String;
pub type ActorId = String;
pub type PgId = String;
pub type RefId = String;
pub type NodeId = String;

/// A cloneable, lock-per-write handle to one peer's socket. Reads happen only
/// on that connection's own reader thread. Writes come from anywhere.
#[derive(Clone)]
pub struct FrameWriter {
    inner: Arc<Mutex<TcpStream>>,
    /// The socket in `inner`, which lives as long as any clone of this.
    #[cfg(unix)]
    fd: RawFd,
    /// Windows has no fd to shut down by number. A second handle to the same
    /// socket stands in for it. None when the duplicate failed.
    #[cfg(windows)]
    dup: Option<Arc<TcpStream>>,
}

impl FrameWriter {
    pub fn new(stream: TcpStream) -> Self {
        FrameWriter {
            #[cfg(unix)]
            fd: stream.as_raw_fd(),
            #[cfg(windows)]
            dup: stream.try_clone().ok().map(Arc::new),
            inner: Arc::new(Mutex::new(stream)),
        }
    }

    /// A failed write shuts the socket. A frame cut short leaves the stream
    /// unframed, and a timed-out write means the peer stopped reading.
    pub fn send(&self, msg: Msg, req: u64, payload: &[u8]) -> std::io::Result<()> {
        let mut s = self.inner.lock().unwrap();
        let r = write_frame(&mut *s, &Frame::new(req, msg), payload);
        if r.is_err() {
            let _ = s.shutdown(std::net::Shutdown::Both);
        }
        r
    }

    /// Writes that make no progress for `d` fail, and the socket shuts.
    pub fn set_write_timeout(&self, d: std::time::Duration) {
        let _ = self.inner.lock().unwrap().set_write_timeout(Some(d));
    }

    /// Callable with the state lock held. It skips the write lock, which a
    /// send to a peer whose kernel advertises a zero window holds forever,
    /// and shutting the socket ends that send.
    pub fn shutdown(&self) {
        #[cfg(unix)]
        unsafe {
            libc::shutdown(self.fd, libc::SHUT_RDWR);
        }
        #[cfg(windows)]
        if let Some(dup) = &self.dup {
            let _ = dup.shutdown(std::net::Shutdown::Both);
        }
    }

    /// True when both writers wrap the same underlying socket.
    pub fn same_socket(a: &FrameWriter, b: &FrameWriter) -> bool {
        Arc::ptr_eq(&a.inner, &b.inner)
    }
}

/// Same idea for unix sockets (agent -> actor host).
#[cfg(unix)]
#[derive(Clone)]
pub struct UnixFrameWriter {
    inner: Arc<Mutex<std::os::unix::net::UnixStream>>,
}

#[cfg(unix)]
impl UnixFrameWriter {
    pub fn new(stream: std::os::unix::net::UnixStream) -> Self {
        UnixFrameWriter {
            inner: Arc::new(Mutex::new(stream)),
        }
    }

    pub fn send(&self, msg: Msg, req: u64, payload: &[u8]) -> std::io::Result<()> {
        let mut s = self.inner.lock().unwrap();
        write_frame(&mut *s, &Frame::new(req, msg), payload)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ActorState {
    Spawning,
    Running,
    /// `at_ms` is when this daemon recorded the death, which the agent
    /// give-up path puts a degrade window after the process actually went.
    /// It is what `sweep_history` ages.
    Dead {
        reason: String,
        at_ms: u64,
    },
}

pub struct ActorInfo {
    pub id: ActorId,
    pub name: String,
    pub group: String,
    pub agent: AgentId,
    pub node_id: NodeId,
    pub gpu_ids: Vec<u32>,
    pub owner: ClientId,
    pub state: ActorState,
    pub pid: Option<u32>,
    /// Calls held while the agent link is down (the degrade window), sent in
    /// arrival order when the agent re-registers.
    pub queued_calls: Vec<QueuedCall>,
}

/// A held call: (ref_id, method, payload).
pub type QueuedCall = (RefId, String, Vec<u8>);

pub struct AgentInfo {
    pub id: AgentId,
    pub group: String,
    pub node_id: NodeId,
    pub node_ip: String,
    /// What this box is. A count cannot describe a heterogeneous node, so
    /// the agent reports every device it may bind.
    pub machine: crate::proto::Machine,
    pub container: String,
    pub pid: u32,
    /// Announced service endpoints ("openai", "mcp"). Stored and
    /// republished verbatim for mentatd-serve, which resolves an empty
    /// `host` against this node's addresses. The daemon does not: only the
    /// router knows which links it shares with this node.
    pub services: std::collections::BTreeMap<String, crate::proto::Service>,
    /// Diagnostic strings from the registration. See `crate::meta`.
    pub meta: std::collections::BTreeMap<String, String>,
    pub writer: FrameWriter,
    pub alive: bool,
    /// When the agent link EOFed (degrade window start). None while
    /// connected, and cleared again once the give-up threshold has fired.
    pub lost_at_ms: Option<u64>,
    /// The degrade event has been emitted for the current outage.
    pub degraded: bool,
    /// When the link went, kept through the give-up so the row can be aged
    /// out. None while connected. `lost_at_ms` is cleared at give-up, since
    /// it drives the degrade window, and this one is not.
    pub gone_since_ms: Option<u64>,
    /// Registration order. Placement uses it for a deterministic bundle
    /// order.
    pub seq: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum PgState {
    Pending,
    Created,
    Removed,
}

#[derive(Debug, Clone)]
pub struct BundleAssignment {
    pub agent: AgentId,
    pub node_id: NodeId,
    pub gpu_ids: Vec<u32>,
    /// Extra variables for the rank's environment. For a ring or line
    /// claim, they name the rank's neighbours.
    pub env: std::collections::BTreeMap<String, String>,
}

pub struct PgInfo {
    pub id: PgId,
    pub group: String,
    pub owner: ClientId,
    pub bundles: Vec<u32>,
    pub strategy: String,
    pub assignment: Vec<Option<BundleAssignment>>,
    pub state: PgState,
    pub created_ms: u64,
    /// Why a Removed pg failed (pending timeout etc.); surfaced as the
    /// RayActorError reason when the driver gets the ready ref.
    pub fail_reason: Option<String>,
    /// The claim whose nodes this group was placed inside, empty when it
    /// was placed from the whole cluster.
    pub claim: String,
    /// The fabric island this group was placed inside, when placement had
    /// to pick one. None for a single-bundle group, a group that fits a
    /// single node, and a cluster without islands.
    pub island: Option<crate::island::Island>,
    /// Why the last placement attempt failed. The pending timeout reports
    /// it.
    pub pending_reason: Option<String>,
    /// When the group became Removed, which is what `sweep_history` ages.
    pub removed_ms: Option<u64>,
}

pub enum RefState {
    Pending,
    Ready { ok: bool, payload: Vec<u8> },
    ActorDied { reason: String },
}

pub struct RefInfo {
    pub state: RefState,
    pub actor: Option<ActorId>,
    pub owner: ClientId,
    pub method: String,
    pub created_ms: u64,
    /// Set once the slow-call sweeper has complained about this ref.
    pub warned: bool,
}

pub struct ClientInfo {
    pub id: ClientId,
    pub group: String,
    /// "driver" or "cli", as `hello` reported it. The snapshot's `clients`
    /// row shows it, so an operator can tell a rank from a `mentatd status`.
    pub kind: String,
    pub node_id: NodeId,
    pub has_session: bool,
}

/// A named placement, held by everyone who claimed it.
///
/// The name is the reservation. Every holder of one name gets the answer the
/// first claim produced, so ranks starting independently agree on their node
/// set without a coordinator between them. A claim ends when its last holder
/// goes, which is what makes a driver that dies give its nodes back.
pub struct ClaimInfo {
    /// The request this was solved for, in canonical form. A second claim
    /// with a different shape is refused as `shape_conflict`.
    pub shape: serde_json::Value,
    /// The answer, returned verbatim to every later holder.
    pub view: serde_json::Value,
    /// Bumped on each solve. The counter belongs to one head and restarts
    /// with it, so `claim_ok` reports the head beside it and a holder
    /// compares the pair.
    pub generation: u64,
    pub holders: std::collections::BTreeSet<ClientId>,
}

#[derive(Default)]
pub struct Counters {
    pub actors_spawned: u64,
    pub actor_exits_clean: u64,
    pub actor_exits_signal: u64,
    pub actor_exits_error: u64,
    pub calls_total: u64,
    pub clients_total: u64,
    pub agents_registered: u64,
    /// Connections piped to the head.
    pub relayed: u64,
}

/// One entry of an event's `patch`: where in the snapshot to store a row.
///
/// `at` is an array of keys, because a group name or an id may hold any
/// character, a separator included. An entry without `value` removes the
/// path.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Patch {
    pub at: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub value: Option<Value>,
}

impl Patch {
    pub fn set(at: &[&str], value: Value) -> Patch {
        Patch {
            at: at.iter().map(|s| s.to_string()).collect(),
            value: Some(value),
        }
    }

    pub fn remove(at: &[&str]) -> Patch {
        Patch {
            at: at.iter().map(|s| s.to_string()).collect(),
            value: None,
        }
    }
}

/// One probed (local address -> peer address) pair.
///
/// Reachability is a property of the pair. The same peer address replies
/// from one of this node's links and refuses from another, which is why the
/// prober binds a local address before connecting and why this table is two
/// levels deep.
#[derive(Clone)]
pub struct PairProbe {
    pub ok: bool,
    /// Round trip of the last successful probe: connect, frame, reply.
    pub rtt_ms: u64,
    /// When the pair last replied, or null if it never has.
    pub last_ok_ms: Option<u64>,
    /// Why the last attempt failed. Empty while ok.
    pub error: String,
    /// For a fabric pair that answered: the MAC in the ARP entry for the
    /// remote address on the local interface. That MAC belongs to the box
    /// at the other end of the cable.
    pub neighbour_mac: Option<String>,
    /// True when `neighbour_mac` is the peer's own MAC for the remote
    /// address. False when another box answered for it and forwards the
    /// traffic. None when either MAC is unknown.
    pub direct: Option<bool>,
}

/// Probed pairs, keyed local address then remote address. An address pair
/// with no entry has not been tried yet. A pair that failed has an entry.
pub type ProbeTable =
    std::collections::BTreeMap<String, std::collections::BTreeMap<String, PairProbe>>;

pub struct PeerInfo {
    pub node_id: NodeId,
    /// This daemon dialed the link that is up. See mesh::register_peer.
    pub outbound: bool,
    pub node_ip: String,
    /// The address this link actually uses: the socket's peer address
    /// inbound, the address we dialed outbound. node_ip is what the peer
    /// calls itself, which on a multi-homed box is a subnet a third party
    /// may not route to. This one held a working connection.
    pub link_ip: String,
    /// Every address the peer reports it listens on, for a consumer that can
    /// reach none of node_ip or link_ip.
    pub addrs: Vec<String>,
    /// Operator tags per address. Read here for one purpose: an `rdma` tag
    /// on both ends of a probe-ok pair is what makes two nodes fabric
    /// neighbours (see island::islands).
    pub addr_tags: std::collections::BTreeMap<String, Vec<String>>,
    /// The interface each address sits on, where the peer knew one.
    pub addr_ifaces: std::collections::BTreeMap<String, String>,
    /// The MAC of each address's interface, from the peer's status pushes.
    pub addr_macs: std::collections::BTreeMap<String, String>,
    /// Every NIC's MAC, from the peer's status pushes. A claim may name the
    /// peer by any of them.
    pub macs: Vec<String>,
    /// What probing this peer has found, keyed local then remote address.
    pub probe_pairs: ProbeTable,
    /// Local fabric addresses whose probes reached this peer on two or more
    /// of its interfaces. One cable ends at one interface, so the far box
    /// answered for an address on another port. Logged once per change.
    pub ambiguous_ports: std::collections::BTreeSet<String>,
    pub control_port: u16,
    pub http_port: u16,
    pub writer: FrameWriter,
    pub alive: bool,
    pub last_seen_ms: u64,
    /// When the link was declared gone, or null while alive. A dead row is
    /// kept this long past it for an operator to see, then dropped.
    pub dead_since_ms: Option<u64>,
    /// The staleness warning has fired for the current silence.
    pub stale: bool,
    pub last_status: Value,
}

pub struct State {
    pub node_id: NodeId,
    pub node_ip: String,
    pub hostname: String,
    pub control_addr: String,
    /// The port half of `control_addr`. The mesh hello sends it, and a peer
    /// dials each of this node's addresses on it.
    pub control_port: u16,
    /// This daemon's own HTTP side-port, echoed on PeerHelloOk so the
    /// dialing side records full membership.
    pub http_port: u16,
    /// Mesh view. Key is the peer's node_id.
    pub peers: HashMap<NodeId, PeerInfo>,
    /// Control addresses a connector thread is dialing: the seed list plus
    /// whatever discovery added. One connector per address.
    pub dialing: std::collections::BTreeSet<String>,
    /// Fabric islands and the nodes that claim one, committed after the
    /// island hold-down. A group none of whose nodes are tagged is placed
    /// without the constraint, so a deployment that has not opted in keeps
    /// placing exactly as it did before islands existed.
    pub fabrics: crate::island::Fabrics,
    /// The elected head, empty until the first election settles. Every
    /// agent and driver connection is relayed to it, so it holds every
    /// group. mesh::elector has the rule.
    pub head_node_id: NodeId,
    pub head_generation: u64,
    /// When this daemon last became head, or None while another daemon is.
    /// Until MENTAT_AGENT_DEAD_AFTER_MS past it, agents are still arriving
    /// with the refs they hold.
    pub head_since_ms: Option<u64>,
    pub agents: HashMap<AgentId, AgentInfo>,
    pub actors: HashMap<ActorId, ActorInfo>,
    pub pgs: HashMap<PgId, PgInfo>,
    pub refs: HashMap<RefId, RefInfo>,
    pub clients: HashMap<ClientId, ClientInfo>,
    /// Every open client socket, so a head change can close them all.
    pub client_links: Vec<(ClientId, FrameWriter)>,
    /// Named placements, keyed by group then name. Only the head fills
    /// this in. A claim name belongs to its group, so two groups that pick
    /// one name hold two claims.
    pub claims: std::collections::BTreeMap<(String, String), ClaimInfo>,
    pub claim_generation: u64,
    /// Agent ids already logged as misfiled. A container retries every few
    /// seconds, and this logs it once. The refusal repeats each time.
    pub misfiled_warned: std::collections::BTreeSet<String>,
    /// Clients whose reap waits out MENTAT_SESSION_REAP_GRACE_MS, each with
    /// the token of its latest disconnect. Their actors stay up for the
    /// grace, and a new driver session leaves them. A timer reaps only if its
    /// token is still the one stored, so the grace runs from the latest
    /// disconnect.
    pub reap_pending: std::collections::BTreeMap<ClientId, u64>,
    pub next_reap: u64,
    pub next_seq: u64,
    pub next_ref: u64,
    pub counters: Counters,
    pub next_event_seq: u64,
    /// This process's identifier, in the snapshot and in every announcement.
    /// Event `seq` restarts with the process, and a new `boot_id` marks the
    /// restart.
    pub boot_id: String,
    /// Live WebSocket subscribers get every new event pushed.
    pub event_subs: Vec<std::sync::mpsc::Sender<String>>,
    /// What local processes publish about this node through
    /// `PUT /records/<name>`. The snapshot carries it to every peer.
    pub records: std::collections::BTreeMap<String, Value>,
    /// When each record name last changed, for the rate limit in http.rs.
    pub records_changed: HashMap<String, std::time::Instant>,
}

pub struct Shared {
    pub st: Mutex<State>,
    /// One condvar for everything that blocks (get/wait/pg-ready). At this
    /// scale a broadcast wakeup is simpler than per-ref parking.
    pub cv: Condvar,
}

pub type SharedRef = Arc<Shared>;

impl State {
    pub fn new(node_ip: String, hostname: String, control_addr: String) -> Self {
        let node_id = daemon_node_id(&node_ip);
        State {
            head_node_id: String::new(),
            head_generation: 0,
            head_since_ms: None,
            fabrics: crate::island::Fabrics::default(),
            peers: HashMap::new(),
            dialing: std::collections::BTreeSet::new(),
            node_id,
            node_ip,
            hostname,
            control_port: control_addr
                .rsplit_once(':')
                .and_then(|(_, p)| p.parse().ok())
                .unwrap_or(0),
            control_addr,
            http_port: 0,
            agents: HashMap::new(),
            actors: HashMap::new(),
            pgs: HashMap::new(),
            refs: HashMap::new(),
            clients: HashMap::new(),
            client_links: Vec::new(),
            claims: std::collections::BTreeMap::new(),
            claim_generation: 0,
            misfiled_warned: std::collections::BTreeSet::new(),
            reap_pending: std::collections::BTreeMap::new(),
            next_reap: 1,
            next_seq: 1,
            next_ref: 1,
            counters: Counters::default(),
            next_event_seq: 1,
            boot_id: mentat_common::secret::boot_id(),
            event_subs: Vec::new(),
            records: std::collections::BTreeMap::new(),
            records_changed: HashMap::new(),
        }
    }

    pub fn seq(&mut self) -> u64 {
        let s = self.next_seq;
        self.next_seq += 1;
        s
    }

    pub fn new_ref_id(&mut self, actor: &ActorId) -> RefId {
        let r = self.next_ref;
        self.next_ref += 1;
        format!("{actor}:{r}")
    }

    /// Record a locally-originated event: push to live subscribers and
    /// replicate to mesh peers (who deliver to their subscribers only --
    /// events are never re-forwarded).
    ///
    /// `patch` holds paths into the snapshot and the rows to store there, so
    /// an event reuses the snapshot's shapes. `why` is free text for a log.
    pub fn emit_patch(&mut self, kind: &str, patch: Vec<Patch>, why: &str) {
        let mut fields = json!({ "patch": patch });
        if !why.is_empty() {
            fields["why"] = why.into();
        }
        self.emit(kind, fields);
    }

    /// Like `emit_patch`, for a change each daemon derives on its own from
    /// what the mesh already carries, such as a peer's records from its
    /// push. It goes to this daemon's subscribers only, since replicating it
    /// would send every peer's copy of it to every other peer.
    pub fn emit_patch_local(&mut self, kind: &str, patch: Vec<Patch>, why: &str) {
        let mut fields = json!({ "patch": patch });
        if !why.is_empty() {
            fields["why"] = why.into();
        }
        self.emit_to(kind, fields, false);
    }

    pub fn emit(&mut self, kind: &str, fields: Value) {
        self.emit_to(kind, fields, true);
    }

    fn emit_to(&mut self, kind: &str, fields: Value, replicate: bool) {
        let seq = self.next_event_seq;
        self.next_event_seq += 1;
        let ts_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let mut data =
            json!({ "type": kind, "seq": seq, "ts_ms": ts_ms as u64, "node": self.node_id });
        if let (Some(obj), Some(f)) = (data.as_object_mut(), fields.as_object()) {
            for (k, v) in f {
                obj.insert(k.clone(), v.clone());
            }
        }
        let line = data.to_string();
        mentat_common::logfmt::log("event", &[("data", line.clone())]);
        self.event_subs.retain(|tx| tx.send(line.clone()).is_ok());
        for peer in self.peers.values().filter(|_| replicate) {
            if peer.alive {
                let _ = peer.writer.send(
                    crate::proto::Msg::PeerEvent {
                        event: data.clone(),
                    },
                    0,
                    &[],
                );
            }
        }
    }

    /// Deliver a peer's replicated event to local subscribers.
    pub fn deliver_peer_event(&mut self, line: String) {
        self.event_subs.retain(|tx| tx.send(line.clone()).is_ok());
    }

    /// A node's name for an operator: this box's hostname, a peer's or
    /// agent's IP, the IP inside an IP-built id, or the id itself.
    pub fn node_label(&self, node_id: &str) -> String {
        if node_id == self.node_id {
            return self.hostname.clone();
        }
        if let Some(p) = self.peers.get(node_id) {
            return p.node_ip.clone();
        }
        if let Some(a) = self.agents.values().find(|a| a.node_id == node_id) {
            return a.node_ip.clone();
        }
        node_ip_of(node_id).unwrap_or_else(|| node_id.to_string())
    }

    /// GPUs of one agent not reserved by any live placement-group bundle.
    pub fn free_gpus_of(&self, agent_id: &AgentId) -> Vec<u32> {
        let Some(agent) = self.agents.get(agent_id) else {
            return Vec::new();
        };
        let mut free: Vec<u32> = agent.machine.gpus.iter().map(|g| g.index).collect();
        for pg in self.pgs.values() {
            if pg.state == PgState::Removed {
                continue;
            }
            for b in pg.assignment.iter().flatten() {
                if &b.agent == agent_id {
                    free.retain(|g| !b.gpu_ids.contains(g));
                }
            }
        }
        // A live actor holds its devices whatever became of the group that
        // placed it. An adopted actor outlives its placement group, which a
        // head change removes, and its ranks are still running.
        for a in self.actors.values() {
            if &a.agent == agent_id && !matches!(a.state, ActorState::Dead { .. }) {
                free.retain(|g| !a.gpu_ids.contains(g));
            }
        }
        free
    }
}

/// Whether `ip` is a loopback address, which every box holds.
pub fn is_loopback(ip: &str) -> bool {
    ip.parse::<std::net::IpAddr>()
        .map(|a| a.is_loopback())
        .unwrap_or(false)
}

/// The kind of address a node id is built from. The id is
/// `mentat:<hex>[:<suffix>]`, with the address's raw bytes in hex and the
/// kind in the suffix: none (or `ip4`) for an IPv4 address, `ip6` and
/// `mac`. Kinds sort in this order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum IdKind {
    Ip4,
    Ip6,
    Mac,
}

impl IdKind {
    fn bytes(self) -> usize {
        match self {
            IdKind::Ip4 => 4,
            IdKind::Ip6 => 16,
            IdKind::Mac => 6,
        }
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// The node id for a cluster IP, or None for text that is not an IP
/// address. `node_ip_of` reverses it. vLLM compares node ids for equality
/// and uses them as dict keys, so any shape works there.
pub fn node_id_for(ip: &str) -> Option<NodeId> {
    Some(match ip.parse::<std::net::IpAddr>().ok()? {
        std::net::IpAddr::V4(a) => format!("mentat:{}", hex(&a.octets())),
        std::net::IpAddr::V6(a) => format!("mentat:{}:ip6", hex(&a.octets())),
    })
}

/// The node id for a NIC's MAC, in any separator and case.
pub fn node_id_for_mac(mac: &str) -> NodeId {
    let mac: String = mac
        .chars()
        .filter(char::is_ascii_hexdigit)
        .map(|c| c.to_ascii_lowercase())
        .collect();
    format!("mentat:{mac}:mac")
}

/// A daemon's own node id. The MAC of the interface holding `ip` survives a
/// renumbering, so claim views, rank order and the head election stay put
/// when DHCP or an operator moves the address. An address on no local NIC
/// (the test net's pretend ones) or a NIC without a MAC keeps the IP id.
/// `run` refuses a node ip that is not an IP address.
pub fn daemon_node_id(ip: &str) -> NodeId {
    match crate::announce::mac_of(ip) {
        Some(mac) => node_id_for_mac(&mac),
        None => node_id_for(ip).expect("the daemon checks its node ip is an IP address"),
    }
}

/// A node id's kind and hex, or None for a string not in the form
/// `node_id_for` and `node_id_for_mac` write.
pub fn parse_node_id(id: &str) -> Option<(IdKind, &str)> {
    let rest = id.strip_prefix("mentat:")?;
    let (hex, kind) = match rest.split_once(':') {
        None => (rest, IdKind::Ip4),
        Some((h, "ip4")) => (h, IdKind::Ip4),
        Some((h, "ip6")) => (h, IdKind::Ip6),
        Some((h, "mac")) => (h, IdKind::Mac),
        Some(_) => return None,
    };
    let lower_hex = hex
        .bytes()
        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
    (lower_hex && hex.len() == 2 * kind.bytes()).then_some((kind, hex))
}

// To be removed when moving to protocol 1
/// Whether `id` is a node id as 0.27.0 and earlier built it: hex of the text
/// "mentat:<ip>", zero-padded to 56 characters.
pub fn is_legacy_id(id: &str) -> bool {
    id.len() == 56
        && id.starts_with("6d656e7461743a")
        && id
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// The order node ids are compared in wherever the lower one wins: the
/// head election and the link tie-break. Every IPv4 id comes before every
/// IPv6 id, and those before every MAC id. Within a kind the hex decides.
/// A string in no known form comes last.
pub fn node_id_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    let key = |id: &str| {
        // To be removed when moving to protocol 1
        // An old daemon compares ids as plain strings, so its ids sort below
        // every new one and it always votes for an old id. Ranking old ids
        // first, in plain string order, makes new daemons vote the same way.
        if is_legacy_id(id) {
            return (0, id.to_string());
        }
        match parse_node_id(id) {
            Some((kind, hex)) => (kind as u8 + 1, hex.to_string()),
            None => (u8::MAX, String::new()),
        }
    };
    key(a).cmp(&key(b)).then_with(|| a.cmp(b))
}

/// The IP a node id was built from, or None for a MAC id or a string in no
/// known form. Some views hold only the id, and an operator reads the
/// address more easily.
pub fn node_ip_of(node_id: &str) -> Option<String> {
    let (kind, hex) = parse_node_id(node_id)?;
    let bytes: Vec<u8> = (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).ok())
        .collect::<Option<_>>()?;
    match kind {
        IdKind::Ip4 => Some(std::net::Ipv4Addr::from(<[u8; 4]>::try_from(bytes).ok()?).to_string()),
        IdKind::Ip6 => {
            Some(std::net::Ipv6Addr::from(<[u8; 16]>::try_from(bytes).ok()?).to_string())
        }
        IdKind::Mac => None,
    }
}

/// Random 32-hex actor/pg/client ids, ray-shaped.
/// An actor id: `a:` and 32 hex characters.
pub fn new_actor_id() -> String {
    format!("a:{}", random_hex_id())
}

/// A placement group id: `p:` and 32 hex characters. It is also the handle
/// `ref_get` resolves once the group is CREATED.
pub fn new_pg_id() -> String {
    format!("p:{}", random_hex_id())
}

#[cfg(unix)]
pub fn random_hex_id() -> String {
    let mut buf = [0u8; 16];
    // /dev/urandom exists on both macOS and Linux. A failure here means the
    // OS is broken enough that aborting is correct.
    let mut f = std::fs::File::open("/dev/urandom").expect("open /dev/urandom");
    std::io::Read::read_exact(&mut f, &mut buf).expect("read /dev/urandom");
    buf.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(windows)]
pub fn random_hex_id() -> String {
    let mut buf = [0u8; 16];
    getrandom::getrandom(&mut buf).expect("os rng");
    buf.iter().map(|b| format!("{b:02x}")).collect()
}

/// Best-effort local IP discovery: the address a UDP socket would use to
/// reach the given destination (no packets are sent).
pub fn local_ip_toward(dest: &str) -> Option<String> {
    let sock = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    sock.connect(dest).ok()?;
    Some(sock.local_addr().ok()?.ip().to_string())
}

pub fn now_ms_u64() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Write a small JSON file atomically (tmp + rename).
pub fn write_json_file(path: &str, value: &Value) -> std::io::Result<()> {
    if let Some(parent) = std::path::Path::new(path).parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = format!("{path}.tmp");
    let mut f = std::fs::File::create(&tmp)?;
    f.write_all(value.to_string().as_bytes())?;
    f.flush()?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::mpsc;
    use std::time::Duration;

    /// A writer to a peer that accepts the connection and never reads.
    fn stalled_peer() -> (FrameWriter, TcpStream) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let s = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let (held, _) = l.accept().unwrap();
        (FrameWriter::new(s), held)
    }

    fn big_send(w: &FrameWriter) -> mpsc::Receiver<std::io::Result<()>> {
        let (tx, rx) = mpsc::channel();
        let w = w.clone();
        std::thread::spawn(move || {
            let _ = tx.send(w.send(Msg::Ping, 0, &vec![0u8; 64 << 20]));
        });
        rx
    }

    #[test]
    fn ids_hold_the_address_bytes_and_their_kind() {
        assert_eq!(node_id_for("10.0.0.1").unwrap(), "mentat:0a000001");
        assert_eq!(
            node_id_for("fe80::1").unwrap(),
            "mentat:fe800000000000000000000000000001:ip6"
        );
        assert_eq!(
            node_id_for_mac("AA-BB-cc:dd:ee:01"),
            "mentat:aabbccddee01:mac"
        );
        assert_eq!(node_id_for("box-a"), None);
    }

    #[test]
    fn an_id_reads_back_to_its_ip_and_a_mac_id_to_none() {
        for ip in ["10.0.0.1", "fe80::1"] {
            assert_eq!(node_ip_of(&node_id_for(ip).unwrap()).as_deref(), Some(ip));
        }
        assert_eq!(
            node_ip_of("mentat:0a000001:ip4").as_deref(),
            Some("10.0.0.1")
        );
        assert_eq!(node_ip_of(&node_id_for_mac("aa:bb:cc:dd:ee:01")), None);
        for bad in [
            "mentat:0a0000",
            "mentat:0A000001",
            "mentat:0a000001:ip6",
            "mentat:aabbccddee01:eth",
            "nA",
        ] {
            assert_eq!(parse_node_id(bad), None, "{bad}");
        }
    }

    #[test]
    fn ip4_ids_sort_before_ip6_before_mac_whatever_the_hex() {
        let mut ids = vec![
            node_id_for_mac("00:00:00:00:00:01"),
            "nA".to_string(),
            node_id_for("::1").unwrap(),
            node_id_for("255.0.0.2").unwrap(),
            node_id_for("1.0.0.1").unwrap(),
        ];
        ids.sort_by(|a, b| node_id_cmp(a, b));
        assert_eq!(
            ids,
            [
                "mentat:01000001",
                "mentat:ff000002",
                "mentat:00000000000000000000000000000001:ip6",
                "mentat:000000000001:mac",
                "nA",
            ]
        );
    }

    /// What 0.27.0 called the box at 10.0.0.9.
    const LEGACY_ID: &str = "6d656e7461743a31302e302e302e3900000000000000000000000000";

    #[test]
    fn an_old_id_is_recognised_and_sorts_before_every_new_one() {
        assert!(is_legacy_id(LEGACY_ID));
        assert!(!is_legacy_id(&LEGACY_ID[..54]));
        assert!(!is_legacy_id(&node_id_for("10.0.0.9").unwrap()));
        let mut ids = [
            node_id_for_mac("00:00:00:00:00:01"),
            node_id_for("0.0.0.1").unwrap(),
            LEGACY_ID.to_string(),
        ];
        ids.sort_by(|a, b| node_id_cmp(a, b));
        assert_eq!(ids[0], LEGACY_ID);
        assert_eq!(ids[1], "mentat:00000001");
    }

    #[test]
    fn an_address_on_no_local_nic_keeps_the_ip_id() {
        for ip in ["10.255.255.254", "127.0.0.1"] {
            assert_eq!(Some(daemon_node_id(ip)), node_id_for(ip));
        }
    }

    // Regression: the staleness sweeper froze the daemon, state lock held,
    // waiting on the write lock of a send stuck on a zero window.
    #[test]
    fn shutdown_ends_a_stuck_send_without_waiting_for_it() {
        let (w, _held) = stalled_peer();
        let sent = big_send(&w);
        std::thread::sleep(Duration::from_millis(300));
        assert!(sent.try_recv().is_err(), "the send should be stuck");
        let (tx, shut) = mpsc::channel();
        let w2 = w.clone();
        std::thread::spawn(move || {
            w2.shutdown();
            let _ = tx.send(());
        });
        shut.recv_timeout(Duration::from_secs(5))
            .expect("shutdown waited for the stuck send");
        let r = sent
            .recv_timeout(Duration::from_secs(5))
            .expect("send still stuck");
        assert!(r.is_err());
    }

    #[test]
    fn a_timed_out_send_shuts_the_socket() {
        let (w, _held) = stalled_peer();
        w.set_write_timeout(Duration::from_millis(200));
        let r = big_send(&w)
            .recv_timeout(Duration::from_secs(10))
            .expect("the write timeout did not fire");
        assert!(r.is_err());
        assert!(w.send(Msg::Ping, 0, &[]).is_err());
    }
}
