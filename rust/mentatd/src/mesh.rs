//! The daemon mesh: persistent links between mentatd instances, head
//! election, snapshot exchange, and event replication.
//!
//! There is no consensus protocol. State is soft and is rebuilt from the
//! agents and drivers themselves, so the mesh only has to give every daemon
//! the same answer to one question: which daemon is the head. Every group
//! lives there, relayed by the daemon a container reached.

use std::collections::{BTreeMap, BTreeSet};
use std::io::BufReader;
use std::net::{TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

use serde_json::json;

use crate::config::cfg;
use crate::daemon::set_keepalive;
use crate::proto::{read_frame, Frame, Msg};
use crate::state::{is_loopback, now_ms_u64, FrameWriter, PairProbe, PeerInfo, SharedRef};
use mentat_common::logfmt::log;

pub fn start(shared: SharedRef, seeds: Vec<String>, control_port: u16, http_port: u16) {
    // A seed list shared across a fleet names the seed node itself, and that
    // entry is skipped. Announcements bring peers without a seed.
    let expects_peers =
        seeds.iter().any(|s| !names_self(s, control_port)) || crate::announce::port() != 0;
    for seed in seeds {
        dial(&shared, seed, control_port, http_port, false);
    }
    {
        let shared = shared.clone();
        std::thread::spawn(move || discoverer(shared, control_port, http_port));
    }
    {
        let shared = shared.clone();
        std::thread::spawn(move || elector(shared, expects_peers));
    }
    {
        let shared = shared.clone();
        std::thread::spawn(move || staleness_sweeper(shared));
    }
    {
        let shared = shared.clone();
        std::thread::spawn(move || prober(shared));
    }
    std::thread::spawn(move || status_pusher(shared));
}

/// Start a connector for one control address, unless one is already
/// running for it.
/// Dial one control address, unless a dial to it is already in flight.
///
/// `discovered` marks a target that came from somewhere other than the seed
/// list: a peer's published table, or an announcement.
pub fn dial(
    shared: &SharedRef,
    target: String,
    control_port: u16,
    http_port: u16,
    discovered: bool,
) {
    if !shared.st.lock().unwrap().dialing.insert(target.clone()) {
        return;
    }
    if discovered {
        log("peer_discovered", &[("control", target.clone())]);
    }
    let shared = shared.clone();
    std::thread::spawn(move || connector(shared, target, control_port, http_port, discovered));
}

/// Dial every control address the live peers publish in their status
/// pushes. One reachable seed then joins the whole mesh. Nodes that could
/// see only a hub would otherwise each elect themselves head when it went.
fn discoverer(shared: SharedRef, control_port: u16, http_port: u16) {
    loop {
        std::thread::sleep(Duration::from_secs(5));
        let targets: Vec<String> = {
            let st = shared.st.lock().unwrap();
            let mut out = Vec::new();
            for p in st.peers.values().filter(|p| p.alive) {
                for (id, q) in p.last_status["peers"].as_object().into_iter().flatten() {
                    if *id == st.node_id || st.peers.get(id).is_some_and(|x| x.alive) {
                        continue;
                    }
                    if !q["alive"].as_bool().unwrap_or(false) {
                        continue;
                    }
                    // A peer publishes the port it listens on and the
                    // addresses it listens at. Its own `node_ip` is the one
                    // it is filed under, so that is the address to dial.
                    if let (Some(ip), Some(port)) =
                        (q["node_ip"].as_str(), q["control_port"].as_u64())
                    {
                        if !ip.is_empty() && port != 0 {
                            out.push(format!("{ip}:{port}"));
                        }
                    }
                }
            }
            out
        };
        for t in targets {
            dial(&shared, t, control_port, http_port, true);
        }
    }
}

/// Keep one link to a peer alive, dialing the seed first and then every
/// other address the peer last announced, on the seed's port. Coverage is
/// judged by the node id learned on first contact, since a peer may be
/// dialed by an address it does not announce. A seed is dialed for the life
/// of the process, and a discovered target until its node is forgotten and
/// no live peer publishes it.
fn connector(shared: SharedRef, seed: String, control_port: u16, http_port: u16, discovered: bool) {
    let mut attempt: u64 = 0;
    let mut known_id: Option<String> = None;
    let mut uncovered_since: Option<Instant> = None;
    loop {
        let covered = {
            let st = shared.st.lock().unwrap();
            match &known_id {
                Some(id) => st.peers.get(id).map(|p| p.alive).unwrap_or(false),
                None => st
                    .peers
                    .values()
                    .any(|p| p.alive && format!("{}:{}", p.node_ip, p.control_port) == seed),
            }
        };
        if covered {
            uncovered_since = None;
        } else {
            let since = *uncovered_since.get_or_insert_with(Instant::now);
            if discovered && since.elapsed() > Duration::from_millis(cfg().history_keep_ms) {
                let published = {
                    let st = shared.st.lock().unwrap();
                    st.peers.values().filter(|p| p.alive).any(|p| {
                        p.last_status["peers"]
                            .as_object()
                            .into_iter()
                            .flatten()
                            .any(|(_, q)| {
                                match (q["node_ip"].as_str(), q["control_port"].as_u64()) {
                                    (Some(ip), Some(port)) => format!("{ip}:{port}") == *seed,
                                    _ => false,
                                }
                            })
                    })
                };
                if !published {
                    log("peer_dial_stopped", &[("control", seed.clone())]);
                    shared.st.lock().unwrap().dialing.remove(&seed);
                    return;
                }
            }
            attempt += 1;
            let mut last_err: Option<std::io::Error> = None;
            for target in dial_targets(&shared, &seed, known_id.as_deref()) {
                match try_connect(&shared, &target, control_port, http_port) {
                    Ok(peer_id) => {
                        if let Some(id) = peer_id {
                            known_id = Some(id);
                        }
                        last_err = None;
                        break;
                    }
                    Err(e) => last_err = Some(e),
                }
            }
            if let Some(e) = last_err {
                if attempt % 20 == 1 {
                    log(
                        "peer_connect_retry",
                        &[
                            ("seed", seed.clone()),
                            ("attempt", attempt.to_string()),
                            ("error", e.to_string()),
                        ],
                    );
                }
            }
        }
        std::thread::sleep(Duration::from_secs(3));
    }
}

/// The seed, then every address its node last announced on the seed's
/// port. The node is found by id, or by the seed among its addresses.
fn dial_targets(shared: &SharedRef, seed: &str, known_id: Option<&str>) -> Vec<String> {
    let mut out = vec![seed.to_string()];
    let (host, port) = match seed.rsplit_once(':') {
        Some((h, p)) => (h.to_string(), p.to_string()),
        None => return out,
    };
    let st = shared.st.lock().unwrap();
    let peer = match known_id {
        Some(id) => st.peers.get(id),
        None => st.peers.values().find(|p| {
            format!("{}:{}", p.node_ip, p.control_port) == seed || p.addrs.contains(&host)
        }),
    };
    if let Some(p) = peer {
        for a in p.addrs.iter().filter(|a| !is_loopback(a)) {
            let t = format!("{a}:{port}");
            if !out.contains(&t) {
                out.push(t);
            }
        }
    }
    out
}

/// Returns the peer's node id on contact (whether or not this link was kept).
fn try_connect(
    shared: &SharedRef,
    seed: &str,
    control_port: u16,
    http_port: u16,
) -> std::io::Result<Option<String>> {
    // A dropped SYN would hold this connector for the kernel's retry
    // schedule, minutes during which the peer's other addresses go untried.
    let dial = match crate::testnet::load() {
        Some(net) => {
            let host = seed.rsplit_once(':').map(|(h, _)| h).unwrap_or(seed);
            if !net.link_up(&crate::announce::local_addrs(), host) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::NotConnected,
                    format!("{host} is cut (MENTAT_TEST_NET)"),
                ));
            }
            net.real(host).unwrap_or_else(|| seed.to_string())
        }
        None => seed.to_string(),
    };
    let addr = dial
        .to_socket_addrs()?
        .next()
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "no address"))?;
    let stream = TcpStream::connect_timeout(
        &addr,
        Duration::from_millis(cfg().probe_timeout_ms.max(500)),
    )?;
    set_keepalive(&stream);
    let writer = FrameWriter::new(stream.try_clone()?);
    let mut reader = BufReader::new(stream);

    let (my_id, my_ip) = {
        let st = shared.st.lock().unwrap();
        (st.node_id.clone(), st.node_ip.clone())
    };
    writer.send(
        Msg::PeerHello {
            proto: crate::proto::proto(),
            node_id: my_id.clone(),
            node_ip: my_ip.clone(),
            control_port,
            http_port,
            addrs: crate::announce::local_addrs(),
            addr_tags: crate::announce::local_addr_tags(),
            addr_ifaces: crate::announce::local_addr_ifaces(),
        },
        1,
        &[],
    )?;
    let (frame, _) = read_frame(&mut reader)?.ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "peer closed the connection at hello",
        )
    })?;
    let (peer_id, peer_ip, peer_control, peer_http, peer_addrs, peer_tags, peer_ifaces) =
        match frame.msg {
            Msg::PeerHelloOk {
                proto,
                node_id,
                node_ip,
                control_port,
                http_port,
                addrs,
                addr_tags,
                addr_ifaces,
            } => {
                if !crate::proto::major_matches(&proto) {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("peer proto {proto}, this daemon {}", crate::proto::PROTO),
                    ));
                }
                (
                    node_id,
                    node_ip,
                    control_port,
                    http_port,
                    addrs,
                    addr_tags,
                    addr_ifaces,
                )
            }
            other => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("unexpected peer hello reply: {other:?}"),
                ))
            }
        };
    if peer_id == my_id {
        // The seed list includes ourselves. Harmless, so just don't peer.
        return Ok(None);
    }

    let link_ip = seed
        .rsplit_once(':')
        .map(|(h, _)| h.to_string())
        .unwrap_or_else(|| seed.to_string());
    if !register_peer(
        shared,
        PeerIdent {
            node_id: peer_id.clone(),
            outbound: true,
            node_ip: peer_ip,
            link_ip,
            addrs: peer_addrs,
            addr_tags: peer_tags,
            addr_ifaces: peer_ifaces,
            control_port: peer_control,
            http_port: peer_http,
        },
        writer.clone(),
    ) {
        // An alive link to this node already exists (e.g. it dialed us
        // first); keep that one and drop this socket.
        return Ok(Some(peer_id));
    }
    peer_loop(shared, reader, writer, peer_id.clone());
    Ok(Some(peer_id))
}

/// Inbound side, called from the daemon accept path on a PeerHello frame.
pub fn accept_peer(
    shared: SharedRef,
    reader: BufReader<TcpStream>,
    writer: FrameWriter,
    link_ip: String,
    hello: (Frame, Vec<u8>),
) {
    let Msg::PeerHello {
        proto,
        node_id,
        node_ip,
        control_port,
        http_port,
        addrs,
        addr_tags,
        addr_ifaces,
    } = hello.0.msg
    else {
        unreachable!()
    };
    let (my_id, my_ip, my_control_port, my_http) = {
        let st = shared.st.lock().unwrap();
        (
            st.node_id.clone(),
            st.node_ip.clone(),
            st.control_port,
            st.http_port,
        )
    };
    if !crate::proto::major_matches(&proto) {
        // A peer of another major is left out of election, so the link is
        // refused.
        let _ = writer.send(
            Msg::Err {
                error: format!("proto {} here, {proto} offered", crate::proto::PROTO),
                code: "proto_mismatch".into(),
                head: String::new(),
                proto: crate::proto::PROTO.to_string(),
            },
            hello.0.req,
            &[],
        );
        log(
            "peer_proto_mismatch",
            &[("peer", node_id.clone()), ("proto", proto)],
        );
        return;
    }
    let _ = writer.send(
        Msg::PeerHelloOk {
            node_id: my_id.clone(),
            proto: crate::proto::proto(),
            node_ip: my_ip,
            control_port: my_control_port,
            http_port: my_http,
            addrs: crate::announce::local_addrs(),
            addr_tags: crate::announce::local_addr_tags(),
            addr_ifaces: crate::announce::local_addr_ifaces(),
        },
        hello.0.req,
        &[],
    );
    if node_id == my_id {
        return;
    }
    if !register_peer(
        &shared,
        PeerIdent {
            node_id: node_id.clone(),
            outbound: false,
            node_ip,
            link_ip,
            addrs,
            addr_tags,
            addr_ifaces,
            control_port,
            http_port,
        },
        writer.clone(),
    ) {
        return;
    }
    peer_loop(&shared, reader, writer, node_id);
}

/// What a peer reports about itself in its hello, plus what the link observed.
struct PeerIdent {
    node_id: String,
    /// This daemon dialed the link. The other side accepted it.
    outbound: bool,
    node_ip: String,
    link_ip: String,
    addrs: Vec<String>,
    addr_tags: std::collections::BTreeMap<String, Vec<String>>,
    addr_ifaces: std::collections::BTreeMap<String, String>,
    control_port: u16,
    http_port: u16,
}

/// Whether two peer entries describe one box.
///
/// A node id is built from an address or a MAC, so a box that comes back
/// with its node ip on another NIC, or on no NIC with a MAC, joins as a
/// second peer while the first is left behind. What ties the two together is the address list, which both hold
/// in full and which is the same list.
///
/// Loopback is on every box, so an overlap there identifies nothing and is
/// left out. An empty list matches nothing.
fn same_box(arriving: &[String], existing: &[String]) -> bool {
    arriving
        .iter()
        .filter(|a| !is_loopback(a))
        .any(|a| existing.contains(a))
}

/// Record a link to a peer, or refuse it. Returns whether the caller now
/// owns the link.
///
/// When two links to one node exist, the one dialed by the lower node id
/// wins, which both ends decide alike from who dialed and both ids. A
/// losing arrival is refused and a winning one replaces the old link
/// without a node_leave, since the node is still there.
fn register_peer(shared: &SharedRef, p: PeerIdent, writer: FrameWriter) -> bool {
    let PeerIdent {
        node_id,
        outbound,
        node_ip,
        link_ip,
        addrs,
        addr_tags,
        addr_ifaces,
        control_port,
        http_port,
    } = p;
    // The status pusher writes to each peer in turn, and events go out with
    // the state lock held. A peer that stops reading but whose kernel still
    // ACKs never times out in TCP, so its writes get a deadline well inside
    // the stale window.
    writer.set_write_timeout(Duration::from_millis(
        (cfg().peer_stale_after_ms / 4).max(1000),
    ));
    let mut st = shared.st.lock().unwrap();
    let my_id = st.node_id.clone();
    let dialer = |outbound: bool| if outbound { &my_id } else { &node_id };
    if let Some(old) = st.peers.get(&node_id) {
        if old.alive {
            if crate::state::node_id_cmp(dialer(outbound), dialer(old.outbound)).is_ge() {
                return false;
            }
            log(
                "peer_link_replaced",
                &[
                    ("peer", node_id.clone()),
                    (
                        "kept",
                        if outbound { "outbound" } else { "inbound" }.to_string(),
                    ),
                ],
            );
            old.writer.shutdown();
        }
    }
    // A dead entry for this same box under an identity it has stopped
    // using is dropped here. Only dead entries go: two live links to one
    // box is a different situation, and the tie-break above settles it.
    let superseded: Vec<String> = st
        .peers
        .values()
        .filter(|q| !q.alive && q.node_id != node_id && same_box(&addrs, &q.addrs))
        .map(|q| q.node_id.clone())
        .collect();
    for old in superseded {
        st.peers.remove(&old);
        log(
            "peer_superseded",
            &[("peer", old.clone()), ("by", node_id.clone())],
        );
        st.emit_patch(
            "peer_forgotten",
            vec![crate::state::Patch::remove(&["peers", &old])],
            "superseded",
        );
    }

    // A relink keeps the probed pairs and the last snapshot. The pairs
    // describe cabling, which a dropped control link proves nothing about,
    // and discarding them would leave placement blind until the next probe
    // round.
    let (probe_pairs, addr_macs, macs, last_status, was_alive) = st
        .peers
        .get(&node_id)
        .map(|p| {
            (
                p.probe_pairs.clone(),
                p.addr_macs.clone(),
                p.macs.clone(),
                p.last_status.clone(),
                p.alive,
            )
        })
        .unwrap_or_default();
    st.peers.insert(
        node_id.clone(),
        PeerInfo {
            node_id: node_id.clone(),
            outbound,
            node_ip: node_ip.clone(),
            link_ip,
            addrs,
            addr_tags,
            addr_ifaces,
            probe_pairs,
            addr_macs,
            macs,
            ambiguous_ports: Default::default(),
            control_port,
            http_port,
            writer,
            alive: true,
            last_seen_ms: now_ms_u64(),
            dead_since_ms: None,
            stale: false,
            last_status,
        },
    );
    if !was_alive {
        let row = st.peers.get(&node_id).map(crate::status::peer_row);
        if let Some(row) = row {
            st.emit_patch(
                "node_join",
                vec![crate::state::Patch::set(&["peers", &node_id], row)],
                "",
            );
        }
    }
    shared.cv.notify_all();
    true
}

fn peer_loop(
    shared: &SharedRef,
    mut reader: BufReader<TcpStream>,
    writer: FrameWriter,
    peer_id: String,
) {
    loop {
        let (frame, _payload) = match read_frame(&mut reader) {
            Ok(Some(fp)) => fp,
            Ok(None) => break,
            Err(e) => {
                log(
                    "peer_read_error",
                    &[("peer", peer_id.clone()), ("error", e.to_string())],
                );
                break;
            }
        };
        match frame.msg {
            Msg::PeerStatus { snapshot: data } => {
                let mut st = shared.st.lock().unwrap();
                let mut records_changed = false;
                if let Some(p) = st.peers.get_mut(&peer_id) {
                    records_changed = crate::status::records_of(&data)
                        != crate::status::records_of(&p.last_status);
                    // The push holds the peer's current addresses. The
                    // hello held the ones it had when the link came up.
                    let addrs = str_list(&data["addrs"]);
                    if !addrs.is_empty() && addrs != p.addrs {
                        log(
                            "peer_addrs_changed",
                            &[
                                ("peer", peer_id.clone()),
                                ("from", p.addrs.join(",")),
                                ("to", addrs.join(",")),
                            ],
                        );
                        p.addrs = addrs;
                    }
                    if let Some(t) = data["addr_tags"].as_object() {
                        p.addr_tags = t.iter().map(|(k, v)| (k.clone(), str_list(v))).collect();
                    }
                    if let Some(t) = data["addr_ifaces"].as_object() {
                        p.addr_ifaces = t
                            .iter()
                            .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())))
                            .collect();
                    }
                    if let Some(t) = data["addr_macs"].as_object() {
                        p.addr_macs = t
                            .iter()
                            .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())))
                            .collect();
                    }
                    if let Some(m) = data["macs"].as_array() {
                        p.macs = m
                            .iter()
                            .filter_map(|v| v.as_str())
                            .map(str::to_string)
                            .collect();
                    }
                    p.last_status = data;
                    p.last_seen_ms = now_ms_u64();
                    if p.stale {
                        p.stale = false;
                        log("peer_recovered", &[("peer", peer_id.clone())]);
                    }
                }
                if records_changed {
                    let row = st.peers.get(&peer_id).map(crate::status::peer_row);
                    if let Some(row) = row {
                        st.emit_patch_local(
                            "peer_records",
                            vec![crate::state::Patch::set(&["peers", &peer_id], row)],
                            "",
                        );
                    }
                }
            }
            Msg::PeerEvent { event } => {
                let mut st = shared.st.lock().unwrap();
                st.deliver_peer_event(event.to_string());
            }
            Msg::Pong => {
                let mut st = shared.st.lock().unwrap();
                if let Some(p) = st.peers.get_mut(&peer_id) {
                    p.last_seen_ms = now_ms_u64();
                }
            }
            other => log(
                "peer_unexpected_msg",
                &[("peer", peer_id.clone()), ("msg", format!("{other:?}"))],
            ),
        }
    }

    let mut st = shared.st.lock().unwrap();
    // Owned + still alive: the staleness sweeper may already have declared
    // this peer gone (and closed the socket under us) -- don't emit twice.
    let owned = st
        .peers
        .get(&peer_id)
        .map(|p| p.alive && FrameWriter::same_socket(&p.writer, &writer))
        .unwrap_or(false);
    if owned {
        if let Some(p) = st.peers.get_mut(&peer_id) {
            p.alive = false;
            p.dead_since_ms = Some(now_ms_u64());
        }
        let row = st.peers.get(&peer_id).map(crate::status::peer_row);
        if let Some(row) = row {
            st.emit_patch(
                "node_leave",
                vec![crate::state::Patch::set(&["peers", &peer_id], row)],
                "link closed",
            );
        }
    }
    shared.cv.notify_all();
}

fn str_list(v: &serde_json::Value) -> Vec<String> {
    v.as_array()
        .into_iter()
        .flatten()
        .filter_map(|a| a.as_str())
        .map(str::to_string)
        .collect()
}

/// The mesh analog of the agent degrade window: a peer that stops sending
/// (status pushes double as heartbeats) is logged stale after
/// MENTAT_PEER_STALE_AFTER_MS and declared gone after
/// MENTAT_PEER_DEAD_AFTER_MS -- covering wedged-but-connected peers that a
/// clean EOF would never report. The connector keeps re-dialing.
fn staleness_sweeper(shared: SharedRef) {
    let stale_after = cfg().peer_stale_after_ms;
    let dead_after = cfg().peer_dead_after_ms;
    let keep = cfg().history_keep_ms;
    loop {
        std::thread::sleep(Duration::from_millis(200));
        let now = now_ms_u64();
        // A link over a cable the pretend network cut is closed here,
        // since nothing else on one box closes it.
        let cut_links: Vec<String> = match crate::testnet::load() {
            Some(net) => {
                let locals = crate::announce::local_addrs();
                let st = shared.st.lock().unwrap();
                st.peers
                    .values()
                    .filter(|p| p.alive && p.outbound && !net.link_up(&locals, &p.link_ip))
                    .map(|p| p.node_id.clone())
                    .collect()
            }
            None => Vec::new(),
        };
        let mut st = shared.st.lock().unwrap();
        for id in cut_links {
            if let Some(p) = st.peers.get(&id) {
                log(
                    "peer_link_cut",
                    &[("peer", id.clone()), ("link_ip", p.link_ip.clone())],
                );
                p.writer.shutdown();
            }
        }
        let mut gone: Vec<(String, u64)> = Vec::new();
        for p in st.peers.values_mut() {
            if !p.alive {
                continue;
            }
            let silent = now.saturating_sub(p.last_seen_ms);
            if silent >= dead_after {
                p.alive = false;
                p.dead_since_ms = Some(now);
                p.writer.shutdown();
                gone.push((p.node_id.clone(), silent));
            } else if silent >= stale_after && !p.stale {
                p.stale = true;
                log(
                    "peer_stale",
                    &[
                        ("peer", p.node_id.clone()),
                        ("silent_ms", silent.to_string()),
                    ],
                );
            }
        }
        let any_gone = !gone.is_empty();
        for (peer, silent) in gone {
            log(
                "peer_dead",
                &[("peer", peer.clone()), ("silent_ms", silent.to_string())],
            );
            let row = st.peers.get(&peer).map(crate::status::peer_row);
            if let Some(row) = row {
                st.emit_patch(
                    "node_leave",
                    vec![crate::state::Patch::set(&["peers", &peer], row)],
                    "stale",
                );
            }
        }
        // A dead row goes after MENTAT_HISTORY_KEEP_MS. Its seed connector
        // keeps dialing, so the box rejoins when it returns.
        let forget: Vec<String> = st
            .peers
            .values()
            .filter(|p| !p.alive && now.saturating_sub(p.dead_since_ms.unwrap_or(0)) > keep)
            .map(|p| p.node_id.clone())
            .collect();
        for id in forget {
            st.peers.remove(&id);
            log(
                "peer_forgotten",
                &[("peer", id.clone()), ("kept_ms", keep.to_string())],
            );
            st.emit_patch(
                "peer_forgotten",
                vec![crate::state::Patch::remove(&["peers", &id])],
                &format!("kept {keep} ms"),
            );
        }
        if any_gone {
            shared.cv.notify_all();
        }
    }
}

/// Head election, committed after MENTAT_ELECTION_HOLD_DOWN_MS of
/// stability. A settled head stays head while it is alive, since a change
/// moves every group. A daemon with no head uses the one its live peers
/// publish, else the lowest live id, and two settled heads that meet
/// resolve to the lower.
///
/// A booted daemon that expects peers elects nothing until a peer's status
/// arrives or MENTAT_ELECTION_BOOT_WAIT_MS passes. Before it hears anyone its
/// only candidate is itself, and a restarted daemon with a lower id than the
/// live head would take the head from it once its peers heard the claim.
/// spec/Election.tla checks this rule.
fn elector(shared: SharedRef, expects_peers: bool) {
    let hold_down = Duration::from_millis(cfg().election_hold_down_ms);
    let boot = Instant::now();
    let boot_wait = Duration::from_millis(cfg().election_boot_wait_ms);
    let mut heard = !expects_peers;
    // Tick at ~1/5th of the hold-down so short test values still commit in a
    // handful of ticks.
    let tick = Duration::from_millis((cfg().election_hold_down_ms / 5).clamp(100, 1000));
    let mut candidate_since: Option<(String, Instant)> = None;
    loop {
        std::thread::sleep(tick);
        let mut st = shared.st.lock().unwrap();
        if !heard {
            heard = st
                .peers
                .values()
                .any(|p| p.alive && !p.last_status.is_null());
            if !heard {
                if boot.elapsed() < boot_wait {
                    continue;
                }
                log(
                    "election_boot_wait_over",
                    &[("after_ms", boot_wait.as_millis().to_string())],
                );
                heard = true;
            }
        }
        let candidate = head_candidate(&st);
        if candidate == st.head_node_id {
            candidate_since = None;
            continue;
        }
        let since = match &candidate_since {
            Some((c, t)) if *c == candidate => *t,
            _ => {
                candidate_since = Some((candidate.clone(), Instant::now()));
                continue;
            }
        };
        if since.elapsed() >= hold_down {
            let old = std::mem::replace(&mut st.head_node_id, candidate.clone());
            st.head_generation += 1;
            st.head_since_ms = (candidate == st.node_id).then(now_ms_u64);
            let generation = st.head_generation;
            st.emit_patch(
                "head_change",
                vec![
                    crate::state::Patch::set(&["head_node_id"], json!(candidate)),
                    crate::state::Patch::set(&["head_generation"], json!(generation)),
                ],
                &format!("was {old}"),
            );
            crate::daemon::head_moved(&mut st, &old);
            candidate_since = None;
            shared.cv.notify_all();
        }
    }
}

/// Whether a seed address is this daemon's own control address.
fn names_self(seed: &str, control_port: u16) -> bool {
    let mine = crate::announce::all_local_addrs();
    seed.to_socket_addrs().into_iter().flatten().any(|a| {
        a.port() == control_port && (a.ip().is_loopback() || mine.contains(&a.ip().to_string()))
    })
}

/// The head this daemon should follow, by the rule on `elector`.
pub(crate) fn head_candidate(st: &crate::state::State) -> String {
    let alive = |id: &str| id == st.node_id || st.peers.get(id).is_some_and(|p| p.alive);
    let mut claimed: Vec<String> = st
        .peers
        .values()
        .filter(|p| p.alive)
        .filter_map(|p| p.last_status["head_node_id"].as_str())
        .filter(|h| !h.is_empty() && alive(h))
        .map(str::to_string)
        .collect();
    if !st.head_node_id.is_empty() && alive(&st.head_node_id) {
        claimed.push(st.head_node_id.clone());
    }
    let lowest = |a: &String, b: &String| crate::state::node_id_cmp(a, b);
    if let Some(h) = claimed.into_iter().min_by(lowest) {
        return h;
    }
    let mut ids: Vec<&str> = st
        .peers
        .values()
        .filter(|p| p.alive)
        .map(|p| p.node_id.as_str())
        .collect();
    ids.push(st.node_id.as_str());
    ids.into_iter()
        .min_by(|a, b| crate::state::node_id_cmp(a, b))
        .unwrap_or_default()
        .to_string()
}

/// Push our snapshot to every live peer every MENTAT_PEER_STATUS_INTERVAL_MS
/// (doubles as the heartbeat the reader side timestamps and the staleness
/// sweeper judges by).
fn status_pusher(shared: SharedRef) {
    let interval = Duration::from_millis(cfg().peer_status_interval_ms.max(50));
    loop {
        std::thread::sleep(interval);
        let (mut snap, writers): (serde_json::Value, Vec<FrameWriter>) = {
            let st = shared.st.lock().unwrap();
            (
                crate::status::snapshot(&st, None),
                st.peers
                    .values()
                    .filter(|p| p.alive)
                    .map(|p| p.writer.clone())
                    .collect(),
            )
        };
        // A peer reads each node's records from that node's own push, so
        // the copies in the peer rows stay home and the push grows with
        // the mesh, not with its square.
        for row in snap["peers"]
            .as_object_mut()
            .into_iter()
            .flat_map(|m| m.values_mut())
        {
            if let Some(row) = row.as_object_mut() {
                row.remove("records");
            }
        }
        for w in writers {
            let _ = w.send(
                Msg::PeerStatus {
                    snapshot: snap.clone(),
                },
                0,
                &[],
            );
        }
    }
}

/// Probe which of this node's addresses can reach which of each peer's,
/// one TCP connection per pair, every MENTAT_PROBE_INTERVAL_MS.
///
/// Same-subnet numbering across two fabrics means address arithmetic cannot
/// settle this. Two boxes cabled together and two that merely share a subnet
/// look identical from the routing table, so the only honest answer comes
/// from opening the connection.
///
/// The local bind is the whole point. Reaching a peer address over the LAN
/// proves nothing about reaching it over the fabric, so a probe that did not
/// pin its source address would report the routing table's preference and
/// call it topology.
///
/// Peers are probed concurrently, one thread each. A fabric-to-LAN pair
/// fails only at the timeout, and five nodes have enough of those to
/// outrun the interval in one line.
///
/// Rows for a lost local address or an unannounced remote one are dropped
/// after the round. A row that is never re-probed keeps its last `ok`.
fn prober(shared: SharedRef) {
    let interval = Duration::from_millis(cfg().probe_interval_ms.max(200));
    let timeout = Duration::from_millis(cfg().probe_timeout_ms.max(50));
    loop {
        std::thread::sleep(interval);
        let my_id = shared.st.lock().unwrap().node_id.clone();
        let locals = crate::announce::local_addrs();
        let bind_ifaces = fabric_ifaces(
            crate::announce::local_addr_ifaces(),
            &crate::announce::local_addr_tags(),
        );
        let masks = crate::announce::local_addr_masks();
        // Peers worth probing: alive, probe-replying, and with a control
        // port to aim at. Collected before any connecting so the state lock
        // is never held across a network wait.
        let targets: Vec<(String, u16, Vec<String>)> = {
            let st = shared.st.lock().unwrap();
            st.peers
                .values()
                .filter(|p| p.alive && !p.addrs.is_empty())
                .map(|p| (p.node_id.clone(), p.control_port, p.addrs.clone()))
                .collect()
        };
        let workers: Vec<std::thread::JoinHandle<()>> = targets
            .into_iter()
            .map(|(peer_id, port, remotes)| {
                let shared = shared.clone();
                let my_id = my_id.clone();
                let locals = locals.clone();
                let bind_ifaces = bind_ifaces.clone();
                let masks = masks.clone();
                std::thread::spawn(move || {
                    let me = Prober {
                        my_id: &my_id,
                        locals: &locals,
                        bind_ifaces: &bind_ifaces,
                        masks: &masks,
                        timeout,
                    };
                    probe_peer(&shared, &me, &peer_id, port, &remotes)
                })
            })
            .collect();
        for w in workers {
            let _ = w.join();
        }
    }
}

/// Settings shared by every probe in one round.
struct Prober<'a> {
    my_id: &'a str,
    locals: &'a [String],
    /// Each `rdma`-tagged local address, mapped to the interface its
    /// probes leave on.
    bind_ifaces: &'a BTreeMap<String, String>,
    /// The netmask of each local address that has one.
    masks: &'a BTreeMap<String, std::net::Ipv4Addr>,
    timeout: Duration,
}

impl Prober<'_> {
    /// Whether to probe `remote` from `local`. A probe bound to a fabric
    /// interface goes only to the interface's own subnet. Linux sends a
    /// bound socket's packets out the interface even with no route there,
    /// so a box whose two ports share one switch would answer for its other
    /// port's subnet. RDMA cannot use that pair. It needs both ends in one
    /// subnet. A hop limit cannot tell it apart, since nothing between
    /// the two ends counts as a hop.
    fn probes(&self, local: &str, remote: &str) -> bool {
        if !self.bind_ifaces.contains_key(local) {
            return true;
        }
        let Some(mask) = self.masks.get(local) else {
            return true;
        };
        match (
            local.parse::<std::net::Ipv4Addr>(),
            remote.parse::<std::net::Ipv4Addr>(),
        ) {
            (Ok(a), Ok(b)) => same_subnet(a, b, *mask),
            _ => true,
        }
    }
}

fn same_subnet(a: std::net::Ipv4Addr, b: std::net::Ipv4Addr, mask: std::net::Ipv4Addr) -> bool {
    let m = u32::from(mask);
    u32::from(a) & m == u32::from(b) & m
}

/// The interface of each `rdma`-tagged local address.
///
/// A fabric probe leaves on the port under test. Pinning the source
/// address alone lets the routing table pick the egress interface, and on
/// a box with two fabric ports in one subnet that is often the other
/// cable. Other addresses keep routing, since a LAN peer may sit behind
/// another interface.
fn fabric_ifaces(
    ifaces: BTreeMap<String, String>,
    tags: &BTreeMap<String, Vec<String>>,
) -> BTreeMap<String, String> {
    ifaces
        .into_iter()
        .filter(|(addr, _)| {
            tags.get(addr)
                .is_some_and(|t| t.iter().any(|t| t == "rdma"))
        })
        .collect()
}

/// One round against one peer: every (local, remote) pair, then the prune.
fn probe_peer(shared: &SharedRef, me: &Prober, peer_id: &str, port: u16, remotes: &[String]) {
    for local in me.locals {
        for remote in remotes.iter().filter(|r| me.probes(local, r)) {
            let iface = me.bind_ifaces.get(local).map(String::as_str);
            let r = probe_pair(me, peer_id, local, iface, remote, port);
            // A bound probe that answered resolved the remote address on its
            // interface. The MAC that answered ARP is whoever is at the other
            // end of this cable.
            let mac = match (&r, iface) {
                (Ok(_), Some(dev)) => neighbour_mac(remote, dev),
                _ => None,
            };
            let now = now_ms_u64();
            let mut st = shared.st.lock().unwrap();
            let Some(p) = st.peers.get_mut(peer_id) else {
                return;
            };
            let cell = p
                .probe_pairs
                .entry(local.clone())
                .or_default()
                .entry(remote.clone())
                .or_insert(PairProbe {
                    ok: false,
                    rtt_ms: 0,
                    last_ok_ms: None,
                    error: String::new(),
                    neighbour_mac: None,
                    direct: None,
                });
            let was = (cell.ok, cell.direct);
            cell.neighbour_mac = mac;
            cell.direct = cell
                .neighbour_mac
                .as_ref()
                .zip(p.addr_macs.get(remote))
                .map(|(seen, own)| seen == own);
            match r {
                Ok(rtt) => {
                    cell.ok = true;
                    cell.rtt_ms = rtt.as_millis() as u64;
                    cell.last_ok_ms = Some(now);
                    cell.error.clear();
                }
                Err(e) => {
                    cell.ok = false;
                    cell.error = e.to_string();
                }
            }
            // One line per transition. The table is read from /status, and
            // a 15 s interval times four pairs would otherwise be the whole
            // log.
            if was != (cell.ok, cell.direct) {
                log(
                    "probe_pair",
                    &[
                        ("peer", peer_id.to_string()),
                        ("local", local.clone()),
                        ("remote", remote.clone()),
                        ("ok", cell.ok.to_string()),
                        (
                            "direct",
                            cell.direct.map(|d| d.to_string()).unwrap_or_default(),
                        ),
                        ("rtt_ms", cell.rtt_ms.to_string()),
                        (
                            "neighbour_mac",
                            cell.neighbour_mac.clone().unwrap_or_default(),
                        ),
                        ("error", cell.error.clone()),
                    ],
                );
            }
        }
    }
    let mut st = shared.st.lock().unwrap();
    if let Some(p) = st.peers.get_mut(peer_id) {
        prune_pairs(&mut p.probe_pairs, me.locals, remotes);
        for (local, row) in p.probe_pairs.iter_mut() {
            row.retain(|remote, _| me.probes(local, remote));
        }
        let now = ambiguous_ports(&p.probe_pairs, me.bind_ifaces, &p.addr_ifaces);
        for (local, reached) in &now {
            if !p.ambiguous_ports.contains(local) {
                log(
                    "probe_port_ambiguous",
                    &[
                        ("peer", peer_id.to_string()),
                        ("local", local.clone()),
                        ("reached", reached.join(",")),
                        (
                            "why",
                            "the far box answered ARP for an address on another of \
                             its ports (see arp_ignore)"
                                .to_string(),
                        ),
                    ],
                );
            }
        }
        p.ambiguous_ports = now.into_keys().collect();
    }
}

/// Fabric addresses whose probes reached the peer on two or more of its
/// interfaces, with the remote addresses they reached, when some answer
/// came from a MAC other than the address's own, or from an unknown one.
/// A peer address with no known interface counts as an interface of its
/// own.
///
/// Every answer from the address's own MAC is a wire that reaches each of
/// those interfaces, as a DGX Spark's two interfaces per QSFP port do.
fn ambiguous_ports(
    table: &crate::state::ProbeTable,
    bind_ifaces: &BTreeMap<String, String>,
    peer_ifaces: &BTreeMap<String, String>,
) -> BTreeMap<String, Vec<String>> {
    let mut out = BTreeMap::new();
    for (local, row) in table {
        if !bind_ifaces.contains_key(local) {
            continue;
        }
        let ok: Vec<(&String, &PairProbe)> = row.iter().filter(|(_, c)| c.ok).collect();
        if ok.iter().all(|(_, c)| c.direct == Some(true)) {
            continue;
        }
        let reached: Vec<String> = ok.iter().map(|(r, _)| (*r).clone()).collect();
        let ifaces: BTreeSet<&str> = reached
            .iter()
            .map(|r| peer_ifaces.get(r).map(String::as_str).unwrap_or(r))
            .collect();
        if ifaces.len() > 1 {
            out.insert(local.clone(), reached);
        }
    }
    out
}

/// Drop rows for addresses outside `locals` and `remotes`.
fn prune_pairs(table: &mut crate::state::ProbeTable, locals: &[String], remotes: &[String]) {
    table.retain(|local, _| locals.contains(local));
    for row in table.values_mut() {
        row.retain(|remote, _| remotes.contains(remote));
    }
}

/// One probe: connect from `local`, on `iface` when given, to
/// `remote:port`, exchange the frames, close. Returns the round trip on
/// success.
fn probe_pair(
    me: &Prober,
    peer_id: &str,
    local: &str,
    iface: Option<&str>,
    remote: &str,
    port: u16,
) -> std::io::Result<Duration> {
    let (my_id, timeout) = (me.my_id, me.timeout);
    let started = Instant::now();
    let stream = match crate::testnet::load() {
        Some(net) => {
            if !net.reachable(local, remote) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::NotConnected,
                    format!("{local} -> {remote} is cut (MENTAT_TEST_NET)"),
                ));
            }
            let target = net
                .real(remote)
                .unwrap_or_else(|| format!("{remote}:{port}"));
            let addr = target.to_socket_addrs()?.next().ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "no address")
            })?;
            TcpStream::connect_timeout(&addr, timeout)?
        }
        None => connect_from(local, iface, remote, port, timeout)?,
    };
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;
    let writer = FrameWriter::new(stream.try_clone()?);
    let mut reader = BufReader::new(stream);
    writer.send(
        Msg::Probe {
            proto: crate::proto::proto(),
            node_id: my_id.to_string(),
        },
        1,
        &[],
    )?;
    match read_frame(&mut reader)? {
        Some((frame, _)) => match frame.msg {
            // The reply's identity is checked. Both fabrics are numbered
            // out of the same subnet, so an address that replies is not by
            // itself evidence that the intended node replied.
            Msg::ProbeOk { node_id, .. } if node_id == peer_id => Ok(started.elapsed()),
            Msg::ProbeOk { node_id, .. } => Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("node {node_id} answered, expected {peer_id}"),
            )),
            other => Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("unexpected probe reply: {other:?}"),
            )),
        },
        None => Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "peer closed the connection before answering the probe",
        )),
    }
}

/// TCP connect with the source address pinned, the egress interface pinned
/// when `iface` is given, and a deadline.
///
/// None of that comes free from std: TcpStream::connect picks the source
/// address by routing table, and connect_timeout cannot bind one. So the
/// socket is built by hand -- bind, then a non-blocking connect polled to the
/// deadline, because a dropped SYN would otherwise hold this thread for the
/// kernel's retry schedule, minutes past the probe interval.
///
/// A kernel that refuses the interface bind (before Linux 5.7 it needs
/// CAP_NET_RAW) gets the address bind alone, and the refusal is logged once
/// per interface. Failing the probe instead would drop every island on
/// upgrade.
///
/// IPv4 only, matching what announce selects.
#[cfg(unix)]
pub(crate) fn connect_from(
    local: &str,
    iface: Option<&str>,
    remote: &str,
    port: u16,
    timeout: Duration,
) -> std::io::Result<TcpStream> {
    use std::os::fd::FromRawFd;

    let bad = |what: &str| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("{what} is not an IPv4 address"),
        )
    };
    let local: std::net::Ipv4Addr = local.parse().map_err(|_| bad(local))?;
    let remote: std::net::Ipv4Addr = remote.parse().map_err(|_| bad(remote))?;

    unsafe {
        let fd = libc::socket(libc::AF_INET, libc::SOCK_STREAM, 0);
        if fd < 0 {
            return Err(std::io::Error::last_os_error());
        }
        // Owned from here on, so every early return closes it.
        let sock = TcpStream::from_raw_fd(fd);
        if let Some(name) = iface {
            bind_iface(fd, name);
        }

        let mut addr: libc::sockaddr_in = std::mem::zeroed();
        addr.sin_family = libc::AF_INET as libc::sa_family_t;
        addr.sin_addr.s_addr = u32::from(local).to_be();
        let len = std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t;
        if libc::bind(fd, &addr as *const _ as *const libc::sockaddr, len) < 0 {
            return Err(std::io::Error::last_os_error());
        }

        sock.set_nonblocking(true)?;
        addr.sin_addr.s_addr = u32::from(remote).to_be();
        addr.sin_port = port.to_be();
        if libc::connect(fd, &addr as *const _ as *const libc::sockaddr, len) < 0 {
            let e = std::io::Error::last_os_error();
            if e.raw_os_error() != Some(libc::EINPROGRESS) {
                return Err(e);
            }
            let mut pfd = libc::pollfd {
                fd,
                events: libc::POLLOUT,
                revents: 0,
            };
            // A signal cutting the wait short is not a failed connect, and
            // recording one would mark a good pair failed for a round.
            loop {
                match libc::poll(&mut pfd, 1, timeout.as_millis() as libc::c_int) {
                    0 => {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::TimedOut,
                            format!("connect timed out after {} ms", timeout.as_millis()),
                        ))
                    }
                    n if n < 0 => {
                        let e = std::io::Error::last_os_error();
                        if e.kind() == std::io::ErrorKind::Interrupted {
                            continue;
                        }
                        return Err(e);
                    }
                    _ => break,
                }
            }
            // POLLOUT means the connect finished. SO_ERROR gives whether it
            // succeeded.
            let mut err: libc::c_int = 0;
            let mut elen = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
            if libc::getsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_ERROR,
                &mut err as *mut _ as *mut libc::c_void,
                &mut elen,
            ) < 0
            {
                return Err(std::io::Error::last_os_error());
            }
            if err != 0 {
                return Err(std::io::Error::from_raw_os_error(err));
            }
        }
        sock.set_nonblocking(false)?;
        Ok(sock)
    }
}

/// Windows: bind the source address, then `connect_timeout`. The egress
/// interface is not pinned, so the address bind alone applies.
#[cfg(windows)]
pub(crate) fn connect_from(
    local: &str,
    _iface: Option<&str>,
    remote: &str,
    port: u16,
    timeout: Duration,
) -> std::io::Result<TcpStream> {
    use socket2::{Domain, Socket, Type};
    use std::net::{Ipv4Addr, SocketAddrV4};

    let bad = |what: &str| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("{what} is not an IPv4 address"),
        )
    };
    let local: Ipv4Addr = local.parse().map_err(|_| bad(local))?;
    let remote: Ipv4Addr = remote.parse().map_err(|_| bad(remote))?;
    let sock = Socket::new(Domain::IPV4, Type::STREAM, None)?;
    sock.bind(&SocketAddrV4::new(local, 0).into())?;
    sock.connect_timeout(&SocketAddrV4::new(remote, port).into(), timeout)?;
    Ok(sock.into())
}

/// The MAC `/proc/net/arp` holds for `ip` on `dev`, or None without a
/// complete entry.
fn neighbour_mac(ip: &str, dev: &str) -> Option<String> {
    arp_entry(&std::fs::read_to_string("/proc/net/arp").ok()?, ip, dev)
}

/// One `/proc/net/arp` row's MAC. The columns are address, hardware type,
/// flags, MAC, mask and device. Flags 0x0 is an incomplete entry.
fn arp_entry(table: &str, ip: &str, dev: &str) -> Option<String> {
    table.lines().skip(1).find_map(|line| {
        let f: Vec<&str> = line.split_whitespace().collect();
        (f.len() >= 6 && f[0] == ip && f[5] == dev && f[2] != "0x0")
            .then(|| f[3].to_ascii_lowercase())
    })
}

/// Pin `fd`'s egress to the interface `name`. A refusal is logged once per
/// interface and the socket keeps its address bind.
#[cfg(target_os = "linux")]
fn bind_iface(fd: std::os::fd::RawFd, name: &str) {
    static REFUSED: std::sync::Mutex<BTreeSet<String>> = std::sync::Mutex::new(BTreeSet::new());
    // SAFETY: fd is an open socket. The kernel reads at most `len` bytes of
    // the name.
    let rc = unsafe {
        libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_BINDTODEVICE,
            name.as_ptr() as *const libc::c_void,
            name.len() as libc::socklen_t,
        )
    };
    if rc < 0 && REFUSED.lock().unwrap().insert(name.to_string()) {
        log(
            "probe_iface_bind_refused",
            &[
                ("iface", name.to_string()),
                ("error", std::io::Error::last_os_error().to_string()),
            ],
        );
    }
}

/// Other systems probe with the address bind alone.
#[cfg(all(unix, not(target_os = "linux")))]
fn bind_iface(_fd: std::os::fd::RawFd, _name: &str) {}

#[cfg(test)]
mod tests {
    use super::{ambiguous_ports, arp_entry, fabric_ifaces, same_box, Prober};
    use crate::state::{PairProbe, ProbeTable};
    use std::collections::BTreeMap;
    use std::time::Duration;

    fn map(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect()
    }

    /// Issue 3: each Spark root has its own subnet, and both roots share
    /// one switch. Root 0's bound probe reached the far box's root 1, and a
    /// ring then paired a 10.101 address with root 0's interface.
    #[test]
    fn a_bound_probe_stays_on_its_subnet() {
        let bind: BTreeMap<String, String> = [
            ("10.100.0.1".to_string(), "enp1s0f0np0".to_string()),
            ("10.101.0.1".to_string(), "enP2p1s0f0np0".to_string()),
        ]
        .into();
        let mask: std::net::Ipv4Addr = "255.255.255.0".parse().unwrap();
        let masks: BTreeMap<String, std::net::Ipv4Addr> = [
            ("10.100.0.1".to_string(), mask),
            ("10.101.0.1".to_string(), mask),
            ("192.168.1.70".to_string(), mask),
        ]
        .into();
        let locals = vec!["10.100.0.1".to_string()];
        let me = Prober {
            my_id: "me",
            locals: &locals,
            bind_ifaces: &bind,
            masks: &masks,
            timeout: Duration::from_millis(1),
        };
        assert!(me.probes("10.100.0.1", "10.100.0.2"));
        assert!(!me.probes("10.100.0.1", "10.101.0.2"));
        assert!(!me.probes("10.101.0.1", "10.100.0.2"));
        // An unbound address routes, so a peer behind a router still counts.
        assert!(me.probes("192.168.1.70", "192.168.3.7"));
        // A bound address with no known netmask probes everything.
        let none = BTreeMap::new();
        let me = Prober { masks: &none, ..me };
        assert!(me.probes("10.100.0.1", "10.101.0.2"));
    }

    fn table(rows: &[(&str, &str, bool)]) -> ProbeTable {
        let mut t = ProbeTable::new();
        for (local, remote, ok) in rows {
            t.entry(local.to_string()).or_default().insert(
                remote.to_string(),
                PairProbe {
                    ok: *ok,
                    rtt_ms: 0,
                    last_ok_ms: None,
                    error: String::new(),
                    neighbour_mac: None,
                    direct: None,
                },
            );
        }
        t
    }

    #[test]
    fn the_arp_table_gives_a_complete_entry_on_its_device() {
        let t = "IP address       HW type     Flags       HW address            Mask     Device\n\
                 10.0.0.2         0x1         0x2         AA:bb:cc:00:00:02     *        p1\n\
                 10.0.0.2         0x1         0x2         aa:bb:cc:00:00:99     *        p2\n\
                 10.0.0.3         0x1         0x0         00:00:00:00:00:00     *        p1\n";
        assert_eq!(
            arp_entry(t, "10.0.0.2", "p1").as_deref(),
            Some("aa:bb:cc:00:00:02")
        );
        assert_eq!(
            arp_entry(t, "10.0.0.2", "p2").as_deref(),
            Some("aa:bb:cc:00:00:99")
        );
        assert_eq!(arp_entry(t, "10.0.0.3", "p1"), None);
        assert_eq!(arp_entry(t, "10.0.0.4", "p1"), None);
    }

    #[test]
    fn only_rdma_tagged_addresses_bind_an_interface() {
        let ifaces = map(&[("10.0.0.1", "enp1s0f0np0"), ("192.168.1.70", "eno1")]);
        let tags = BTreeMap::from([
            (
                "10.0.0.1".to_string(),
                vec!["connectx".to_string(), "rdma".to_string()],
            ),
            ("192.168.1.70".to_string(), vec!["lan".to_string()]),
        ]);
        assert_eq!(
            fabric_ifaces(ifaces, &tags),
            map(&[("10.0.0.1", "enp1s0f0np0")])
        );
    }

    /// A reaches B's port-1 address over the cable, and B also answers for
    /// its port-2 address on that same cable.
    #[test]
    fn a_port_reaching_two_peer_interfaces_is_ambiguous() {
        let bind = map(&[("10.0.0.1", "p1"), ("10.0.0.3", "p2")]);
        let peer = map(&[("10.0.0.2", "q1"), ("10.0.0.4", "q2")]);
        let t = table(&[
            ("10.0.0.1", "10.0.0.2", true),
            ("10.0.0.1", "10.0.0.4", true),
            ("10.0.0.3", "10.0.0.2", false),
            ("10.0.0.3", "10.0.0.4", true),
        ]);
        let got = ambiguous_ports(&t, &bind, &peer);
        assert_eq!(
            got,
            BTreeMap::from([(
                "10.0.0.1".to_string(),
                vec!["10.0.0.2".to_string(), "10.0.0.4".to_string()]
            )])
        );
    }

    /// Two addresses on one peer interface, a LAN address that reaches
    /// everything, and failed pairs are all ordinary.
    #[test]
    fn one_peer_interface_or_an_unbound_local_is_not_ambiguous() {
        let bind = map(&[("10.0.0.1", "p1")]);
        let peer = map(&[("10.0.0.2", "q1"), ("10.0.0.5", "q1"), ("10.0.0.4", "q2")]);
        let t = table(&[
            ("10.0.0.1", "10.0.0.2", true),
            ("10.0.0.1", "10.0.0.5", true),
            ("10.0.0.1", "10.0.0.4", false),
            ("192.168.1.70", "10.0.0.2", true),
            ("192.168.1.70", "10.0.0.4", true),
        ]);
        assert!(ambiguous_ports(&t, &bind, &peer).is_empty());
    }

    /// Two answers from each address's own MAC mean the wire reaches both
    /// interfaces, as on a DGX Spark, whose QSFP port is two interfaces.
    #[test]
    fn two_interfaces_on_one_wire_are_not_ambiguous() {
        let bind = map(&[("10.100.1.1", "p1")]);
        let peer = map(&[("10.100.1.2", "q1"), ("10.100.5.2", "q5")]);
        let mut t = table(&[
            ("10.100.1.1", "10.100.1.2", true),
            ("10.100.1.1", "10.100.5.2", true),
        ]);
        for c in t.get_mut("10.100.1.1").unwrap().values_mut() {
            c.direct = Some(true);
        }
        assert!(ambiguous_ports(&t, &bind, &peer).is_empty());
        // One answer from another port's MAC is the far box answering ARP.
        t.get_mut("10.100.1.1")
            .unwrap()
            .get_mut("10.100.5.2")
            .unwrap()
            .direct = Some(false);
        assert_eq!(ambiguous_ports(&t, &bind, &peer).len(), 1);
    }

    /// A peer address with no known interface counts as its own.
    #[test]
    fn an_unknown_peer_interface_counts_as_another() {
        let bind = map(&[("10.0.0.1", "p1")]);
        let peer = map(&[("10.0.0.2", "q1")]);
        let t = table(&[
            ("10.0.0.1", "10.0.0.2", true),
            ("10.0.0.1", "10.0.0.9", true),
        ]);
        assert_eq!(ambiguous_ports(&t, &bind, &peer).len(), 1);
    }

    /// The probe connects through a bound interface, and through the
    /// address bind alone when the kernel refuses the interface.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_probe_connects_bound_to_its_interface() {
        use super::connect_from;
        use std::time::Duration;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let t = Duration::from_secs(2);
        connect_from("127.0.0.1", Some("lo"), "127.0.0.1", port, t).unwrap();
        connect_from("127.0.0.1", Some("no-such-if0"), "127.0.0.1", port, t).unwrap();
    }

    fn v(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| s.to_string()).collect()
    }

    /// The reported tombstone: one box registered as 192.168.1.93, came back
    /// identifying as 10.103.0.93, and the first entry stayed dead in every
    /// peer's table for as long as the process lived. Both entries hold the
    /// same address list, which is what makes them one box.
    #[test]
    fn a_renumbered_node_matches_its_own_old_entry() {
        let arriving = v(&["192.168.1.93", "10.103.0.93"]);
        let old = v(&["192.168.1.93", "10.103.0.93"]);
        assert!(same_box(&arriving, &old));
    }

    /// One address in common is enough: an entry recorded before a box had
    /// its fabric address lists only the address it had then.
    #[test]
    fn one_address_in_common_is_enough() {
        assert!(same_box(
            &v(&["192.168.1.93", "10.103.0.93"]),
            &v(&["192.168.1.93"])
        ));
    }

    /// Different boxes keep their entries, which is what stops this from
    /// eating the mesh.
    #[test]
    fn separate_boxes_do_not_match() {
        assert!(!same_box(
            &v(&["192.168.1.93", "10.103.0.93"]),
            &v(&["192.168.1.77", "10.100.0.2"])
        ));
    }

    /// Loopback is on every box, so two nodes that both list it are not
    /// thereby one node.
    #[test]
    fn loopback_alone_identifies_nothing() {
        assert!(!same_box(
            &v(&["127.0.0.1", "10.103.0.93"]),
            &v(&["127.0.0.1"])
        ));
        assert!(!same_box(&v(&["::1"]), &v(&["::1", "10.100.0.2"])));
        // A real address alongside it still matches.
        assert!(same_box(
            &v(&["127.0.0.1", "10.103.0.93"]),
            &v(&["127.0.0.1", "10.103.0.93"])
        ));
    }

    #[test]
    fn an_empty_list_matches_nothing() {
        assert!(!same_box(&v(&[]), &v(&["10.100.0.2"])));
        assert!(!same_box(&v(&["10.100.0.2"]), &v(&[])));
    }
}
