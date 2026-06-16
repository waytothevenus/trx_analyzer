"""
Bittensor Coldkey Relationship Analyzer (multi-hop)
===================================================

Given a list of Bittensor (Subtensor / SS58) coldkey addresses, this script:

  1. Pulls each coldkey's full TAO transfer history from the TaoStats API.
  2. Performs a BOUNDED BFS expansion over the transfer graph: for every
     input coldkey, it also surveys the counterparties' counterparties, up to
     `--depth` hops. To keep this tractable on a chain with millions of
     addresses, expansion is constrained by:
        --depth           max BFS hops from any input coldkey
        --max-addresses   hard cap on total addresses surveyed
        --fanout-cap      addresses with more counterparties than this are
                          treated as HUBS (exchanges, validators, mining
                          pools) — we keep their transfers but do NOT recurse
                          through them
        --min-expand-tao  ignore dust edges when deciding what to expand into
        KNOWN_EXCHANGES   addresses that are always treated as hubs
  3. With the expanded graph in hand, it runs relationship heuristics for
     every pair of input coldkeys:
        a. Direct transfer between the two.
        b. Transitive path (A → X → Y → B) through the surveyed graph.
        c. Shared funder / shared destination (non-hub).
        d. Shared subgraph (non-hub addresses reachable from both).
        e. Round-trip with matching amount and short delay.
        f. Temporal correlation (both received the same amount in a window).
     Evidence accumulates into a per-pair score and a verdict.
  4. Groups input coldkeys into "wallet clusters" via union-find.

Truthful caveats
----------------
- "Survey ALL connected accounts" is impossible on any real chain — the graph
  is dense and most addresses are 2–3 hops from every other address through
  exchanges. The hub filter is what makes this analysis meaningful.
- Heuristic scores are *evidence*, not proof. Tune the weights for your case.
- Without an indexer (TaoStats) you cannot get transfer history efficiently.

Usage
-----
    export TAOSTATS_API_KEY=...
    python coldkey_relationship_analyzer.py \
        --depth 2 --max-addresses 500 --fanout-cap 50 \
        5Fxxx... 5Gxxx...
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Iterator

import requests


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TAOSTATS_BASE = "https://api.taostats.io/api"
TAOSTATS_TRANSFER_ENDPOINT = f"{TAOSTATS_BASE}/transfer/v1"
PAGE_LIMIT = 200
RATE_SLEEP_SEC = 0.25
RAO_PER_TAO = 1_000_000_000
TEMPORAL_WINDOW = timedelta(hours=6)
AMOUNT_TOLERANCE = 0.02

DEFAULT_MAX_DEPTH = 2
DEFAULT_MAX_ADDRESSES = 500
DEFAULT_FANOUT_CAP = 50
DEFAULT_MIN_EXPAND_TAO = 0.1
DEFAULT_MAX_PATH_HOPS = 4

# Seed list of known CEX / DEX / bridge addresses to ignore entirely.
# In practice we also auto-detect these from TaoStats tags at runtime — see
# TAG_KEYWORDS below. Anything matching either gets treated as a hub:
# we never expand through it, and we never count it as relationship evidence.
KNOWN_EXCHANGES: set[str] = {
    "5FFApaS75bv5pJHfAp2FVLBj9ZaXuFDjEypsaBNc1wCfe52v",
    "5HK5tp6t2S59DywmHRWPBVJeJ86T61KjurYqeooqj8sREpeN",
    "5GeRjQYsobRWFnrbBmGe5ugme3rfnDVF69N45YtdBpUFsJG8",
}

# Case-insensitive substrings in TaoStats `tag` / `name` fields that mark an
# address as off-limits for clustering analysis. Any address whose tag contains
# any of these is auto-added to the exchange/DEX skip-set.
TAG_KEYWORDS: tuple[str, ...] = (
    "binance", "mexc", "kraken", "kucoin", "gate", "gate.io", "okx",
    "bitget", "huobi", "htx", "bybit", "coinbase", "bittrex", "crypto.com",
    "bingx", "bitfinex", "upbit", "bithumb",
    "exchange", "cex", "hot wallet", "deposit", "withdraw",
    "dex", "swap", "amm", "liquidity", "router", "pool",
    "bridge", "wormhole", "wtao", "ethereum bridge", "evm",
    "faucet",
)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Transfer:
    block_number: int
    timestamp: datetime
    from_addr: str
    to_addr: str
    amount_rao: int
    extrinsic_hash: str | None = None

    @property
    def amount_tao(self) -> float:
        return self.amount_rao / RAO_PER_TAO


@dataclass
class AddressHistory:
    address: str
    transfers: list[Transfer] = field(default_factory=list)

    def counterparties(self) -> set[str]:
        out: set[str] = set()
        for t in self.transfers:
            if t.from_addr == self.address:
                out.add(t.to_addr)
            elif t.to_addr == self.address:
                out.add(t.from_addr)
        return out

    def funders(self) -> set[str]:
        return {t.from_addr for t in self.transfers if t.to_addr == self.address}

    def destinations(self) -> set[str]:
        return {t.to_addr for t in self.transfers if t.from_addr == self.address}


@dataclass
class Graph:
    """The expanded survey universe: every address we actually fetched."""
    histories: dict[str, AddressHistory] = field(default_factory=dict)
    depths: dict[str, int] = field(default_factory=dict)
    hubs: set[str] = field(default_factory=set)
    seeds: list[str] = field(default_factory=list)
    skipped_unfetched: set[str] = field(default_factory=set)
    # CEX/DEX/bridge addresses identified at runtime via TaoStats tagging
    tagged_exchanges: set[str] = field(default_factory=set)
    address_tags: dict[str, str] = field(default_factory=dict)

    @property
    def exchanges(self) -> set[str]:
        return KNOWN_EXCHANGES | self.tagged_exchanges

    def neighbors(self, addr: str) -> set[str]:
        h = self.histories.get(addr)
        return h.counterparties() if h else set()

    def all_transfers(self) -> Iterator[Transfer]:
        for h in self.histories.values():
            yield from h.transfers

    def is_blocked(self, addr: str) -> bool:
        return addr in self.exchanges or addr in self.hubs


# ---------------------------------------------------------------------------
# TaoStats client
# ---------------------------------------------------------------------------

class TaoStatsClient:
    def __init__(self, api_key: str | None):
        self.session = requests.Session()
        headers = {"accept": "application/json"}
        if api_key:
            headers["Authorization"] = api_key
        self.session.headers.update(headers)
        self.calls = 0
        # Populated as we parse responses — any address TaoStats tags as
        # a known CEX/DEX/bridge/etc. is auto-added here.
        self.tagged_exchanges: set[str] = set()
        self.address_tags: dict[str, str] = {}

    def _record_tag(self, addr: str | None, tag: str | None) -> None:
        if not addr or not tag:
            return
        tag = tag.strip()
        if not tag:
            return
        self.address_tags[addr] = tag
        if any(kw in tag.lower() for kw in TAG_KEYWORDS):
            self.tagged_exchanges.add(addr)

    def fetch_transfers(self, address: str, max_pages: int = 50) -> list[Transfer]:
        transfers: list[Transfer] = []
        seen_ids: set[str] = set()
        for direction in ("from", "to"):
            page = 1
            while page <= max_pages:
                params = {
                    direction: address,
                    "limit": PAGE_LIMIT,
                    "page": page,
                    "order": "block_number_desc",
                }
                self.calls += 1
                resp = self.session.get(
                    TAOSTATS_TRANSFER_ENDPOINT, params=params, timeout=30
                )
                if resp.status_code == 429:
                    time.sleep(2.0)
                    continue
                resp.raise_for_status()
                payload = resp.json()
                data = payload.get("data") or []
                if not data:
                    break
                for row in data:
                    key = row.get("id") or row.get("extrinsic_hash") or (
                        f'{row.get("block_number")}:'
                        f'{(row.get("from") or {}).get("ss58")}:'
                        f'{(row.get("to") or {}).get("ss58")}:'
                        f'{row.get("amount")}'
                    )
                    if key in seen_ids:
                        continue
                    seen_ids.add(key)
                    # Capture tags before parsing
                    f_obj, t_obj = row.get("from") or {}, row.get("to") or {}
                    self._record_tag(
                        f_obj.get("ss58"),
                        f_obj.get("tag") or f_obj.get("name") or f_obj.get("label"),
                    )
                    self._record_tag(
                        t_obj.get("ss58"),
                        t_obj.get("tag") or t_obj.get("name") or t_obj.get("label"),
                    )
                    t = _parse_transfer(row)
                    if t.from_addr and t.to_addr:
                        transfers.append(t)
                pagination = payload.get("pagination") or {}
                if page >= (pagination.get("total_pages") or page):
                    break
                page += 1
                time.sleep(RATE_SLEEP_SEC)
        return transfers


def _parse_transfer(row: dict[str, Any]) -> Transfer:
    from_addr = (
        (row.get("from") or {}).get("ss58")
        or row.get("from_address")
        or row.get("from_ss58")
    )
    to_addr = (
        (row.get("to") or {}).get("ss58")
        or row.get("to_address")
        or row.get("to_ss58")
    )
    amount_raw = row.get("amount") or row.get("amount_rao") or 0
    amount_rao = int(amount_raw) if isinstance(amount_raw, (int, str)) else 0
    ts_raw = row.get("timestamp") or row.get("block_timestamp")
    if isinstance(ts_raw, (int, float)):
        ts = datetime.fromtimestamp(ts_raw, tz=timezone.utc)
    elif isinstance(ts_raw, str):
        ts = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
    else:
        ts = datetime.now(tz=timezone.utc)
    return Transfer(
        block_number=int(row.get("block_number") or 0),
        timestamp=ts,
        from_addr=from_addr,
        to_addr=to_addr,
        amount_rao=amount_rao,
        extrinsic_hash=row.get("extrinsic_hash"),
    )


# ---------------------------------------------------------------------------
# BFS graph expansion
# ---------------------------------------------------------------------------

def expand_graph(
    client: TaoStatsClient,
    seeds: list[str],
    max_depth: int,
    max_addresses: int,
    fanout_cap: int,
    min_expand_tao: float,
) -> Graph:
    graph = Graph(seeds=list(seeds))
    for s in seeds:
        graph.depths[s] = 0
    frontier: list[str] = list(seeds)
    current_depth = 0

    while frontier and len(graph.histories) < max_addresses:
        next_frontier: list[str] = []
        for addr in frontier:
            if addr in graph.histories:
                continue
            if len(graph.histories) >= max_addresses:
                print(
                    f"[!] max-addresses cap ({max_addresses}) reached — stopping expansion",
                    file=sys.stderr,
                )
                break
            print(
                f"[*] depth={current_depth} fetching {addr}  "
                f"(surveyed={len(graph.histories)}, api_calls={client.calls})",
                file=sys.stderr,
            )
            try:
                transfers = client.fetch_transfers(addr)
            except Exception as exc:
                print(f"    !! fetch failed: {exc}", file=sys.stderr)
                continue
            history = AddressHistory(address=addr, transfers=transfers)
            graph.histories[addr] = history

            # Sync any newly-discovered exchange tags from the client into the graph
            graph.tagged_exchanges |= client.tagged_exchanges
            graph.address_tags.update(client.address_tags)

            # If this address is itself tagged as CEX/DEX/bridge, don't expand
            if addr in graph.exchanges and addr not in seeds:
                print(
                    f"    [tagged] {addr} tagged as "
                    f"'{graph.address_tags.get(addr, '?')}' — not expanding",
                    file=sys.stderr,
                )
                continue

            if current_depth >= max_depth:
                continue  # do not expand past max depth

            counterparties = history.counterparties()

            # Mark this address as a hub if it's too connected to expand through
            if addr not in seeds and len(counterparties) > fanout_cap:
                graph.hubs.add(addr)
                print(
                    f"    [hub] {addr} has {len(counterparties)} counterparties — not expanding",
                    file=sys.stderr,
                )
                continue

            # Pick significant counterparties for expansion
            edge_amounts: dict[str, int] = defaultdict(int)
            for t in transfers:
                other = t.to_addr if t.from_addr == addr else t.from_addr
                if other == addr:
                    continue
                edge_amounts[other] += t.amount_rao

            for cp, total_rao in edge_amounts.items():
                if cp in graph.exchanges:
                    continue  # CEX/DEX/bridge — never expand into
                if total_rao / RAO_PER_TAO < min_expand_tao:
                    graph.skipped_unfetched.add(cp)
                    continue
                if cp in graph.depths and graph.depths[cp] <= current_depth + 1:
                    continue
                graph.depths[cp] = current_depth + 1
                next_frontier.append(cp)

            time.sleep(RATE_SLEEP_SEC)

        # Filter out anything that became tagged as an exchange in the meantime
        frontier = [a for a in dict.fromkeys(next_frontier) if a not in graph.exchanges]
        current_depth += 1
        if current_depth > max_depth:
            break

    # Anyone in depths but not in histories was queued but not fetched
    for a in graph.depths:
        if a not in graph.histories:
            graph.skipped_unfetched.add(a)

    return graph


# ---------------------------------------------------------------------------
# Path-finding and subgraph analysis
# ---------------------------------------------------------------------------

def find_paths(
    graph: Graph, src: str, dst: str, max_hops: int, max_paths: int = 25
) -> list[list[str]]:
    """All simple paths src → dst with length ≤ max_hops, skipping hubs."""
    if src == dst:
        return []
    results: list[list[str]] = []
    stack: deque[tuple[str, list[str]]] = deque([(src, [src])])
    while stack and len(results) < max_paths:
        node, path = stack.popleft()
        if len(path) - 1 >= max_hops:
            continue
        for neighbor in graph.neighbors(node):
            if neighbor in path:
                continue
            if neighbor != dst and graph.is_blocked(neighbor):
                continue
            new_path = path + [neighbor]
            if neighbor == dst:
                results.append(new_path)
                if len(results) >= max_paths:
                    break
            else:
                stack.append((neighbor, new_path))
    return results


def reachable_from(graph: Graph, start: str) -> set[str]:
    """All non-hub addresses reachable from `start` within the surveyed graph."""
    if start not in graph.histories:
        return set()
    visited: set[str] = set()
    queue: deque[str] = deque([start])
    while queue:
        node = queue.popleft()
        if node in visited:
            continue
        visited.add(node)
        if graph.is_blocked(node) and node != start:
            continue
        for neighbor in graph.neighbors(node):
            if neighbor in visited:
                continue
            if graph.is_blocked(neighbor):
                visited.add(neighbor)  # count it as reachable but don't expand
                continue
            queue.append(neighbor)
    return visited


# ---------------------------------------------------------------------------
# Heuristics
# ---------------------------------------------------------------------------

@dataclass
class Evidence:
    kind: str
    weight: float
    detail: str


@dataclass
class PairReport:
    a: str
    b: str
    evidence: list[Evidence] = field(default_factory=list)

    @property
    def score(self) -> float:
        return sum(e.weight for e in self.evidence)


def _amounts_match(x: int, y: int, tol: float = AMOUNT_TOLERANCE) -> bool:
    if x == 0 or y == 0:
        return False
    return abs(x - y) / max(x, y) <= tol


def detect_direct_transfer(
    a: str, b: str, graph: Graph
) -> list[Evidence]:
    found: list[Evidence] = []
    seen: set[tuple] = set()
    for h_addr in (a, b):
        h = graph.histories.get(h_addr)
        if not h:
            continue
        for t in h.transfers:
            if {t.from_addr, t.to_addr} != {a, b}:
                continue
            key = (t.block_number, t.from_addr, t.to_addr, t.amount_rao)
            if key in seen:
                continue
            seen.add(key)
            found.append(
                Evidence(
                    kind="direct_transfer",
                    weight=8.0,
                    detail=(
                        f"{t.from_addr[:8]}… → {t.to_addr[:8]}…  "
                        f"{t.amount_tao:.4f} TAO  @block {t.block_number} "
                        f"({t.timestamp.isoformat()})"
                    ),
                )
            )
    return found


def detect_transitive_path(
    a: str, b: str, graph: Graph, max_hops: int
) -> list[Evidence]:
    out: list[Evidence] = []
    paths = find_paths(graph, a, b, max_hops)
    for path in paths:
        hops = len(path) - 1
        if hops <= 1:
            continue  # direct, already captured
        weight = max(7.0 - 1.5 * (hops - 1), 1.5)
        out.append(
            Evidence(
                kind=f"path_{hops}h",
                weight=weight,
                detail=" → ".join(f"{p[:8]}…" for p in path),
            )
        )
    return out


def detect_shared_counterparty(
    a: str, b: str, graph: Graph
) -> list[Evidence]:
    out: list[Evidence] = []
    ha, hb = graph.histories.get(a), graph.histories.get(b)
    if not ha or not hb:
        return out

    blocked = graph.exchanges | graph.hubs
    shared_funders = (ha.funders() & hb.funders()) - blocked
    for f in shared_funders:
        out.append(
            Evidence(kind="shared_funder", weight=4.0, detail=f"Both funded by {f}")
        )

    shared_dests = (ha.destinations() & hb.destinations()) - blocked
    for d in shared_dests:
        out.append(
            Evidence(kind="shared_destination", weight=3.0, detail=f"Both sent TAO to {d}")
        )
    return out


def detect_shared_subgraph(a: str, b: str, graph: Graph) -> list[Evidence]:
    reach_a = reachable_from(graph, a) - {a}
    reach_b = reachable_from(graph, b) - {b}
    shared = (reach_a & reach_b) - graph.exchanges - graph.hubs
    if not shared:
        return []
    weight = min(0.4 * len(shared), 6.0)
    sample = list(shared)[:3]
    return [
        Evidence(
            kind="shared_subgraph",
            weight=weight,
            detail=(
                f"{len(shared)} non-hub addresses reachable from both "
                f"(e.g. {', '.join(s[:8] + '…' for s in sample)})"
            ),
        )
    ]


def detect_round_trip(a: str, b: str, graph: Graph) -> list[Evidence]:
    out: list[Evidence] = []
    ha, hb = graph.histories.get(a), graph.histories.get(b)
    if not ha or not hb:
        return out
    blocked = graph.exchanges | graph.hubs
    out_a = [t for t in ha.transfers if t.from_addr == a and t.to_addr not in blocked]
    in_b = [t for t in hb.transfers if t.to_addr == b and t.from_addr not in blocked]
    for ta in out_a:
        for tb in in_b:
            if ta.to_addr != tb.from_addr:
                continue
            if tb.timestamp < ta.timestamp:
                continue
            if tb.timestamp - ta.timestamp > timedelta(days=2):
                continue
            if not _amounts_match(ta.amount_rao, tb.amount_rao, tol=0.05):
                continue
            out.append(
                Evidence(
                    kind="round_trip",
                    weight=6.0,
                    detail=(
                        f"{a[:8]}… → {ta.to_addr[:8]}… → {b[:8]}… "
                        f"~{ta.amount_tao:.4f} TAO, Δt={tb.timestamp - ta.timestamp}"
                    ),
                )
            )
    return out


def detect_temporal_funding(a: str, b: str, graph: Graph) -> list[Evidence]:
    out: list[Evidence] = []
    ha, hb = graph.histories.get(a), graph.histories.get(b)
    if not ha or not hb:
        return out
    a_in = sorted(
        (t for t in ha.transfers if t.to_addr == a), key=lambda t: t.timestamp
    )
    b_in = sorted(
        (t for t in hb.transfers if t.to_addr == b), key=lambda t: t.timestamp
    )
    for ta in a_in:
        for tb in b_in:
            dt = abs(ta.timestamp - tb.timestamp)
            if dt <= TEMPORAL_WINDOW and _amounts_match(ta.amount_rao, tb.amount_rao, 0.01):
                src_match = ta.from_addr == tb.from_addr
                if ta.from_addr in graph.exchanges:
                    continue
                w = 5.0 if src_match else 2.0
                out.append(
                    Evidence(
                        kind="temporal_funding",
                        weight=w,
                        detail=(
                            f"Both received {ta.amount_tao:.4f} TAO within {dt} "
                            f"(same source: {src_match})"
                        ),
                    )
                )
    return out


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def analyze(
    addresses: list[str],
    api_key: str | None,
    max_depth: int,
    max_addresses: int,
    fanout_cap: int,
    min_expand_tao: float,
    max_path_hops: int,
) -> dict[str, Any]:
    client = TaoStatsClient(api_key)
    graph = expand_graph(
        client,
        seeds=addresses,
        max_depth=max_depth,
        max_addresses=max_addresses,
        fanout_cap=fanout_cap,
        min_expand_tao=min_expand_tao,
    )

    reports: list[PairReport] = []
    for i, a in enumerate(addresses):
        for b in addresses[i + 1 :]:
            rep = PairReport(a=a, b=b)
            rep.evidence += detect_direct_transfer(a, b, graph)
            rep.evidence += detect_transitive_path(a, b, graph, max_path_hops)
            rep.evidence += detect_shared_counterparty(a, b, graph)
            rep.evidence += detect_shared_subgraph(a, b, graph)
            rep.evidence += detect_round_trip(a, b, graph)
            rep.evidence += detect_round_trip(b, a, graph)
            rep.evidence += detect_temporal_funding(a, b, graph)
            reports.append(rep)

    clusters = build_clusters(addresses, reports, threshold=4.0)

    return {
        "graph_stats": {
            "addresses_surveyed": len(graph.histories),
            "hubs_skipped": len(graph.hubs),
            "cex_dex_skipped": len(graph.exchanges),
            "addresses_known_but_unfetched": len(graph.skipped_unfetched),
            "total_transfers": sum(len(h.transfers) for h in graph.histories.values()),
            "api_calls": client.calls,
        },
        "histories": {
            a: {
                "transfer_count": len(graph.histories[a].transfers) if a in graph.histories else 0,
                "unique_counterparties": len(graph.histories[a].counterparties()) if a in graph.histories else 0,
                "total_in_tao": sum(
                    t.amount_tao for t in graph.histories.get(a, AddressHistory(a)).transfers
                    if t.to_addr == a
                ),
                "total_out_tao": sum(
                    t.amount_tao for t in graph.histories.get(a, AddressHistory(a)).transfers
                    if t.from_addr == a
                ),
                "bfs_depth": graph.depths.get(a, 0),
            }
            for a in addresses
        },
        "pairs": reports,
        "clusters": clusters,
        "hubs": sorted(graph.hubs),
        "exchanges": sorted(graph.exchanges),
        "address_tags": graph.address_tags,
    }


def build_clusters(
    addresses: list[str], reports: list[PairReport], threshold: float
) -> list[list[str]]:
    parent = {a: a for a in addresses}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: str, y: str) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    for rep in reports:
        if rep.score >= threshold:
            union(rep.a, rep.b)

    groups: dict[str, list[str]] = defaultdict(list)
    for a in addresses:
        groups[find(a)].append(a)
    return [g for g in groups.values() if len(g) > 1]


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_report(result: dict[str, Any]) -> None:
    print("=" * 78)
    print("BITTENSOR COLDKEY RELATIONSHIP REPORT")
    print("=" * 78)

    g = result["graph_stats"]
    print(
        f"\n[Graph survey]  surveyed={g['addresses_surveyed']}  "
        f"hubs_skipped={g['hubs_skipped']}  "
        f"cex_dex_skipped={g['cex_dex_skipped']}  "
        f"queued_but_unfetched={g['addresses_known_but_unfetched']}  "
        f"transfers={g['total_transfers']}  api_calls={g['api_calls']}"
    )

    print("\n[Per-address summary]")
    for addr, info in result["histories"].items():
        print(
            f"  {addr}\n"
            f"    transfers={info['transfer_count']}  "
            f"counterparties={info['unique_counterparties']}  "
            f"in={info['total_in_tao']:.4f} TAO  "
            f"out={info['total_out_tao']:.4f} TAO"
        )

    print("\n[Pairwise evidence]")
    for rep in sorted(result["pairs"], key=lambda r: -r.score):
        verdict = _verdict(rep.score)
        print(f"\n  {rep.a}  <->  {rep.b}")
        print(f"    score={rep.score:.1f}  verdict={verdict}")
        if not rep.evidence:
            print("    (no evidence found)")
            continue
        for e in rep.evidence[:30]:
            print(f"    [{e.kind:>22}] w={e.weight:>4.1f}  {e.detail}")
        if len(rep.evidence) > 30:
            print(f"    … and {len(rep.evidence) - 30} more")

    print("\n[Inferred clusters (score ≥ 4.0)]")
    if not result["clusters"]:
        print("  No clusters above threshold.")
    for i, cluster in enumerate(result["clusters"], 1):
        print(f"  Cluster {i}:")
        for a in cluster:
            print(f"    - {a}")

    if result["hubs"]:
        print("\n[Hub addresses skipped (high-fanout)]")
        for h in result["hubs"][:25]:
            tag = result["address_tags"].get(h)
            print(f"  - {h}" + (f"  ({tag})" if tag else ""))
        if len(result["hubs"]) > 25:
            print(f"  … and {len(result['hubs']) - 25} more")

    if result["exchanges"]:
        print("\n[CEX/DEX/bridge addresses skipped (tagged by TaoStats or in seed list)]")
        for e in result["exchanges"][:25]:
            tag = result["address_tags"].get(e, "manual list")
            print(f"  - {e}  ({tag})")
        if len(result["exchanges"]) > 25:
            print(f"  … and {len(result['exchanges']) - 25} more")
    print()


def _verdict(score: float) -> str:
    if score >= 10:
        return "VERY LIKELY RELATED"
    if score >= 6:
        return "LIKELY RELATED"
    if score >= 3:
        return "WEAK SIGNAL"
    return "NO SIGNAL"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _load_addresses(args: argparse.Namespace) -> list[str]:
    addrs: list[str] = []
    if args.file:
        with open(args.file) as fh:
            for line in fh:
                line = line.strip()
                if line and not line.startswith("#"):
                    addrs.append(line)
    addrs.extend(args.addresses)
    seen: set[str] = set()
    uniq: list[str] = []
    for a in addrs:
        if a not in seen:
            uniq.append(a)
            seen.add(a)
    return uniq


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bittensor coldkey relationship analyzer (multi-hop BFS)."
    )
    parser.add_argument("addresses", nargs="*", help="SS58 coldkey addresses")
    parser.add_argument("--file", help="Newline-delimited file of addresses")
    parser.add_argument("--depth", type=int, default=DEFAULT_MAX_DEPTH,
                        help=f"BFS expansion depth (default {DEFAULT_MAX_DEPTH})")
    parser.add_argument("--max-addresses", type=int, default=DEFAULT_MAX_ADDRESSES,
                        help=f"Hard cap on addresses surveyed (default {DEFAULT_MAX_ADDRESSES})")
    parser.add_argument("--fanout-cap", type=int, default=DEFAULT_FANOUT_CAP,
                        help=f"Treat addresses with > this many counterparties as hubs "
                             f"(default {DEFAULT_FANOUT_CAP})")
    parser.add_argument("--min-expand-tao", type=float, default=DEFAULT_MIN_EXPAND_TAO,
                        help=f"Only expand through edges ≥ this TAO total "
                             f"(default {DEFAULT_MIN_EXPAND_TAO})")
    parser.add_argument("--max-path-hops", type=int, default=DEFAULT_MAX_PATH_HOPS,
                        help=f"Max path length for transitive_path heuristic "
                             f"(default {DEFAULT_MAX_PATH_HOPS})")
    parser.add_argument("--exchange-list", help=(
        "Path to a file with extra CEX/DEX/bridge addresses to skip "
        "(one SS58 per line, # comments allowed). Merged with the built-in "
        "list and TaoStats-tagged addresses."
    ))
    parser.add_argument("--json", action="store_true",
                        help="Emit raw JSON instead of the formatted report")
    args = parser.parse_args()

    if args.exchange_list:
        with open(args.exchange_list) as fh:
            for line in fh:
                line = line.strip()
                if line and not line.startswith("#"):
                    KNOWN_EXCHANGES.add(line)

    addrs = _load_addresses(args)
    if len(addrs) < 2:
        parser.error("Need at least 2 coldkey addresses to compare.")

    api_key = os.environ.get("TAOSTATS_API_KEY")
    if not api_key:
        print(
            "[!] TAOSTATS_API_KEY is unset — TaoStats requires auth, expect 401s.",
            file=sys.stderr,
        )

    result = analyze(
        addrs,
        api_key=api_key,
        max_depth=args.depth,
        max_addresses=args.max_addresses,
        fanout_cap=args.fanout_cap,
        min_expand_tao=args.min_expand_tao,
        max_path_hops=args.max_path_hops,
    )

    if args.json:
        def _default(o):
            if isinstance(o, datetime):
                return o.isoformat()
            if hasattr(o, "__dict__"):
                return o.__dict__
            raise TypeError(repr(o))

        print(json.dumps(result, default=_default, indent=2))
    else:
        print_report(result)


if __name__ == "__main__":
    main()
