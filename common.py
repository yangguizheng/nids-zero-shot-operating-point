"""Shared definitions for Project 3 (v2): field-group missingness, template partitions & exporter profiles."""
import os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent

# Model inputs strictly exclude IPs, L4 ports, absolute start/end timestamps, Label, Attack.
CORE = [
    'PROTOCOL', 'L7_PROTO', 'IN_BYTES', 'IN_PKTS',
    'OUT_BYTES', 'OUT_PKTS', 'TCP_FLAGS', 'FLOW_DURATION_MILLISECONDS',
]
GROUPS = {
    'tcp':     ['CLIENT_TCP_FLAGS', 'SERVER_TCP_FLAGS', 'TCP_WIN_MAX_IN', 'TCP_WIN_MAX_OUT'],
    'ttl_len': ['MIN_TTL', 'MAX_TTL', 'LONGEST_FLOW_PKT', 'SHORTEST_FLOW_PKT', 'MIN_IP_PKT_LEN', 'MAX_IP_PKT_LEN'],
    'rate':    ['SRC_TO_DST_SECOND_BYTES', 'DST_TO_SRC_SECOND_BYTES',
                'SRC_TO_DST_AVG_THROUGHPUT', 'DST_TO_SRC_AVG_THROUGHPUT', 'DURATION_IN', 'DURATION_OUT'],
    'retx':    ['RETRANSMITTED_IN_BYTES', 'RETRANSMITTED_IN_PKTS',
                'RETRANSMITTED_OUT_BYTES', 'RETRANSMITTED_OUT_PKTS'],
    'hist':    ['NUM_PKTS_UP_TO_128_BYTES', 'NUM_PKTS_128_TO_256_BYTES',
                'NUM_PKTS_256_TO_512_BYTES', 'NUM_PKTS_512_TO_1024_BYTES', 'NUM_PKTS_1024_TO_1514_BYTES'],
    'iat_fwd': ['SRC_TO_DST_IAT_MIN', 'SRC_TO_DST_IAT_MAX', 'SRC_TO_DST_IAT_AVG', 'SRC_TO_DST_IAT_STDDEV'],
    'iat_bwd': ['DST_TO_SRC_IAT_MIN', 'DST_TO_SRC_IAT_MAX', 'DST_TO_SRC_IAT_AVG', 'DST_TO_SRC_IAT_STDDEV'],
    'app':     ['ICMP_TYPE', 'ICMP_IPV4_TYPE', 'DNS_QUERY_ID', 'DNS_QUERY_TYPE',
                'DNS_TTL_ANSWER', 'FTP_COMMAND_RET_CODE'],
}

ALLG = list(GROUPS)
COLS = CORE + [c for g in ALLG for c in GROUPS[g]]
assert len(COLS) == 47 and len(set(COLS)) == 47

CORE_IDX = np.arange(len(CORE))
GIDX = {}
_p = len(CORE)
for _g in ALLG:
    GIDX[_g] = np.arange(_p, _p + len(GROUPS[_g]))
    _p += len(GROUPS[_g])

GDROP = [g for g in os.environ.get('GDROP', '').split(',') if g]
assert all(g in GROUPS for g in GDROP)
GNAMES = [g for g in ALLG if g not in GDROP]
TAG = 'main' if not GDROP else 'no_' + '_'.join(GDROP)
NG = len(GNAMES)
NT = 1 << NG
FULL = NT - 1


def mask_cols(mask):
    parts = [CORE_IDX] + [GIDX[g] for i, g in enumerate(GNAMES) if (mask >> i) & 1]
    return np.concatenate(parts)


def mask_bits(mask):
    return np.array([(mask >> i) & 1 for i in range(NG)], dtype=np.float32)


def missing_cols(mask):
    parts = [GIDX[g] for i, g in enumerate(GNAMES) if not ((mask >> i) & 1)]
    return np.concatenate(parts) if parts else np.array([], dtype=int)


def groups_to_mask(names):
    m = 0
    for i, g in enumerate(GNAMES):
        if g in names:
            m |= (1 << i)
    return m


def exporter_profiles():
    """Eight simulated exporter profile templates (H5 non-exchangeable stress test)."""
    specs = {
        'P1_NetFlowV5':        [],
        'P2_CoreTCP':          ['tcp'],
        'P3_CoreTTLLen':       ['ttl_len'],
        'P4_CoreRateHist':     ['rate', 'hist'],
        'P5_CoreIAT':          ['iat_fwd', 'iat_bwd'],
        'P6_NoTTL_Privacy':    [g for g in GNAMES if g != 'ttl_len'],
        'P7_NoIAT_FastSwitch': [g for g in GNAMES if g not in ('iat_fwd', 'iat_bwd', 'hist')],
        'P8_EdgeLight':        ['tcp', 'retx', 'app'],
    }
    return {k: groups_to_mask([g for g in v if g in GNAMES]) for k, v in specs.items()}


def partition(pseed):
    """Split templates into exposed E (3/16), validation V (3/16), test T (10/16). E always holds 0 and FULL."""
    n = NT
    nE = n * 3 // 16
    nV = n * 3 // 16
    rng = np.random.default_rng(1000 + pseed)
    rest = [m for m in range(n) if m not in (0, FULL)]
    rng.shuffle(rest)
    E = [0, FULL] + rest[:nE - 2]
    V = rest[nE - 2:nE - 2 + nV]
    T = rest[nE - 2 + nV:]
    assert len(set(E + V + T)) == n and len(E) == nE and len(V) == nV
    return sorted(E), sorted(V), sorted(T)


CORPORA = {'UNSW': 'NF-UNSW-NB15-v3', 'ToN': 'NF-ToN-IoT-v3'}
ALLCORP = {'UNSW': 'NF-UNSW-NB15-v3', 'ToN': 'NF-ToN-IoT-v3', 'CIC': 'NF-CSE-CIC-IDS2018-v3'}
SHA = {
    'UNSW': '780ae4846881a047d1c8ddb08cdbae17ab9dcb8acbbd42982e45bab07beb8d59',
    'ToN':  '074edcc2cf1e75b7dc7098acd628525d4c0a23e9d60ed43ff379edddf31c8a21',
    'CIC':  'b11d1d4c244d06b050c8782e053b94dd9397eee1d2f84b34f7e15806b13b93ca',
}
SAMPLE_SEED = 81311
MIN_POS_TRAIN, MIN_POS_TEST, MIN_NEG_TEST, MIN_NEG_CAL = 100, 100, 1000, 1000
