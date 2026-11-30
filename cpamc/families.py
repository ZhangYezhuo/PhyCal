from __future__ import annotations

import numpy as np

HISAR_CODES = {
    0: "BPSK", 10: "QPSK", 20: "8PSK", 30: "16PSK", 40: "32PSK", 50: "64PSK",
    1: "4QAM", 11: "8QAM", 21: "16QAM", 31: "32QAM", 41: "64QAM", 51: "128QAM", 61: "256QAM",
    2: "2FSK", 12: "4FSK", 22: "8FSK", 32: "16FSK",
    3: "4PAM", 13: "8PAM", 23: "16PAM",
    4: "AM-DSB", 14: "AM-DSB-SC", 24: "AM-USB", 34: "AM-LSB", 44: "FM", 54: "PM",
}

GROUPS = {
    "radio11": {
        "PSK": ["BPSK", "QPSK", "8PSK"], "QAM": ["QAM16", "QAM64"],
        "FSK/CPM": ["CPFSK", "GFSK"], "AM": ["AM-DSB", "AM-SSB"],
        "FM": ["WBFM"], "PAM": ["PAM4"],
    },
    "rml2018": {
        "PSK": ["BPSK", "QPSK", "8PSK", "16PSK", "32PSK", "OQPSK"],
        "QAM": ["16QAM", "32QAM", "64QAM", "128QAM", "256QAM"],
        "APSK": ["16APSK", "32APSK", "64APSK", "128APSK"],
        "ASK/OOK": ["OOK", "4ASK", "8ASK"],
        "AM": ["AM-SSB-WC", "AM-SSB-SC", "AM-DSB-WC", "AM-DSB-SC"],
        "FM": ["FM"], "CPM": ["GMSK"],
    },
    "hisarmod": {
        "Analog": ["AM-DSB", "AM-DSB-SC", "AM-USB", "AM-LSB", "FM", "PM"],
        "FSK": ["2FSK", "4FSK", "8FSK", "16FSK"],
        "PAM": ["4PAM", "8PAM", "16PAM"],
        "PSK": ["BPSK", "QPSK", "8PSK", "16PSK", "32PSK", "64PSK"],
        "QAM": ["4QAM", "8QAM", "16QAM", "32QAM", "64QAM", "128QAM", "256QAM"],
    },
}


def family_map(dataset: str, classes: list[str]) -> tuple[list[str], np.ndarray]:
    groups = GROUPS["radio11" if dataset in ("rml2016", "rml22") else dataset]
    names = list(groups)
    lookup = {label: i for i, labels in enumerate(groups.values()) for label in labels}
    if len(lookup) != sum(map(len, groups.values())) or set(classes) != set(lookup):
        raise ValueError(f"Class list does not match physical families: {dataset}: {classes}")
    return names, np.array([lookup[label] for label in classes], dtype=np.int64)
