#!/usr/bin/env python3
"""Ennusta sijainti WiFi-signaalien perusteella decision tree -mallilla.

Skannaa jatkuvasti ja tulostaa ennusteen. Lopeta Ctrl+C:llä.
"""

import pickle
import subprocess
import time
import warnings

import pandas as pd

# Malli on pickletty sklearn 1.6.1:llä, mutta ympäristössä on uudempi versio.
# Varoitus on vain huomautus - estetaan se, jotta tuloste pysyy siistinä.
warnings.filterwarnings("ignore", category=UserWarning)

SCAN_INTERVAL = 5  # sekuntia skannausten välillä

with open("wifi_decision_tree_pivot_v1-x_columns.pickle", "rb") as f:
    bssids = pickle.load(f)

with open("wifi_decision_tree_pivot_v1_class.pickle", "rb") as f:
    model = pickle.load(f)


def scan():
    """Palauta listan (bssid, signaali 0-100) näkyvistä tukiasemista."""
    output = subprocess.run(
        ["nmcli", "-t", "-f", "BSSID,SSID,SIGNAL", "dev", "wifi", "list", "--rescan", "yes"],
        capture_output=True, text=True,
    ).stdout

    access_points = []
    for line in output.splitlines():
        # nmcli escapettaa MAC-osoitteen kaksoispisteet: 00\:11\:22 -> viivoiksi
        parts = line.replace("\\:", "-").split(":")
        if len(parts) == 3 and parts[2].isdigit():
            access_points.append((parts[0], int(parts[2])))
    return access_points


def predict_location():
    """Skannaa ja ennustaa sijainnin. Palauttaa (paikka, tunnettujen maara)."""
    detections = pd.DataFrame(0, index=[0], columns=bssids)
    found = 0
    for bssid, signal in scan():
        if bssid in detections.columns:
            detections.loc[0, bssid] = signal
            found += 1

    ennuste = model.predict(detections)
    return ennuste[0], found


print("Skannataan jatkuvasti, Ctrl+C lopettaa.\n")
try:
    while True:
        paikka, found = predict_location()
        print(f"Tunnettuja tukiasemia: {found:2d}  |  Ennustettu paikka: {paikka}")
        time.sleep(SCAN_INTERVAL)
except KeyboardInterrupt:
    print("\nLopetetaan.")
