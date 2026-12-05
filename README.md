# Lidl Parking (Digital Twin)

A **Software-in-the-Loop (SiL)** digital twin that simulates and visualizes the
parking lot of a Lidl store, and evaluates how a predictive controller improves
throughput compared to a baseline.

## Overview

Two scenarios run in parallel on the **same customer demand**, for a fair comparison:

1. **Baseline simulation (no Digital Twin)** — normal checkout operation, no control.
2. **Digital Twin with prediction** — estimates occupancy `+H` minutes ahead and
   opens checkouts earlier to prevent congestion.

```
Demand ──▶ ParkingSimulator ──(state)──▶ DigitalTwin
               ▲                              │
               └────────(barrier, tills)──────┘
```

## Components

| File                      | Description                                                                  |
| :------------------------ | :--------------------------------------------------------------------------- |
| `digital_twin_parking.py` | Python SiL simulation engine (two scenarios, shared demand, metrics & plots) |
| `parking_visual.html`     | Interactive in-browser visualization using the same logic and parameters     |

## Tech Stack

- Python (NumPy, Matplotlib)
- HTML / CSS / JavaScript (visualization)

## Getting Started

### Python simulation

```bash
pip install numpy matplotlib
python digital_twin_parking.py
# with options:
python digital_twin_parking.py --capacity 120 --horizon 45
python digital_twin_parking.py --help
```

Runs locally or on Google Colab.

### Visualization

Open `parking_visual.html` in any modern web browser.

## Author

**Theodosios Stamoglou** ([@Godose](https://github.com/Godose))
Computer, Informatics & Telecommunications Engineering — International Hellenic University
