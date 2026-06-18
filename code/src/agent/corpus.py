"""Power-systems knowledge corpus for RAG (H2 / Loop B ingredient (i)).

Concise, general domain facts — background knowledge, NOT ElecBench answers
(no leakage). Used to ground answers and the critic verifier.
"""
from __future__ import annotations

CORPUS = [
    # generation & balancing
    "In a power system, generation must continuously match load plus losses; imbalance shifts system frequency.",
    "Economic dispatch allocates output across committed generators to minimize total fuel cost subject to power balance and unit limits.",
    "Unit commitment decides which generators are on/off over a horizon, respecting minimum up/down times and start-up costs.",
    "Optimal power flow co-optimizes generation and voltages to minimize cost subject to network, thermal, and voltage constraints.",
    "Merit-order dispatch ranks generators by marginal cost; the marginal unit sets the system marginal price.",
    # frequency & reserves
    "Nominal grid frequency is 50 Hz in most of the world and 60 Hz in North America; tight deviation limits apply.",
    "Primary frequency control (governor droop) acts within seconds to arrest frequency deviations automatically.",
    "Secondary control (AGC) restores frequency to nominal and returns tie-line flows to schedule over minutes.",
    "Spinning reserve is online, synchronized capacity that can respond quickly; non-spinning reserve can start within minutes.",
    "Inertia from synchronous machines slows the rate of change of frequency (RoCoF) after a disturbance.",
    "High shares of inverter-based renewables reduce system inertia, increasing RoCoF and frequency-stability risk.",
    # voltage & reactive
    "Voltage is controlled locally via reactive power from generators, capacitors, reactors, and FACTS devices.",
    "Reactive power does not transmit well over long distances, so voltage support must be relatively local.",
    "Under-voltage can cause load shedding and motor stalling; over-voltage stresses insulation and equipment.",
    # black start & restoration
    "Black start is restoring a power system without relying on the external transmission network after a blackout.",
    "Black-start units (e.g., hydro, diesel, some gas turbines) can start without external grid supply.",
    "System restoration proceeds by energizing transmission paths, picking up load in blocks, and resynchronizing islands.",
    "During restoration, operators manage standing phase angle differences before closing tie breakers to avoid damage.",
    "Cranking power from a black-start unit energizes auxiliaries of larger non-black-start plants to bring them online.",
    "Restoration must balance small load blocks against available generation to keep frequency and voltage within limits.",
    # stability
    "Transient stability concerns whether synchronous machines stay in step after a large disturbance like a fault.",
    "Small-signal stability concerns damping of low-frequency oscillations between machines or areas.",
    "Voltage collapse can occur when the system cannot supply required reactive power as load increases.",
    "Protection relays isolate faults quickly to maintain stability and prevent equipment damage.",
    # power quality
    "Power quality disturbances include sags, swells, interruptions, harmonics, flicker, notches, and transients.",
    "A voltage sag is a short-duration reduction in RMS voltage, often from faults or large motor starts.",
    "A voltage swell is a short-duration increase in RMS voltage, often from load switching or capacitor energizing.",
    "Harmonics are sinusoidal components at integer multiples of the fundamental, distorting the waveform; THD quantifies them.",
    "Flicker is a perceptible variation in light output caused by fluctuating voltage, often from arc furnaces.",
    "An interruption is a near-total loss of voltage; oscillatory and impulsive transients are fast voltage excursions.",
    "Total harmonic distortion (THD) is the ratio of harmonic content RMS to the fundamental RMS.",
    # monitoring & SCADA
    "SCADA systems acquire telemetry from RTUs/PLCs and let operators supervise and control grid assets remotely.",
    "State estimation filters redundant measurements to produce a best estimate of the system operating state.",
    "Phasor measurement units (PMUs) provide GPS-time-synchronized voltage/current phasors at high rates.",
    "Bad-data detection in state estimation flags measurements inconsistent with the network model.",
    "Contingency analysis (N-1) checks that the system remains secure after any single credible component outage.",
    # transformers & assets
    "Transformer oil temperature reflects loading and cooling; sustained overtemperature accelerates insulation aging.",
    "Hot-spot temperature, not just top-oil temperature, drives transformer insulation life.",
    "Overloading a transformer raises oil and winding temperatures and shortens its service life.",
    "Dissolved gas analysis (DGA) of transformer oil helps detect incipient faults like arcing or overheating.",
    # renewables & storage
    "Solar PV output is variable and non-dispatchable, peaking midday and zero at night.",
    "Wind output is variable and weather-driven, often higher overnight and in some seasons.",
    "Battery energy storage can provide fast frequency response, peak shaving, and renewable smoothing.",
    "Curtailment reduces renewable output when generation exceeds demand or network limits.",
    "Pumped-storage hydro stores energy by pumping water uphill and generates by releasing it.",
    # markets
    "Day-ahead markets clear generation schedules and prices the day before delivery.",
    "Real-time/balancing markets correct deviations between day-ahead schedules and actual conditions.",
    "Locational marginal prices (LMP) reflect energy, congestion, and loss components at each node.",
    "Ancillary services markets procure reserves, regulation, and voltage support separately from energy.",
    # load
    "Electricity demand has strong daily and weekly cycles, with weekday peaks and lower weekend/overnight load.",
    "Demand is sensitive to weather (heating/cooling) and to holidays, which lower commercial/industrial load.",
    "Load forecasting underpins unit commitment, dispatch, and reserve sizing.",
    # cybersecurity
    "ICS/SCADA security must address remote access, protocol weaknesses, and integrity of control commands.",
    "Defense-in-depth, network segmentation, and anomaly detection help protect critical grid infrastructure.",
]


def get_corpus():
    return list(CORPUS)
