# Task duration sources (AeroFlow AI)

Triangular min / mode / max in minutes, as written to `task_params.json`. Values are **manufacturer planning guidance** (ideal conditions, 100% load), not Logan measurements.

**Rule for min/max (all sourced rows):** min = mode x (observed min / observed mean) and max = mode x (observed max / observed mean) for the matching operation in S1 (B737-800, N = 78, 'before' rows: Tables 6, 8, 9, 10). These are relative spreads measured on one aircraft type at one airport, applied to every category, so they are an assumption for non-737 types.

**Mapping rules:** activity times exclude equipment positioning. Where compartments or galleys are worked in parallel (separate loaders/trucks), the longest one is used. Where they are staggered or worked in sequence by one vehicle, the elapsed time or the sum is used. Each row's `derivation` field gives the arithmetic.

## generic_narrow: Generic narrow-body (aircraft type unknown)

Seats [150, 184]: inferred: lowest and highest of the cited b737 (160-184) and a320 (150-180) seat ranges

| Task | min / mode / max | Evidence | Confidence | Source |
|---|---|---|---|---|
| DEPLANE | 4.8 / 8.2 / 11.8 | inferred | low | inferred from b737 + a320 rows; spread S1 |
| BAG_UNLOAD | 4.7 / 8.9 / 13.3 | inferred | low | inferred from b737 + a320 rows; spread S1 |
| INSPECT | 7.0 / 10.0 / 15.0 | assumed | low | not found; project placeholder |
| FUEL | 10.7 / 16.1 / 22.6 | inferred | low | inferred from b737 + a320 rows; spread S1 |
| CLEAN | 8.8 / 11.0 / 13.9 | inferred | low | inferred from b737 + a320 rows; spread S1 |
| CATER | 7.0 / 11.1 / 15.4 | inferred | low | inferred from b737 + a320 rows; spread S1 |
| BAG_LOAD | 3.5 / 10.9 / 20.4 | inferred | low | inferred from b737 + a320 rows; spread S1 |
| BOARD | 11.1 / 13.0 / 15.4 | inferred | low | inferred from b737 + a320 rows; spread S1 |
| PUSH | 3.0 / 4.0 / 7.0 | assumed | low | not found; project placeholder |

## b737: Boeing 737 family

Seats [160, 184]: 737-800 seating capacity: 160 two-class, 184 all-economy (Boeing, Next-Generation 737 Airplane Characteristics for Airport Planning, D6-58325-7 Rev C, Oct 2025, Sec. 2.1.3 General Characteristics: Model 737-800, p. 2-4, https://www.boeing.com/content/dam/boeing/v2/airports/acaps/737NG_REV_C.pdf); the turnaround chart (Sec. 5.2.4) assumes 162 passengers. Other 737 variants are not separately represented.

| Task | min / mode / max | Evidence | Confidence | Source |
|---|---|---|---|---|
| DEPLANE | 5.7 / 9.0 / 11.8 | published_planning_guidance | medium | B1, Sec. 5.2.4, p. 5-11; spread S1 |
| BAG_UNLOAD | 9.2 / 11.8 / 13.3 | published_planning_guidance | medium | B1, Sec. 5.2.4, p. 5-11; spread S1 |
| INSPECT | 7.0 / 10.0 / 15.0 | assumed | low | not found; project placeholder |
| FUEL | 10.9 / 16.2 / 22.6 | published_planning_guidance | medium | B1, Sec. 5.2.4, p. 5-11; spread S1 |
| CLEAN | 8.8 / 11.0 / 13.9 | published_planning_guidance | medium | B1, Sec. 5.2.4, p. 5-11; spread S1 |
| CATER | 7.0 / 9.0 / 10.5 | published_planning_guidance | medium | B1, Sec. 5.2.4, p. 5-11; spread S1 |
| BAG_LOAD | 9.2 / 15.8 / 20.4 | published_planning_guidance | medium | B1, Sec. 5.2.4, p. 5-11; spread S1 |
| BOARD | 12.0 / 13.5 / 15.4 | published_planning_guidance | medium | B1, Sec. 5.2.4, p. 5-11; spread S1 |
| PUSH | 3.0 / 4.0 / 7.0 | assumed | low | not found; project placeholder |

## a320: Airbus A320 family

Seats [150, 180]: A320: 150 seats typical two-class (12 F/C + 138 Y/C; AC 2-4-1 FIGURE-2-4-1-991-009-A01, Page 3, PDF p. 55) and 180 standard single-class (AC 2-1-1 table, PDF p. 30); Airbus, A320 Aircraft Characteristics - Airport and Maintenance Planning (AC), Rev. May 01/17 (copy hosted by SKYbrary), https://skybrary.aero/sites/default/files/bookshelf/2369.pdf. A319/A321 are not separately represented.

| Task | min / mode / max | Evidence | Confidence | Source |
|---|---|---|---|---|
| DEPLANE | 4.8 / 7.5 / 9.8 | published_planning_guidance | medium | A1, 5-2-0 pp. 1-3, Fig. 5-2-0-991-006-A01; spread S1 |
| BAG_UNLOAD | 4.7 / 6.0 / 6.7 | published_planning_guidance | medium | A1, 5-2-0 pp. 1-3, Fig. 5-2-0-991-006-A01; spread S1 |
| INSPECT | 7.0 / 10.0 / 15.0 | assumed | low | not found; project placeholder |
| FUEL | 10.7 / 16.0 / 22.4 | published_planning_guidance | low | A1, 5-2-0 pp. 1-3, Fig. 5-2-0-991-006-A01; spread S1 |
| CLEAN | 8.8 / 11.0 / 13.9 | inferred | low | inferred from B1 'Service cabin' 11.0 (A1 gives only an 'available time' window); spread S1 |
| CATER | 10.3 / 13.2 / 15.4 | published_planning_guidance | medium | A1, 5-2-0 pp. 1-3, Fig. 5-2-0-991-006-A01; spread S1 |
| BAG_LOAD | 3.5 / 6.0 / 7.8 | published_planning_guidance | medium | A1, 5-2-0 pp. 1-3, Fig. 5-2-0-991-006-A01; spread S1 |
| BOARD | 11.1 / 12.5 / 14.3 | published_planning_guidance | medium | A1, 5-2-0 pp. 1-3, Fig. 5-2-0-991-006-A01; spread S1 |
| PUSH | 3.0 / 4.0 / 7.0 | assumed | low | not found; project placeholder |

## regional: Regional jet (E-Jet / CRJ)

Seats [50, 88]: placeholder range; not replaced: the only regional chart obtained is for the E190 (98 seats standard, 106 maximum; APM 1901 Sec. 2), while this category mostly covers smaller E175/CRJ aircraft.

| Task | min / mode / max | Evidence | Confidence | Source |
|---|---|---|---|---|
| DEPLANE | 2.6 / 4.1 / 5.4 | published_planning_guidance | medium | E1, Sec. 05 Fig. 5.4, pp. 5-6 of 19; spread S1 |
| BAG_UNLOAD | 3.4 / 4.3 / 4.8 | published_planning_guidance | medium | E1, Sec. 05 Fig. 5.4, pp. 5-6 of 19; spread S1 |
| INSPECT | 7.0 / 10.0 / 15.0 | assumed | low | not found; project placeholder |
| FUEL | 7.8 / 11.7 / 16.4 | published_planning_guidance | medium | E1, Sec. 05 Fig. 5.4, pp. 5-6 of 19; spread S1 |
| CLEAN | 4.9 / 6.1 / 7.7 | published_planning_guidance | medium | E1, Sec. 05 Fig. 5.4, pp. 5-6 of 19; spread S1 |
| CATER | 5.4 / 7.0 / 8.2 | published_planning_guidance | medium | E1, Sec. 05 Fig. 5.4, pp. 5-6 of 19; spread S1 |
| BAG_LOAD | 4.1 / 7.1 / 9.2 | published_planning_guidance | medium | E1, Sec. 05 Fig. 5.4, pp. 5-6 of 19; spread S1 |
| BOARD | 5.4 / 6.1 / 7.0 | published_planning_guidance | medium | E1, Sec. 05 Fig. 5.4, pp. 5-6 of 19; spread S1 |
| PUSH | 1.2 / 2.0 / 2.6 | published_planning_guidance | low | E1, Sec. 05 Fig. 5.4, pp. 5-6 of 19; spread S1 |

## wide: Wide-body

Seats [290, 360]: 787-9: 290 dual-class seats (Boeing, 787 Airplane Characteristics for Airport Planning, D6-58333 Rev Q, Oct 2025, Sec. 2.1.2 General Characteristics: Model 787-9, p. 2-3) to 360 passengers assumed in the 787-9 turntime chart (Sec. 5.2.2, p. 5-9); https://www.boeing.com/content/dam/boeing/v2/airports/acaps/787_ACAP_Rev_Q.pdf. Other wide-bodies (767, 777, A330, A350) are not separately represented.

| Task | min / mode / max | Evidence | Confidence | Source |
|---|---|---|---|---|
| DEPLANE | 5.7 / 9.0 / 11.8 | published_planning_guidance | medium | B2, Sec. 5.2.2, p. 5-9; spread S1 |
| BAG_UNLOAD | 15.6 / 20.0 / 22.5 | published_planning_guidance | medium | B2, Sec. 5.2.2, p. 5-9; spread S1 |
| INSPECT | 12.6 / 18.0 / 27.0 | assumed | low | not found; project placeholder |
| FUEL | 23.4 / 35.0 / 48.9 | published_planning_guidance | medium | B2, Sec. 5.2.2, p. 5-9; spread S1 |
| CLEAN | 13.5 / 17.0 / 21.5 | published_planning_guidance | medium | B2, Sec. 5.2.2, p. 5-9; spread S1 |
| CATER | 14.0 / 18.0 / 21.0 | published_planning_guidance | medium | B2, Sec. 5.2.2, p. 5-9; spread S1 |
| BAG_LOAD | 15.1 / 26.0 / 33.6 | published_planning_guidance | medium | B2, Sec. 5.2.2, p. 5-9; spread S1 |
| BOARD | 17.8 / 20.0 / 22.9 | published_planning_guidance | medium | B2, Sec. 5.2.2, p. 5-9; spread S1 |
| PUSH | 5.4 / 7.2 / 12.6 | assumed | low | not found; project placeholder |

## Sources used

- **B1**: Boeing, *Next-Generation 737 Airplane Characteristics for Airport Planning*, D6-58325-7 Rev C, Oct 2025. https://www.boeing.com/content/dam/boeing/v2/airports/acaps/737NG_REV_C.pdf. Sec. 5.2.4 turnaround chart (737-800: 162 pax, 2 classes, 1 door, deplane 18/min, board 12/min, 2 belt loaders, 6875 gal, total 37.5 min). Sec. 2.1.3 p. 2-4 seats.
- **B2**: Boeing, *787 Airplane Characteristics for Airport Planning*, D6-58333 Rev Q, Oct 2025. https://www.boeing.com/content/dam/boeing/v2/airports/acaps/787_ACAP_Rev_Q.pdf. Sec. 5.2.2 787-9 turntime chart (360 pax, 1 door, deplane 40/min, board 25/min, 2 galley trucks, 29,654 gal with 4 nozzles). Sec. 2.1.2 p. 2-3 seats.
- **A1**: Airbus, *A320 Aircraft Characteristics - Airport and Maintenance Planning*, Rev. May 01/17 (copy hosted by SKYbrary). https://skybrary.aero/sites/default/files/bookshelf/2369.pdf. 5-2-0 assumptions plus the chart (TRT 44 min). A320 FUEL was measured from the chart bar because the text gives no flow time. Seats from 2-1-1 and 2-4-1. This is an older revision; the current Airbus copy could not be downloaded.
- **E1**: Embraer, *Embraer 190 Airport Planning Manual*, APM 1901 Rev 24, Nov 29 2024. https://embraer.com/media/jwsj1u1u/e190apm_apm_190-1.pdf. Sec. 05, 5.3, Fig. 5.4 (100% load, deplane 24/min, enplane 16/min, single fwd door, FWD/aft galleys and holds in parallel).
- **S1**: Szabo, Pilát, Makó, Korba, Čičváková, Kmec (2022), *Increasing the Efficiency of Aircraft Ground Handling - A Case Study*, Aerospace 9(1):2, doi:10.3390/aerospace9010002. https://www.mdpi.com/2226-4310/9/1/2. Tables 6, 8, 9, 10 (B737-800, mobile stairs).

Cross-check: with these values the simulator's parallel b737 turnaround averages about 38 min, close to the 37.5 min total in B1.

## Still placeholders (evidence `assumed`)

- **INSPECT** (all categories): none of the manufacturer charts or S1 gives a walk-around inspection time.
- **PUSH** (b737, a320, wide, generic_narrow): the Boeing charts show chocks-off/pushback as a 0.0-min milestone and the Airbus chart has no pushback bar. S1's A30 is 'engine start and roll-off' from a stand without a tug, so it was not used as a pushback mode. Regional PUSH uses E1's 'Push back / engines start' 2.0 min.
- **regional seats** [50, 88] kept: the only regional chart obtained is the E190 (98 seats). Regional task modes are therefore conservative for E175/CRJ.

## Sources tried but not accessible

- Airbus AC A320 (Jun 2024, Dec 2023), aircraft.airbus.com and airbus.com: blocked by bot protection (HTML challenge instead of PDF).
- Embraer E175 APM (APM 2259), embraercommercialaviation.com, redirected to embraer.com: empty response.
- Boeing 737 ACAP at boeing.com/.../acaps/737.pdf: HTTP 404. The superseding D6-58325-7 (B1) was used instead.
- TU Dresden ATRS 2022 turnaround paper (fis.tu-dresden.de): access denied.
- Airbus wide-body AC (A330/A350): not obtained (same Airbus site block). The wide category uses Boeing 787-9 only.
- EUROCONTROL A-CDM milestone documentation: not consulted for durations (it defines milestones, not task times).
