# Scout-Rover Cooperation

Repository for field mission data, terrain analysis, and simulation results from scout–rover cooperative exploration (Ames, Chrono, Whitesand).

## Overview

Data for the paper.

- **AMES mission** — Field data (crawl, map, traveler leg, trotting) and analysis (GPR-based stiffness interpolation and visualization).
- **Chrono simulation** — Terrain simulation and testing for RHex Robot based on Project Chrono.
- **Whitesand mission** — Mission data and results from the Whitesand site.

## Folder Structure

- **`ames_mission_data_and_results/`** — AMES mission data and analysis
  - **`data/crawl_data_by_date/`** — Terrain stiffness data sensed by crawling gait.
  - **`data/crawl_low_level/`** — detailed robot state data sensed by crawling gait
  - **`data/mapdata/`** — Terrain mapping data (e.g., stiffness samples for GPR)
  - **`data/traveler_leg_data/`** — Traveler leg measurement of force per penetration
  - **`data/trotting/`** — Terrain stiffness data sensed by trotting gait.
  - **`data_analysis.ipynb`** — Main analysis notebook (GPR interpolation, stiffness maps, plots)
- **`chrono_simulation_data_and_results/`** — Chrono simulation outputs
  - **`data/`** — Simulated robot data of three cases including exp1_fail_at_yellow, exp2_fail_at_red, exp3_success_safe)
  - **`generate_graphs.py`** — Script to plot velocity, position, and waypoint graphs from output data
- **`whitesand_mission_data_and_results/`** — Whitesand mission data and results
  - **`data/rover/`** — Rover path data (naive/safe paths, cmd_vel, GPS, pathplanning)
  - **`data/scouting/`** — Scouting data (stiffness maps, high-level CSVs)
  - **`stiffness_map.py`** — Script for stiffness map visualization
  - **`generate_velocity_plots.py`** — Script to generate velocity plots
To run the script, change the file name to the corresponding data files.

