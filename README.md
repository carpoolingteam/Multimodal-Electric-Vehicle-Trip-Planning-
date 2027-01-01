# Multimodal-Electric-Vehicle-Trip-Planning-

Research repository accompanying the manuscript "Multimodal Electric Vehicle Trip Planning with Time Windows and Task Execution during
Charging."

This repository contains the code and the test instances.

## Test instances

- `S1_Test_Instances`: 12 E-VRPTW instances (S1-P1 to S1-P12) with 5, 10 or 15 tasks
- `S2_Test_Instances`: 10 E-TSPTW instances (S2-P1 to S2-P10) with 20 tasks

The number in a file name is the instance number in the paper. Each instance has four types of files:

- `mode`: travel time and cost between nodes for each transport mode
- `ev_consumption`: EV energy consumption between nodes
- `charge`: charging stations, battery capacity and charging rate
- `tasks`: service times and time windows

### The `tight` suffix (Set 1 only)

`tasks_*_tight_1.0.csv` has the original time windows (γ = 1.0 in the paper). In `tasks_*_tight_0.5.csv` both ends of each window are multiplied by 0.5 (γ = 0.5). The other `_tight` files are the same for both settings.

S1-P1, S1-P8, S1-P9, S1-P11 and S1-P12 are infeasible with γ = 0.5 and are not used in that setting.

## License

Original source code is licensed under the MIT License. Third-party data retain their original terms.
