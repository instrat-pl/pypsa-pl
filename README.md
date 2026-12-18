# PyPSA-PL

## 1. About PyPSA-PL
PyPSA-PL is an implementation of the energy modelling framework [PyPSA](https://pypsa.readthedocs.io) shipped with a use-ready dataset tailored for the Polish energy system. PyPSA-PL can be used to plan optimal investments in the power, heating, hydrogen, and light vehicle sectors or to optimise the hourly dispatch of utility units. PyPSA-PL serves as a backbone of Instrat's analyses of future development of Poland's energy system.

Current versions of the model use copperplate architecture (1 node). Use PyPSA-PL-v3.1 to model 16 nodes (each for one voivodeship).

## 2. Installation
### Prerequisites
- Python (>=3.12)

### Clone the repository

    git clone https://github.com/instrat-pl/pypsa-pl-v4.git

or just download .zip.

### Install uv package manager
PyPSA-PL uses [`uv`](https://docs.astral.sh/uv/getting-started/installation/) as a default package manager.

**Linux**

    curl -LsSf https://astral.sh/uv/install.sh | sh

**Windows** 

in PowerShell, not cmd

    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

## 3. How to use PyPSA-PL?
### Run script
In project folder:

    uv run scripts/run_instrat_example_scenario.py

On the first run `uv` will download required dependencies. The process may take up to a few minutes depending on the internet connection.

*In this documentation we provide examples for Linux. Windows users should change every slash (/) into backslash (\\) in every path.* 

We prepared some sample scripts.

### Run notebook
Some functionality (e.g. data visualization) is available through Jupyter notebooks in the [notebooks/](notebooks/) directory. You can run notebooks locally by:

    uv run jupyter notebook

and selecting the notebook in the web browser.

### Solvers
By default PyPSA-PL is installed with HiGHS and Gurobi solvers. HiGHS is open-source, Gurobi proprietary. 

*Note: PyPSA-PL exceeds the free limit for Gurobi, so it needs a licence `gurobi.lic` in the user's home folder.*

Other solvers can be installed through `uv add`, e.g. `uv add mosek`.

## Publications

Here you can find the list of publications based on the PyPSA-PL results and links to the full datasets stored in Zenodo.

* Nowak K., Wieczorek M., Grabka M. (2026). Szybciej, nowocześniej, taniej. Jak zwiększyć korzyści z energetyki wiatrowej w Polsce? https://instrat.pl/polska-buduje-mniejsze-wiatraki-niz-reszta-europy-ile-na-tym-tracimy/
* Grabka M., Nowak K., Wieczorek M. (2026). Polisy na kryzysy Budowanie odporności elektroenergetyki i ciepłownictwa na szoki cen gazu. https://instrat.pl/ceny-gazu/
* Kubiczek P., Nowak K., Smoleń M. (2025). Grids Fit-for-Purpose. Network costs and the economic viability of RES in Poland out to 2040. Instrat Policy Paper 03/2025.
 https://instrat.pl/en/grids-and-res/ [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17779551.svg)](https://doi.org/10.5281/zenodo.17779551)
* Kubiczek P., Smoleń M. (2024). Three challenging decades. Scenario for the Polish energy transition out to 2050. Instrat Policy Paper 03/2024. https://instrat.pl/three-challenging-decades/ [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.13946776.svg)](https://doi.org/10.5281/zenodo.13946776)
* Kubiczek P., Smoleń M., Żelisko W. (2023). Poland approaching carbon neutrality. Four scenarios for the Polish energy transition until 2040. Instrat Policy Paper 06/2023. https://instrat.pl/poland-2040/ [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.10246018.svg)](https://doi.org/10.5281/zenodo.10246018)
* Kubiczek P. (2023). Baseload power. Modelling the costs of low flexibility of the Polish power system. Instrat Policy Paper 04/2023. https://instrat.pl/baseload-power/ [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.8263172.svg)](https://zenodo.org/record/8263172)
* Kubiczek P., Smoleń M. (2023). Poland cannot afford medium ambitions. Savings driven by fast deployment of renewables by 2030. Instrat Policy Paper 03/2023. https://instrat.pl/pypsa-march-2023/ [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.7784931.svg)](https://doi.org/10.5281/zenodo.7784931)


## Acknowledgements

The current version of PyPSA-PL is a successor of the [PyPSA-PL v1](https://github.com/instrat-pl/pypsa-pl/tree/v1) developed by Instrat in 2021. The following publications were based on the PyPSA-PL v1 results:

* Czyżak, P., Wrona, A. (2021). Achieving the goal. Coal phase-out in Polish power sector. Instrat Policy Paper 01/2021. https://instrat.pl/coal-phase-out
* Czyżak, P., Sikorski, M., Wrona, A. (2021). What’s next after coal? RES potential in Poland. Instrat Policy Paper 06/2021. https://instrat.pl/res-potential
* Czyżak, P., Wrona, A., Borkowski, M. (2021). The missing element. Energy security considerations. Instrat Policy Paper 09/2021. https://instrat.pl/energy-security


## License
This repository uses two licenses:

| Part | License |
|------|---------|
| Source code (everything except `data/` and `docs/`) | [MIT](LICENSE) |
| Data (`data/`) and documentation (`docs/`) | [CC BY 4.0](data/LICENSE) |

If you reuse the data or documentation, please give attribution as indicated in the corresponding LICENSE files ([data](data/LICENSE), [docs](docs/LICENSE)).
