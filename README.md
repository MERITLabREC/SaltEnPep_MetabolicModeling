# SaltEnPep IPTG Expression Model

This repository contains the computational framework developed for the **SaltEnPep** project to characterize IPTG-dependent recombinant protein expression under a lac-regulated T7 promoter system.

The model accompanies the manuscript:

> **SaltEnPep: Sandwich Strategy-based Expression and Systems Biology-guided Evaluation of Saltiness-Enhancing Peptides**

It implements a phenomenological Hill-function model to investigate steady-state promoter induction and extends the analysis through protein-length scaling to qualitatively compare recombinant expression capacity among constructs of different sizes.

The computational analyses presented in the manuscript include:

- Steady-state IPTG induction behaviour
- Effect of promoter cooperativity (Hill coefficient)
- Practical promoter saturation analysis
- Phenomenological protein-length scaling
- Effective maximal expression comparison
- Dynamic-range analysis across multiple IPTG concentrations

Detailed mathematical derivations, theoretical background, model assumptions, and parameter justification are provided in **THEORETICAL FRAMEWORK.pdf**.

The repository contains the Python implementation used to generate the computational analyses presented in the accompanying manuscript.

## Usage

Run the model using:

```bash
python model.py --fasta proteins.fasta
```

Replace `proteins.fasta` with your own FASTA file containing the protein sequences to be analyzed.

The script generates the model predictions and reproduces the figures presented in the manuscript.
