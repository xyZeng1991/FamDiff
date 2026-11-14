# FamDiff-label permutation-audit generation and docking drivers

Drivers for the 32-pocket two-arm (normal / permuted family label)
generation and four-receptor sequential docking runs behind the paper's
permutation audit (32 real FGFR2-pocket generation experiment; the B1 permutation-audit driver is code/model/fgfr2_model/sanity_permutation_test_b1.py). `gen_fgfr2.py` generates both
arms per pocket; `dock_seq.py` runs single-instance sequential AutoDock Vina (python-vina)
docking with frozen calibration boxes; `run_all.sh` chains the stages.
Molecule outputs and docking CSVs live under `data/b1/`.
