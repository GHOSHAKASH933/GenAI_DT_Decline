# Data

Put the ShanghaiT1DM and ShanghaiT2DM files here (download from https://doi.org/10.6084/m9.figshare.c.6310860), so that the folder looks like:

```
data/Shanghai_T1DM/*.xlsx, *.xls
data/Shanghai_T2DM/*.xlsx, *.xls
```

The data are not redistributed in this repository.

The second real cohort (`--cohort hupa` in `realdata/real_generality.py` and `realdata/real_dr.py`) is the HUPA-UCM
diabetes dataset (https://doi.org/10.17632/3hbcscwz44.1, CC BY 4.0; Hidalgo et al., *Data in Brief* 2024,
https://doi.org/10.1016/j.dib.2024.110559). Put the 25 preprocessed per-patient files in `data/HUPA_UCM/HUPA00xxP.csv`
(or pass `--data` pointing at a folder that contains `HUPA_UCM/`). `realdata/hupa.py` describes how they are read.
