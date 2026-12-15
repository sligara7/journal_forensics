# Blacklight's repro.py (not committed)

`rngforensics/matlab_randn_loader.py` loads the MATLAB `randn` port from `repro.py` in this folder. The
script carries no license, so it is run from here and never copied into this repo
(`dec:matlab-via-blacklight-port` in the design). Without it everything works except `MATLAB.randn`.

```
curl -f -o blacklight_code/repro.py https://blacklight.science/posts/papers-report-rng-data/recipes/Ns41586-021-03200-3/repro.py
```

The copy checked on 2026-12-15 has sha256 eb1b585419fb2be3c92faa81cc7600fdd1432d36b9f978b3377ce5586f2433d0.
