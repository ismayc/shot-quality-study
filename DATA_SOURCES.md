# Data sources

One row per dataset or outside fact. A License cell is quoted from the
source's own page, copied from a sibling study's record (named), or marked
"unverified" with the reason. Added December 25, 2026 after the second
outside review; this study had no sources file before then. "Retrieved" is
the date the file first appears in this repo's history when no earlier
record exists.

## Datasets

| Dataset | URL | License (quoted) | Commercial use | Redistribution | Retrieved | Local file |
|---|---|---|---|---|---|---|
| ShotChartDetail rows, NBA 2023-24, 2024-25, and 2025-26 (`shotdetail_2023`, `shotdetail_2024`, `shotdetail_2025`) and WNBA 2024 and 2025 (`wnba_shotdetail_2024`, `wnba_shotdetail_2025`) | https://github.com/shufinskiy/nba_data (`python/01_harvest_shots.py`) | Repository: "Apache License 2.0" (GitHub license metadata, as recorded in heave-study and the other family studies; not re-read for this study). The rows come from stats.nba.com, so NBA.com terms still govern the data: unverified | no (personal research) | the `.tar.xz` archives are committed in `data/`; whether NBA.com terms allow that is unverified | first in this repo's history July 26, 2026 | `data/*shotdetail_*.tar.xz` (extracted CSVs gitignored) |
| Bulk `PlayByPlayV2` play-by-play (the shufinskiy `nbastats_` series, as `../lineup-valuation-study/DATA_SOURCES.md` names it; the files carry V2 columns such as `EVENTMSGTYPE`), NBA 2024 file and WNBA 2024 file (`nbastats_2024`, `wnba_nbastats_2024`), used for the shot-count cross-checks | https://github.com/shufinskiy/nba_data | as the first row | no | as the first row | first in this repo's history July 26, 2026 | `data/nbastats_2024.tar.xz`, `data/wnba_nbastats_2024.tar.xz` |
| ShotChartDetail rows, G League 2023-24 (league_id 20) | not recorded in the repo: the harvest script and date are unverified (the docstring of `python/05_gleague.py` names the ShotChartDetail schema only) | unverified: NBA.com terms of use would govern if it came from stats.nba.com | no | committed as CSV; unverified | first in this repo's history July 26, 2026 | `data/gleague_shotdetail_2023.csv` |
| Independent play-by-play feed for the 2023-24 attempt-count check (sibling checkout) | read from `../lineup-valuation-study/data/pbp_bulk/nbastats_2023.csv`; that study's DATA_SOURCES.md records its origin | as recorded in lineup-valuation-study | no | no: read in place | sibling's record | `../lineup-valuation-study/data/pbp_bulk/nbastats_2023.csv` |
| `PlayByPlayV3` field-goal events, NBA 2023-24 to 2025-26 and WNBA 2024 and 2025, for the per-shot source check (sibling checkout) | read from `../playbyplay-study/data/raw_pbp/`; `../playbyplay-study/DATA_SOURCES.md` records it as `PlayByPlayV3` from https://stats.nba.com/stats/playbyplayv3 through the `nba_api` package | as recorded there: "unverified: NBA.com terms of use; no license on the endpoint" | no | no: read in place | sibling's record | `../playbyplay-study/data/raw_pbp/` |

## Outside facts used in the text

| Fact | Where used | Source | Status |
|---|---|---|---|
| NBA three-point line: 22 ft in the corners, 23 ft 9 in at the arc, so the corner is about 1.75 ft closer | README glossary entry "corner three", README WNBA section, story corner section | none recorded | unverified: no rulebook section has been read for this study. The shot data agrees in direction: corner threes are taken a median 3 ft closer than arc threes in NBA 2024-25 (`output/wnba_league_structure.csv`, `corner_gap_ft`) |
| WNBA three-point line is nearly uniform (little or no corner discount) | README WNBA section, story corner section and the dg4 caption, BRIEF | none recorded | unverified: no WNBA rulebook distances have been read for this study. The shot data agrees: a median corner gap of 1 ft in WNBA 2024 and 2025 (`output/wnba_league_structure.csv`, `corner_gap_ft`) |
| The qSQ/qSI lineage: Chang et al., MIT Sloan Sports Analytics Conference, 2014 | README opening paragraph, `python/02_model.py` docstring | cited from the study's original write-up | unverified: the paper has not been re-read for this file, so title and authors are not checked here |
| The sibling play-by-play study's 2-for-1 result (a small shot-quality cost from an eFG proxy, periods 1 to 3 only) | README 2-for-1 section, story clock section, BRIEF | `../playbyplay-study/README.md`, section on the shot cost of the early shot, and its Method table ("Periods: 1–3 only") | read December 25, 2026 |
