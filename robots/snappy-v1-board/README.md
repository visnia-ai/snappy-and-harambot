# Snappy v1 + driver board (a proof of concept, 2026-11-10; board r3 since 2026-12-07)

Snappy v1 with the servo driver board (`parts/boards/servo-driver`, r3) fitted in place of its hand-wired hub, bus
adapter and UBEC, as a model of its own in Robot Studio. **Snappy v1 itself (`robots/crab-hd1910-hang`) is not
changed by anything here.** The brief asked for the board in Snappy's CAD; the user then set the form of it (2026-11-10):
"The new board is NOT supposed to overwrite current snappy model. It is a proof of concept only, there needs to be a
separate studio model for this". So the board is in Snappy's CAD (its own script builds this model) as a model beside
it.

![The board between the plates](docs/board_in_body.png)

## What it is

A CAD build of its own: `cad/snappy_board.py` runs Snappy v1's own CAD script as it stands and, after its parts are
built and before anything is derived from them (masses, permitted overlaps, bonds, the cable model, the MuJoCo
model), takes out what the board replaces and puts the board in. Everything is written to this folder's `out/`;
nothing of Snappy v1's is written except new files in its three stores kept purely by content (meshes, `out/op_cache`,
`out/round_cache`); the rest of its cache is copied to `out/cad_cache` here, not shared (2026-12-04: shared, it had
left two of this model's print files stale and made Snappy v1's stored checks build count as out of date). It follows Snappy v1's CAD as
that changes: rebuild after a rebuild there.

**It was built and checked against Snappy v1's CAD as it stood in the working tree on 2026-11-10**, which held
another session's uncommitted work (the bonnet's harnesses, the UBEC's lead: about 780 lines of
`cad/crab_hd1910.py`). Against the last committed Snappy (which has none of those cables) the build stops at its
first assertion with a message, until that work is committed. `docs/snappy_sources.json` lists the Snappy files the
build read, each with its SHA-256 and whether it was committed: 12 of the 14 were not (three of them, `cad/opcache.py`,
`cad/arclength.py` and `cad/glb_materials.py`, not in git at all), so Snappy v1's own CAD cannot be rebuilt from
git either until its sessions commit.

| | Parts |
|---|---|
| Removed (11) | the hub's capacitor, the bus adapter with its four screws and UART plug, the UBEC, and the three cables between them and the bonnet |
| Replaced (1) | the hub's perfboard by the driver board (its STEP from its KiCad layout), on the hub's two standoffs and screws |
| Kept | the hub's six sockets and every servo cable: the board's sockets are in the same places (measured in the build: 0.00 mm apart) |
| Added (11) | the board's parts (since r3 its six fuses on the top side, one inward of each socket), a third standoff as a foot with its nut, the plugs on the board's two headers, the Pi harness to the bonnet's J1, J2 and J3 (four pieces), the pack's two leads from the XT30 pair |
| Changed (1) | the microphone cable, 2 mm higher where it crosses the Pi plug |

**Only the inside of the body differs, and no printed part changes** (the printed parts are taken from Snappy v1's own stored build when that is current; when it is not, they are
rounded here on Snappy v1's body and the build says so: on 2026-12-04, 69 of 70 print files matched Snappy v1's in
shape and the bottom plate differed by up to 0.3 mm at some rounded edges). The third support is one more of the hub's
M2.5 standoffs turned over: it stands on the bottom plate and its stud comes up through the board's third hole,
so the plate needs no hole and nothing shows underneath. The bus adapter's four bosses stay on the top plate, empty.
About 8 g lighter than Snappy v1 (1230 g against 1238 g on 2026-12-08; the board's mass is an estimate).

## Rebuild, check, view

```
.venv/bin/python parts/boards/servo-driver/schematic.py
/Applications/KiCad/KiCad.app/Contents/Frameworks/Python.framework/Versions/Current/bin/python3 parts/boards/servo-driver/layout.py
.venv/bin/python robots/snappy-v1-board/cad/snappy_board.py        # CRAB_ROUND=0 in front for the quick build
.venv/bin/python -m checks.run robots/snappy-v1-board --quick --jobs 4      # the same CRAB_ variables; --skip edges if unrounded
.venv/bin/python robots/snappy-v1-board/picture.py                 # the picture above
.venv/bin/python robots/snappy-v1-board/analysis/fuse_neighbours.py    # what stands near each fuse (3 s)
```

Robot Studio lists it as "Snappy v1 + driver board" (Assembly: the section cut at about 108 mm shows the board;
Checks: this model's own report). It has no policies or training.

## Checks

See `out/checks/report.md` after a run; the results of the last one are in `parts/boards/servo-driver/REPORT.md`,
section 5.

The last run (`--quick`, rounded build, 2026-12-08 17:47, with r3's board as it is with its three tooling holes, against Snappy v1's CAD of that day): 13 of 15 checks pass. The two that do not, and what the
user decided about each on 2026-11-10:
- **Print files:** Snappy v1's own `battery_gate` STL has one zero-area triangle (Snappy v1's own file and fault). Left to
  Snappy's session.
- **Part models:** the two JST XH plug housings are blocks. Left open for now.

The user also confirmed the separate model as the form wanted, and that Snappy's sessions commit the Snappy sources
this build depends on.

What the model does not show: the harness and the pack's leads are drawn as round bundles along one workable route,
not cut to length on a real robot; each fuse is a block at its maker's largest body (3.5 x 2.0 x 1.3 mm) in place of
KiCad's nominal 1206 chip; the two plug housings are blocks at JST's catalogue height. A tripped fuse stays hot (up
to 125 °C): in this model the nearest thing to one is its socket's housing at 0.6 mm (rated 105 °C), a standoff
screw's head at 1.3 mm, and no printed part within 6.6 mm (`analysis/fuse_neighbours.py`, 2026-12-08). The part-model check fails them until JST's own STEP models
(`XHP-8.zip`, `XHP-2.zip`, https://www.jst-mfg.com/product/index.php?series=277) are in `vendor/jst/`: JST's page gives
them only against a form with the downloader's company, name, address, telephone and e-mail, and its licence
forbids passing them on, so the user downloads them and they stay out of git (`.gitignore`).
