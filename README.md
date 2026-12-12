# Contour Verification

Desktop tool (Python/tkinter) for checking and repairing RTSTRUCT contours exported from Mosaiq or Monaco and
relabelling them so they link to the Mosaiq patient/CT identifiers when imported into an SGRT system (e.g. Luna).

- Imports a Mosaiq DICOM export folder, lists every structure set and plan
- Shows all contours slice by slice and a 3D surface; problem contours are labelled and highlighted
- Fixes self-intersections, slivers, duplicate points, holes; review before/after/compare
- Choose which structures to export; only ticked structures are shown and exported
- Rewrites patient/study/CT references to match the Mosaiq CT and exports RTSTRUCT + RTPLAN, then verifies them

**Not a medical device. Research/QA aid only: validate in your own environment and review every output before clinical use.
No patient data is included in this repository - never commit DICOM files.**

## Run
Download the binary for your OS from [Releases](../../releases) (no Python needed), or:

    pip install -r requirements.txt
    python3 ContourVerification.py

Command-line engine (scan / check / fix / compare / relabel / verify): `python3 tools/sgrt_dicom.py -h`.
See `tools/README.md` for the workflow. Build executables with `python tools/make_app.py --exe` (builds for the OS it runs on;
the included GitHub Actions workflow builds Linux, Windows and macOS on a version tag).
