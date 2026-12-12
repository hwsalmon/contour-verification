# Contour Verification – Monaco → Luna SGRT helper (engine: sgrt_dicom.py)

Mosaiq export folder = the reference (its CT defines Patient ID / Study / Frame of Reference / CT slice UIDs).

    T=tools/sgrt_dicom.py; M="Luna Test Case Mosaiq Data"

    python3 $T scan  "$M"                                   # what is in Mosaiq, which plan -> which structure set, QA errors per set
    python3 $T check STRUCT.dcm --ref "$M" [--png DIR]       # find the contour problem (self-intersection, holes, slivers, z/CT mismatch, ID mismatch)
    python3 $T fix   STRUCT.dcm --ref "$M" -o fixed.dcm      # repair + re-check from the written file (before/after areas)
    python3 $T relabel --ref "$M" --struct fixed.dcm --plan PLAN.dcm -o out/ \
        --keep "Body 1" "Free breathing" --roi-type "Body 1=EXTERNAL" --match-plan-label
    python3 $T verify  --ref "$M" --struct out/STRUCT.dcm --plan out/PLAN.dcm
    python3 $T compare A.dcm B.dcm                           # ROI geometry / plan tag diff

`relabel` refuses a structure set that still has self-intersections / holes / slice gaps (override: --allow-bad-contours).
Output keeps the input file flavour (raw implicit-VR, like the Mosaiq files); add --part10 for a standard file header.
`--keep`, `--roi-type`, `--match-plan-label` are optional - use only what Luna needs.

## GUI application

`ContourVerification.py` (project root) is the single-file GUI (needs Python 3 with tkinter + `pydicom numpy shapely`):

    python3 ContourVerification.py

`dist/ContourVerification` is the standalone build of the same app (no Python needed, Linux x86-64).
PyInstaller only builds for the OS it runs on - to get a Windows .exe, copy this folder to a Windows PC and run
`pip install pydicom numpy shapely pyinstaller` then `python tools\make_app.py --exe`.

Edit `tools/sgrt_dicom.py` (engine) / `tools/gui_part.py` (GUI), then run `python3 tools/make_app.py` to regenerate the single file.

Workflow: Mosaiq export folder -> Scan (the structure set with errors is loaded automatically) ->
scroll the slices (slider, mouse wheel, arrow keys, click the tick strip, or the prev/next problem buttons) ->
all ROIs are drawn together; contours with problems are red and labelled, the self-intersection point is circled ->
Fix all / Fix selected -> review in Compare mode (green = repaired, red dashed = original) and in the 3D tab
(drag to rotate, wheel to zoom, red = problem contour, yellow ring = current slice) -> tick the structures to send to Luna ->
Export. The output folder gets RS.*.dcm, RP.*.dcm and sgrt_fix_report.txt. Revert fixes undoes all repairs.
"Monaco structure/plan file" boxes let you substitute the Monaco export; its IDs are rewritten to match the Mosaiq CT.
