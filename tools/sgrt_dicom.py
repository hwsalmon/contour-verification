#!/usr/bin/env python3
"""
sgrt_dicom.py - QA, repair and re-labelling of Monaco RTSTRUCT / RTPLAN exports
so they can be pushed to the Luna SGRT system and link up with the Mosaiq patient.

Sub-commands
  scan     DIR                     inventory a Mosaiq (or any) export folder: CT, structure sets, plans, dose,
                                   which plan points to which structure set, and QA error counts per structure set
  check    RTSTRUCT [--ref DIR]    contour QA (self-intersections, holes, slivers, duplicate points, z/CT mismatch ...)
  fix      RTSTRUCT -o OUT         repair what can be repaired automatically, then re-check (before/after report)
  compare  A B                     ROI-by-ROI geometry comparison of two RTSTRUCTs, or tag diff of two RTPLANs
  relabel  --ref DIR --struct S [--plan P] -o OUTDIR
                                   rewrite patient/study/frame-of-reference/CT-reference identifiers so the files
                                   link to the Mosaiq CT, then verify the result
  verify   --ref DIR --struct S [--plan P]
                                   check that files already link to the Mosaiq CT (no changes made)

Run with:  python3 sgrt_dicom.py <command> -h   for the options of each command.
Requires:  pydicom, numpy, shapely (matplotlib only for --png)
"""
import argparse, collections, copy, glob, os, sys
import numpy as np
import pydicom
from pydicom.dataset import Dataset
from pydicom.uid import generate_uid
from shapely.geometry import Polygon, LineString
from shapely.geometry.polygon import orient
from shapely.validation import make_valid, explain_validity

# ----------------------------------------------------------------------------- thresholds
SLIVER_AREA_MM2 = 5.0        # contour smaller than this is a sliver
ISLAND_AREA_MM2 = 200.0      # separate piece smaller than this is reported (info)
SLIT_CLOSE_MM = 0.6          # closing radius used to detect zero-width slits / keyholes
SLIT_AREA_MM2 = 15.0         # area added by closing that flags a slit
AREA_JUMP_FRAC = 0.30        # slice-to-slice area change reported (info)
MIN_HOLE_MM2 = 20.0          # interior pockets smaller than this left by a repair are discarded
ZTOL = 0.05                  # mm tolerance between contour z and CT slice z

PATIENT_STUDY_TAGS = ['PatientName', 'PatientID', 'PatientBirthDate', 'PatientSex', 'StudyInstanceUID', 'StudyID',
                      'StudyDate', 'StudyTime', 'AccessionNumber', 'ReferringPhysicianName', 'StudyDescription']


# ----------------------------------------------------------------------------- io helpers
def rd(path, pixels=True):
    return pydicom.dcmread(path, force=True, stop_before_pixels=not pixels)


def wr(ds, path, part10=False):
    """Write in the same flavour the file was read in (raw dataset unless it carried a meta header)."""
    has_meta = bool(getattr(ds, 'file_meta', None)) and 'TransferSyntaxUID' in ds.file_meta
    if part10 and not has_meta:
        ds.file_meta = pydicom.dataset.FileMetaDataset()
        ds.file_meta.MediaStorageSOPClassUID = ds.SOPClassUID
        ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
        ds.file_meta.TransferSyntaxUID = pydicom.uid.ImplicitVRLittleEndian
        ds.file_meta.ImplementationClassUID = pydicom.uid.PYDICOM_IMPLEMENTATION_UID
        has_meta = True
    ds.is_little_endian, ds.is_implicit_VR = True, True
    pydicom.dcmwrite(path, ds, write_like_original=not has_meta)


def scan_dir(d):
    """Return dict modality -> list of (path, dataset-without-pixels)."""
    out = collections.defaultdict(list)
    if os.path.isfile(d):
        files = [d]
    else:
        files = [f for f in glob.glob(os.path.join(d, '**', '*'), recursive=True) if os.path.isfile(f)]
    for f in sorted(files):
        try:
            ds = rd(f, pixels=False)
            m = ds.get('Modality')
        except Exception:
            continue
        if m:
            out[m].append((f, ds))
    return out


class RefCT:
    """Identifiers taken from the Mosaiq CT series that everything must link to."""

    def __init__(self, directory):
        inv = scan_dir(directory)
        cts = [d for _, d in inv.get('CT', [])]
        if not cts:
            sys.exit(f'No CT images found under {directory}')
        c = cts[0]
        self.ds = c
        self.n = len(cts)
        self.series_uid = c.SeriesInstanceUID
        self.for_uid = c.FrameOfReferenceUID
        self.study_uid = c.StudyInstanceUID
        self.sop_class = c.SOPClassUID
        self.fields = {t: c.get(t) for t in PATIENT_STUDY_TAGS if t in c}
        self.slices = sorted((float(d.ImagePositionPatient[2]), d.SOPInstanceUID) for d in cts)
        self.zs = np.array([z for z, _ in self.slices])
        self.sops = {s for _, s in self.slices}
        self.z_of = {s: z for z, s in self.slices}
        self.inv = inv

    def sop_at(self, z):
        i = int(np.argmin(np.abs(self.zs - z)))
        return self.slices[i][1] if abs(self.zs[i] - z) <= ZTOL else None


# ----------------------------------------------------------------------------- structure set access
def roi_names(ds):
    return {int(r.ROINumber): str(r.ROIName) for r in ds.StructureSetROISequence}


def roi_contours(ds):
    """name -> {z(rounded 2dp): [(Nx2 array, contour-dataset)]}"""
    nm = roi_names(ds)
    out = {}
    for r in ds.get('ROIContourSequence', []):
        by = collections.defaultdict(list)
        for cs in r.get('ContourSequence', []):
            p = np.array(cs.ContourData, float).reshape(-1, 3)
            by[round(float(np.median(p[:, 2])), 2)].append((p, cs))
        out[nm[int(r.ReferencedROINumber)]] = by
    return out


def shoelace(q):
    return 0.5 * float(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]))


class Issue(collections.namedtuple('Issue', 'sev roi z code msg')):
    pass


# ----------------------------------------------------------------------------- QA
def qa_struct(ds, ref=None):
    issues = []
    nm = roi_names(ds)
    types = {int(o.ReferencedROINumber): o.get('RTROIInterpretedType') for o in ds.get('RTROIObservationsSequence', [])}
    # identifier consistency against the reference CT
    if ref is not None:
        for tag in ['PatientID', 'PatientName', 'PatientBirthDate', 'StudyInstanceUID']:
            if str(ds.get(tag)) != str(ref.fields.get(tag)):
                issues.append(Issue('ERROR' if tag in ('PatientID', 'StudyInstanceUID') else 'WARN', '-', None, 'ID_MISMATCH',
                                    f'{tag}: file="{ds.get(tag)}" Mosaiq CT="{ref.fields.get(tag)}"'))
        refs = _referenced_ct(ds)
        if refs['for'] != ref.for_uid:
            issues.append(Issue('ERROR', '-', None, 'FOR_MISMATCH', f'FrameOfReference {refs["for"]} != CT {ref.for_uid}'))
        if refs['series'] != ref.series_uid:
            issues.append(Issue('ERROR', '-', None, 'SERIES_MISMATCH', f'Referenced series {refs["series"]} != CT {ref.series_uid}'))
        miss = [s for s in refs['sops'] if s not in ref.sops]
        if miss:
            issues.append(Issue('ERROR', '-', None, 'REF_CT_MISSING', f'{len(miss)} referenced CT SOP UIDs not in the Mosaiq CT series'))
    for name, by in roi_contours(ds).items():
        zs = sorted(by)
        if not zs:
            issues.append(Issue('ERROR', name, None, 'EMPTY_ROI', 'ROI has no contours'))
            continue
        areas = {}
        for z in zs:
            polys = []
            for p, cs in by[z]:
                q = p[:, :2]
                if str(cs.get('ContourGeometricType')) != 'CLOSED_PLANAR':
                    issues.append(Issue('ERROR', name, z, 'NOT_CLOSED_PLANAR', f'geometric type {cs.get("ContourGeometricType")}'))
                if len(p) != int(cs.NumberOfContourPoints):
                    issues.append(Issue('ERROR', name, z, 'NPTS_MISMATCH', f'NumberOfContourPoints={cs.NumberOfContourPoints} but data has {len(p)}'))
                if np.ptp(p[:, 2]) > 1e-3:
                    issues.append(Issue('ERROR', name, z, 'NOT_PLANAR', 'contour points have different z'))
                if len(q) < 3:
                    issues.append(Issue('ERROR', name, z, 'TOO_FEW_POINTS', f'{len(q)} points'))
                    continue
                if ref is not None:
                    s = cs.ContourImageSequence[0].ReferencedSOPInstanceUID if 'ContourImageSequence' in cs else None
                    zct = ref.z_of.get(s)
                    if zct is None or abs(zct - z) > ZTOL:
                        issues.append(Issue('ERROR', name, z, 'Z_MISMATCH', f'contour z={z} but referenced CT slice z={zct}'))
                dup = int(np.sum(np.all(np.isclose(q[1:], q[:-1]), axis=1))) + int(np.allclose(q[0], q[-1]))
                if dup:
                    issues.append(Issue('WARN', name, z, 'DUP_POINTS', f'{dup} duplicate consecutive point(s)'))
                P = Polygon(q)
                if not P.is_valid:
                    issues.append(Issue('ERROR', name, z, 'SELF_INTERSECT', f'{len(q)}-pt contour: {explain_validity(P)}'))
                if abs(shoelace(q)) < SLIVER_AREA_MM2:
                    issues.append(Issue('WARN', name, z, 'SLIVER', f'contour area {abs(shoelace(q)):.2f} mm2 ({len(q)} pts)'))
                if P.is_valid and len(q) > 3:
                    add = P.buffer(SLIT_CLOSE_MM).buffer(-SLIT_CLOSE_MM).area - P.area
                    if add > SLIT_AREA_MM2:
                        issues.append(Issue('WARN', name, z, 'SLIT', f'zero-width slit / keyhole fills {add:.0f} mm2 on closing'))
                polys.append((P.buffer(0), shoelace(q)))
            # nested contours on one slice = holes
            for i, (a, sa) in enumerate(polys):
                for j, (b, sb) in enumerate(polys):
                    if i != j and a.area > b.area and a.contains(b):
                        issues.append(Issue('ERROR', name, z, 'HOLE', f'contour of {b.area:.0f} mm2 lies inside contour of {a.area:.0f} mm2 (interior hole)'))
            for a, _ in polys:
                if len(polys) > 1 and a.area < ISLAND_AREA_MM2 and a.area >= SLIVER_AREA_MM2:
                    issues.append(Issue('INFO', name, z, 'SMALL_ISLAND', f'separate piece of only {a.area:.0f} mm2'))
            areas[z] = sum(a.area for a, _ in polys)
        # slice continuity
        step = np.median(np.diff(zs)) if len(zs) > 1 else None
        if step:
            for a, b in zip(zs, zs[1:]):
                if b - a > 1.5 * step:
                    issues.append(Issue('ERROR', name, a, 'SLICE_GAP', f'no contour between z={a} and z={b} (spacing {b - a:.2f}, normal {step:.2f})'))
        for a, b in zip(zs, zs[1:]):
            if areas[a] > 500 and abs(areas[b] - areas[a]) / areas[a] > AREA_JUMP_FRAC:
                issues.append(Issue('INFO', name, b, 'AREA_JUMP', f'area {areas[a]:.0f} -> {areas[b]:.0f} mm2 vs previous slice'))
        cw = sum(1 for z in zs for p, _ in by[z] if shoelace(p[:, :2]) < 0)
        if cw:
            issues.append(Issue('INFO', name, None, 'ORIENTATION', f'{cw}/{sum(len(by[z]) for z in zs)} contours are clockwise'))
    return issues


def print_issues(issues, header='', verbose=False, maxper=6):
    if header:
        print(header)
    if not issues:
        print('  no issues found')
        return
    groups = collections.defaultdict(list)
    for i in issues:
        groups[(i.sev, i.roi, i.code)].append(i)
    order = {'ERROR': 0, 'WARN': 1, 'INFO': 2}
    for (sev, roi, code), lst in sorted(groups.items(), key=lambda kv: (order[kv[0][0]], kv[0][1], kv[0][2])):
        print(f'  [{sev:5}] {roi:22} {code:15} x{len(lst)}')
        for i in lst[: (len(lst) if verbose else maxper if sev != 'INFO' else 2)]:
            zs = f'z={i.z}' if i.z is not None else ''
            print(f'            {zs:12} {i.msg}')
        if not verbose and len(lst) > (maxper if sev != 'INFO' else 2):
            print(f'            ... {len(lst) - (maxper if sev != "INFO" else 2)} more (use --verbose)')


def summarize(issues):
    c = collections.Counter(i.sev for i in issues)
    return f'{c["ERROR"]} error(s), {c["WARN"]} warning(s), {c["INFO"]} info'


def _referenced_ct(ds):
    out = {'for': None, 'study': None, 'series': None, 'sops': []}
    for fr in ds.get('ReferencedFrameOfReferenceSequence', []):
        out['for'] = fr.FrameOfReferenceUID
        for st in fr.get('RTReferencedStudySequence', []):
            out['study'] = st.ReferencedSOPInstanceUID
            for se in st.get('RTReferencedSeriesSequence', []):
                out['series'] = se.SeriesInstanceUID
                out['sops'] += [c.ReferencedSOPInstanceUID for c in se.get('ContourImageSequence', [])]
    return out


# ----------------------------------------------------------------------------- repair
def _fmt(v):
    return f'{v:.4f}'.rstrip('0').rstrip('.') if abs(v) >= 1e-4 else '0'


def _rings_to_contours(geom, z, template, fill_holes):
    """Shapely geometry -> list of contour datasets (CCW exteriors, CW holes)."""
    polys = []
    for g in getattr(geom, 'geoms', [geom]):
        if g.geom_type == 'Polygon' and g.area >= SLIVER_AREA_MM2:
            polys.append(g)
        elif g.geom_type == 'MultiPolygon':
            polys += [x for x in g.geoms if x.area >= SLIVER_AREA_MM2]
    out = []
    for g in polys:
        g = orient(g, 1.0)
        rings = [g.exterior] + ([] if fill_holes else [i for i in g.interiors if Polygon(i).area >= MIN_HOLE_MM2])
        for r in rings:
            pts = np.array(r.coords)[:-1]
            keep = np.ones(len(pts), bool)
            keep[1:] = ~np.all(np.isclose(pts[1:], pts[:-1]), axis=1)
            pts = pts[keep]
            if len(pts) < 3:
                continue
            c = copy.deepcopy(template)
            c.ContourData = [_fmt(v) for x, y in pts for v in (x, y, z)]
            c.NumberOfContourPoints = len(pts)
            out.append(c)
    return out


def fix_struct(ds, rois=None, fill_holes=False, normalize=False, drop_slivers=True):
    """Repair in place. Returns a list of change records (roi, z, what, area_before, area_after)."""
    names = roi_names(ds)
    num_of = {v: k for k, v in names.items()}
    log = []
    for rc in ds.ROIContourSequence:
        name = names[int(rc.ReferencedROINumber)]
        if rois and name not in rois:
            continue
        by = collections.defaultdict(list)
        for cs in rc.ContourSequence:
            p = np.array(cs.ContourData, float).reshape(-1, 3)
            by[round(float(np.median(p[:, 2])), 2)].append((p, cs))
        new_seq = []
        for z in sorted(by):
            items = by[z]
            polys = [Polygon(p[:, :2]) for p, _ in items]
            # nesting
            has_hole = any(a.area > b.area and a.buffer(0).contains(b.buffer(0)) for i, a in enumerate(polys)
                           for j, b in enumerate(polys) if i != j and a.is_valid and b.is_valid)
            bad = any(not P.is_valid for P in polys)
            dup = any(np.any(np.all(np.isclose(p[1:, :2], p[:-1, :2]), axis=1)) or np.allclose(p[0], p[-1]) for p, _ in items)
            sliver = drop_slivers and any(abs(shoelace(p[:, :2])) < SLIVER_AREA_MM2 for p, _ in items)
            cw = normalize and any(shoelace(p[:, :2]) < 0 for p, _ in items)
            if not (bad or has_hole or dup or sliver or cw) and not (fill_holes and has_hole):
                new_seq += [c for _, c in items]
                continue
            before = sum(abs(shoelace(p[:, :2])) for p, _ in items)
            # build slice geometry: even-odd union of rings handles nesting; make_valid repairs crossings
            geoms = [make_valid(Polygon(p[:, :2])) if not Polygon(p[:, :2]).is_valid else Polygon(p[:, :2]) for p, _ in items]
            from shapely.ops import unary_union
            if has_hole and not fill_holes:
                # keep holes: outer minus inner for nested pairs, plain union otherwise
                geom = _nest_union(geoms)
            else:
                geom = unary_union([g.buffer(0) if g.geom_type != 'Polygon' else g for g in geoms])
            cons = _rings_to_contours(geom, z, items[0][1], fill_holes)
            after = sum(abs(shoelace(np.array(c.ContourData, float).reshape(-1, 3)[:, :2])) for c in cons)
            what = [w for w, f in (('self-intersection', bad), ('hole', has_hole), ('duplicate points', dup),
                                   ('sliver', sliver), ('orientation', cw)) if f]
            if fill_holes and has_hole:
                what[what.index('hole')] = 'hole filled'
            log.append((name, z, '+'.join(what), before, after))
            new_seq += cons
        for n, c in enumerate(new_seq, 1):
            c.ContourNumber = str(n)
        rc.ContourSequence = pydicom.sequence.Sequence(new_seq)
    return log


def _nest_union(geoms):
    from shapely.ops import unary_union
    geoms = [g.buffer(0) for g in geoms]
    order = sorted(range(len(geoms)), key=lambda i: -geoms[i].area)
    depth = {}
    for i in order:
        depth[i] = sum(1 for j in order if j != i and geoms[j].area > geoms[i].area and geoms[j].contains(geoms[i]))
    solid = unary_union([geoms[i] for i in order if depth[i] % 2 == 0])
    holes = [geoms[i] for i in order if depth[i] % 2 == 1]
    return solid.difference(unary_union(holes)) if holes else solid


# ----------------------------------------------------------------------------- relabel / verify
def plan_struct_uid(plan):
    for r in plan.get('ReferencedStructureSetSequence', []):
        return r.ReferencedSOPInstanceUID


def relabel_struct(ds, ref, keep=None, roi_type=None):
    for t, v in ref.fields.items():
        if t in ds:
            ds[t].value = v
        else:
            ds.add_new(pydicom.datadict.tag_for_keyword(t), pydicom.datadict.dictionary_VR(t), v)
    # frame of reference + referenced study/series/CT images
    fr = ds.ReferencedFrameOfReferenceSequence[0]
    fr.FrameOfReferenceUID = ref.for_uid
    st = fr.RTReferencedStudySequence[0]
    st.ReferencedSOPInstanceUID = ref.study_uid
    se = st.RTReferencedSeriesSequence[0]
    se.SeriesInstanceUID = ref.series_uid
    imgs = []
    for _, s in ref.slices:
        it = Dataset()
        it.ReferencedSOPClassUID = ref.sop_class
        it.ReferencedSOPInstanceUID = s
        imgs.append(it)
    se.ContourImageSequence = pydicom.sequence.Sequence(imgs)
    for r in ds.StructureSetROISequence:
        r.ReferencedFrameOfReferenceUID = ref.for_uid
    unmapped = 0
    for rc in ds.ROIContourSequence:
        for cs in rc.ContourSequence:
            z = float(cs.ContourData[2])
            s = ref.sop_at(z)
            if s is None:
                unmapped += 1
                continue
            if 'ContourImageSequence' not in cs:
                cs.ContourImageSequence = pydicom.sequence.Sequence([Dataset()])
            ci = cs.ContourImageSequence[0]
            ci.ReferencedSOPClassUID = ref.sop_class
            ci.ReferencedSOPInstanceUID = s
    if 'FrameOfReferenceUID' in ds:
        ds.FrameOfReferenceUID = ref.for_uid
    # optional ROI pruning / typing
    if keep:
        nums = {n for n, nm in roi_names(ds).items() if nm in keep}
        ds.StructureSetROISequence = pydicom.sequence.Sequence([r for r in ds.StructureSetROISequence if int(r.ROINumber) in nums])
        ds.ROIContourSequence = pydicom.sequence.Sequence([r for r in ds.ROIContourSequence if int(r.ReferencedROINumber) in nums])
        ds.RTROIObservationsSequence = pydicom.sequence.Sequence([r for r in ds.RTROIObservationsSequence if int(r.ReferencedROINumber) in nums])
    if roi_type:
        n2n = {v: k for k, v in roi_names(ds).items()}
        for o in ds.RTROIObservationsSequence:
            for nm, tp in roi_type.items():
                if int(o.ReferencedROINumber) == n2n.get(nm):
                    o.RTROIInterpretedType = tp
    return unmapped


def relabel_plan(plan, ref, struct_sop=None, label_from=None):
    for t, v in ref.fields.items():
        if t in plan:
            plan[t].value = v
        else:
            plan.add_new(pydicom.datadict.tag_for_keyword(t), pydicom.datadict.dictionary_VR(t), v)
    plan.FrameOfReferenceUID = ref.for_uid
    if struct_sop:
        for r in plan.get('ReferencedStructureSetSequence', []):
            r.ReferencedSOPInstanceUID = struct_sop
    if label_from is not None:
        plan.RTPlanLabel = label_from.RTPlanLabel
        plan.RTPlanName = label_from.get('RTPlanName', plan.get('RTPlanName'))


def beam_signature(plan):
    return tuple((str(b.get('BeamName')), round(float(b.ControlPointSequence[0].GantryAngle), 1),
                  round(float(b.ControlPointSequence[0].BeamLimitingDeviceAngle), 1)) for b in plan.BeamSequence)


def find_mosaiq_plan(plan, ref):
    """The Mosaiq plan with the same beam geometry (name, gantry, collimator) - used for label matching."""
    sig = beam_signature(plan)
    for _, p in ref.inv.get('RTPLAN', []):
        if beam_signature(p) == sig:
            return p
    return None


def verify_files(ref, struct=None, plan=None, ref_plan_label=True):
    rows = []

    def add(ok, what, detail=''):
        rows.append((ok, what, detail))

    if struct is not None:
        for t in ['PatientID', 'PatientName', 'PatientBirthDate', 'StudyInstanceUID', 'StudyID']:
            add(str(struct.get(t)) == str(ref.fields.get(t)), f'RTSTRUCT {t}', f'{struct.get(t)} vs CT {ref.fields.get(t)}')
        r = _referenced_ct(struct)
        add(r['for'] == ref.for_uid, 'RTSTRUCT FrameOfReference', '')
        add(r['study'] == ref.study_uid, 'RTSTRUCT referenced study', '')
        add(r['series'] == ref.series_uid, 'RTSTRUCT referenced CT series', '')
        add(set(r['sops']) == ref.sops, 'RTSTRUCT referenced CT slices', f'{len(set(r["sops"]) & ref.sops)}/{ref.n} CT slices referenced')
        bad = 0
        for by in roi_contours(struct).values():
            for z, lst in by.items():
                for _, cs in lst:
                    s = cs.ContourImageSequence[0].ReferencedSOPInstanceUID if 'ContourImageSequence' in cs else None
                    bad += int(ref.z_of.get(s) is None or abs(ref.z_of[s] - z) > ZTOL)
        add(bad == 0, 'every contour references the CT slice at its z', f'{bad} bad')
        qi = qa_struct(struct, ref)
        e = [i for i in qi if i.sev == 'ERROR']
        add(not e, 'contour QA', summarize(qi))
    if plan is not None:
        for t in ['PatientID', 'PatientName', 'StudyInstanceUID']:
            add(str(plan.get(t)) == str(ref.fields.get(t)), f'RTPLAN {t}', f'{plan.get(t)} vs CT {ref.fields.get(t)}')
        add(plan.get('FrameOfReferenceUID') == ref.for_uid, 'RTPLAN FrameOfReference', '')
        if struct is not None:
            add(plan_struct_uid(plan) == struct.SOPInstanceUID, 'RTPLAN -> RTSTRUCT link', f'{plan_struct_uid(plan)}')
        mq = find_mosaiq_plan(plan, ref)
        if mq is not None and ref_plan_label:
            add(plan.RTPlanLabel == mq.RTPlanLabel, 'RTPLAN label equals Mosaiq plan',
                f'"{plan.RTPlanLabel}" vs Mosaiq "{mq.RTPlanLabel}"')
        elif ref_plan_label:
            add(False, 'matching Mosaiq plan found by beam geometry', 'none')
        iso = {tuple(float(x) for x in np.round(np.array(c.IsocenterPosition, float), 1)) for b in plan.BeamSequence for c in b.ControlPointSequence[:1] if 'IsocenterPosition' in c}
        add(True, 'isocenters (unchanged by relabel)', str(sorted(iso)))
    w = max(len(r[1]) for r in rows)
    for ok, what, detail in rows:
        print(f'  [{"PASS" if ok else "FAIL"}] {what:<{w}}  {detail}')
    allok = all(o for o, _, _ in rows)
    print('  RESULT:', 'ALL CHECKS PASSED' if allok else 'FAILED - see above')
    return allok


# ----------------------------------------------------------------------------- png
def render_pngs(ds, issues, outdir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(outdir, exist_ok=True)
    cons = roi_contours(ds)
    seen = set()
    for i in issues:
        if i.sev == 'INFO' or i.z is None or i.roi not in cons or (i.roi, i.z) in seen:
            continue
        seen.add((i.roi, i.z))
        fig, ax = plt.subplots(figsize=(6, 6))
        for p, _ in cons[i.roi][i.z]:
            q = np.vstack([p[:, :2], p[:1, :2]])
            ax.plot(q[:, 0], q[:, 1], lw=0.8)
            P = Polygon(p[:, :2])
            if not P.is_valid:
                from shapely.ops import unary_union
                ls = LineString(q)
                n = unary_union(ls)
        ax.set_aspect('equal'); ax.set_title(f'{i.roi} z={i.z}\n{i.code}: {i.msg}', fontsize=8)
        fig.savefig(os.path.join(outdir, f'{i.roi.replace(" ", "_")}_z{i.z}_{i.code}.png'), dpi=80)
        plt.close(fig)
    print(f'  wrote {len(seen)} slice image(s) to {outdir}')


# ----------------------------------------------------------------------------- commands
def cmd_scan(a):
    ref = RefCT(a.dir)
    inv = ref.inv
    print(f'CT: {ref.n} slices  z {ref.zs[0]}..{ref.zs[-1]}  patient {ref.fields.get("PatientID")} {ref.fields.get("PatientName")}')
    print(f'    study {ref.study_uid}\n    series {ref.series_uid}\n    FoR {ref.for_uid}')
    ss_by_uid = {}
    for p, d in inv.get('RTSTRUCT', []):
        ss_by_uid[d.SOPInstanceUID] = d
        qi = qa_struct(d, ref)
        print(f'\nRTSTRUCT {d.get("InstanceCreationTime")}  {os.path.basename(p)}\n   label "{d.get("StructureSetLabel")}"  ROIs: ' +
              ', '.join(f'{n}({types})' for n, types in
                        ((roi_names(d)[int(o.ReferencedROINumber)], o.get('RTROIInterpretedType')) for o in d.RTROIObservationsSequence)))
        print('   QA:', summarize(qi))
        for i in [i for i in qi if i.sev == 'ERROR'][:5]:
            print(f'     ERROR {i.roi} z={i.z} {i.code}: {i.msg}')
    for p, d in inv.get('RTPLAN', []):
        s = plan_struct_uid(d)
        print(f'\nRTPLAN {d.get("InstanceCreationTime")}  "{d.RTPlanLabel}" / "{d.get("RTPlanName")}"  {d.get("ApprovalStatus")}  {os.path.basename(p)}')
        print(f'   {len(d.BeamSequence)} beams: ' + ', '.join(f'{b.BeamName}(G{float(b.ControlPointSequence[0].GantryAngle):.0f})' for b in d.BeamSequence))
        tgt = ss_by_uid.get(s)
        print('   -> structure set:', f'{tgt.InstanceCreationTime} ({len(tgt.StructureSetROISequence)} ROIs)' if tgt else f'{s} (not in folder)')
    for p, d in inv.get('RTDOSE', []):
        print(f'\nRTDOSE {os.path.basename(p)}  -> plan(s): ' + ', '.join(r.ReferencedSOPInstanceUID[-14:] for r in d.get('ReferencedRTPlanSequence', [])))


def cmd_check(a):
    ds = rd(a.struct)
    ref = RefCT(a.ref) if a.ref else None
    issues = qa_struct(ds, ref)
    print(f'{a.struct}\n  patient {ds.PatientID} "{ds.PatientName}"  ROIs: {", ".join(roi_names(ds).values())}')
    print_issues(issues, verbose=a.verbose)
    print('  SUMMARY:', summarize(issues))
    if a.png:
        render_pngs(ds, issues, a.png)
    return 1 if any(i.sev == 'ERROR' for i in issues) else 0


def cmd_fix(a):
    ds = rd(a.struct)
    ref = RefCT(a.ref) if a.ref else None
    before = qa_struct(ds, ref)
    print_issues(before, 'BEFORE:', verbose=a.verbose)
    log = fix_struct(ds, set(a.rois) if a.rois else None, fill_holes=a.fill_holes, normalize=a.normalize_orientation)
    print(f'\nREPAIRS: {len(log)} slice(s) rewritten')
    for name, z, what, b, af in log:
        print(f'   {name:22} z={z:<8} {what:28} area {b:9.1f} -> {af:9.1f} mm2 ({(af - b) / b * 100 if b else 0:+.2f}%)')
    if not a.keep_uid:
        ds.SOPInstanceUID = generate_uid(prefix='2.25.')
        if getattr(ds, 'file_meta', None) and 'MediaStorageSOPInstanceUID' in ds.file_meta:
            ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    wr(ds, a.output, a.part10)
    after = qa_struct(rd(a.output), ref)
    print_issues(after, '\nAFTER (re-read from the written file):', verbose=a.verbose)
    left = [i for i in after if i.sev == 'ERROR']
    print(f'\n  wrote {a.output}\n  {"FIXED - no errors remain" if not left else "ERRORS REMAIN - not auto-repairable"}  ({summarize(after)})')
    return 1 if left else 0


def cmd_compare(a):
    A, B = rd(a.a), rd(a.b)
    if A.Modality == 'RTSTRUCT':
        ca, cb = roi_contours(A), roi_contours(B)
        print(f'{"ROI":24}{"A contours":>11}{"B contours":>11}  result')
        for n in sorted(set(ca) | set(cb)):
            if n not in ca or n not in cb:
                print(f'{n:24}{"-" if n not in ca else sum(len(v) for v in ca[n].values()):>11}{"-" if n not in cb else sum(len(v) for v in cb[n].values()):>11}  only in {"B" if n not in ca else "A"}')
                continue
            la = [(z, p) for z in sorted(ca[n]) for p, _ in ca[n][z]]
            lb = [(z, p) for z in sorted(cb[n]) for p, _ in cb[n][z]]
            same = len(la) == len(lb) and all(x[0] == y[0] and x[1].shape == y[1].shape and np.allclose(x[1], y[1], atol=1e-3) for x, y in zip(la, lb))
            note = 'IDENTICAL geometry' if same else 'DIFFERENT'
            if not same:
                za, zb = {z for z, _ in la}, {z for z, _ in lb}
                note += f' (slices only in A: {len(za - zb)}, only in B: {len(zb - za)})'
            print(f'{n:24}{len(la):>11}{len(lb):>11}  {note}')
        skip = {'ROIContourSequence', 'StructureSetROISequence', 'RTROIObservationsSequence', 'ReferencedFrameOfReferenceSequence'}
    else:
        skip = set()
    fa, fb = _flat(A, skip), _flat(B, skip)
    diff = [k for k in sorted(set(fa) | set(fb)) if fa.get(k) != fb.get(k)]
    print(f'\nheader/plan tag differences: {len(diff)}')
    for k in diff[:80]:
        print(f'  {k}\n      A: {fa.get(k, "<absent>")}\n      B: {fb.get(k, "<absent>")}')


def _flat(ds, skip, pre=''):
    out = {}
    for e in ds:
        if e.tag.group == 0x7fe0 or e.keyword in skip:
            continue
        k = f'{pre}{e.keyword or e.tag}'
        if e.VR == 'SQ':
            for i, it in enumerate(e.value):
                out.update(_flat(it, skip, f'{k}[{i}].'))
        else:
            v = e.value
            out[k] = str(list(v) if isinstance(v, pydicom.multival.MultiValue) else v)[:100]
    return out


def cmd_relabel(a):
    ref = RefCT(a.ref)
    print(f'Reference (Mosaiq CT): patient {ref.fields.get("PatientID")} "{ref.fields.get("PatientName")}"  study {ref.study_uid[-20:]}  {ref.n} slices')
    s = rd(a.struct)
    pre = qa_struct(s, ref)
    if any(i.sev == 'ERROR' and i.code in ('SELF_INTERSECT', 'HOLE', 'SLICE_GAP', 'TOO_FEW_POINTS') for i in pre) and not a.allow_bad_contours:
        print_issues([i for i in pre if i.sev == 'ERROR' and i.code in ('SELF_INTERSECT', 'HOLE', 'SLICE_GAP', 'TOO_FEW_POINTS')],
                     '\nSTOP: the structure set has contour defects that will likely fail in Luna. Run "fix" first (or pass --allow-bad-contours).')
        return 2
    print('\nIdentifier differences found before relabel:')
    for i in pre:
        if i.code in ('ID_MISMATCH', 'FOR_MISMATCH', 'SERIES_MISMATCH', 'REF_CT_MISSING', 'Z_MISMATCH'):
            print(f'  {i.code}: {i.msg}')
    keep = set(a.keep) if a.keep else None
    rtype = dict(x.split('=', 1) for x in a.roi_type) if a.roi_type else None
    unm = relabel_struct(s, ref, keep, rtype)
    if unm:
        print(f'  WARNING: {unm} contour(s) have no Mosaiq CT slice at their z')
    p = None
    if a.plan:
        p = rd(a.plan)
        mq = find_mosaiq_plan(p, ref)
        print(f'\nPlan "{p.RTPlanLabel}": Mosaiq plan with identical beams = ' + (f'"{mq.RTPlanLabel}" / "{mq.get("RTPlanName")}"' if mq else 'none found'))
        relabel_plan(p, ref, s.SOPInstanceUID, mq if (a.match_plan_label and mq) else None)
    os.makedirs(a.output, exist_ok=True)
    so = os.path.join(a.output, os.path.basename(a.struct))
    wr(s, so, a.part10)
    print(f'\nwrote {so}')
    po = None
    if p is not None:
        po = os.path.join(a.output, os.path.basename(a.plan))
        wr(p, po, a.part10)
        print(f'wrote {po}')
    print('\nVERIFY (re-reading written files):')
    ok = verify_files(ref, rd(so), rd(po) if po else None, ref_plan_label=bool(a.plan))
    return 0 if ok else 1


def cmd_verify(a):
    ref = RefCT(a.ref)
    return 0 if verify_files(ref, rd(a.struct) if a.struct else None, rd(a.plan) if a.plan else None, ref_plan_label=bool(a.plan)) else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    s = sp.add_parser('scan'); s.add_argument('dir'); s.set_defaults(f=cmd_scan)
    s = sp.add_parser('check'); s.add_argument('struct'); s.add_argument('--ref', help='Mosaiq folder (CT) to check IDs / z against')
    s.add_argument('--png', help='folder for images of problem slices'); s.add_argument('-v', '--verbose', action='store_true'); s.set_defaults(f=cmd_check)
    s = sp.add_parser('fix'); s.add_argument('struct'); s.add_argument('-o', '--output', required=True)
    s.add_argument('--ref'); s.add_argument('--rois', nargs='*', help='only repair these ROI names (default all)')
    s.add_argument('--fill-holes', action='store_true', help='remove interior holes (nested contours) instead of keeping them')
    s.add_argument('--normalize-orientation', action='store_true', help='also rewrite clockwise contours as counter-clockwise')
    s.add_argument('--keep-uid', action='store_true', help='keep the original SOPInstanceUID (default: new UID)')
    s.add_argument('--part10', action='store_true'); s.add_argument('-v', '--verbose', action='store_true'); s.set_defaults(f=cmd_fix)
    s = sp.add_parser('compare'); s.add_argument('a'); s.add_argument('b'); s.set_defaults(f=cmd_compare)
    s = sp.add_parser('relabel'); s.add_argument('--ref', required=True, help='Mosaiq export folder (must contain the CT)')
    s.add_argument('--struct', required=True); s.add_argument('--plan'); s.add_argument('-o', '--output', required=True)
    s.add_argument('--keep', nargs='*', help='keep only these ROI names, e.g. --keep "Body 1" "Free breathing"')
    s.add_argument('--roi-type', nargs='*', metavar='NAME=TYPE', help='e.g. "Body 1=EXTERNAL"')
    s.add_argument('--match-plan-label', action='store_true', help='copy RTPlanLabel/Name from the Mosaiq plan with identical beams')
    s.add_argument('--allow-bad-contours', action='store_true'); s.add_argument('--part10', action='store_true'); s.set_defaults(f=cmd_relabel)
    s = sp.add_parser('verify'); s.add_argument('--ref', required=True); s.add_argument('--struct'); s.add_argument('--plan'); s.set_defaults(f=cmd_verify)
    a = ap.parse_args()
    sys.exit(a.f(a) or 0)


if __name__ == '__main__':
    main()
