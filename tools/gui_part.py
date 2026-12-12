# ============================================================================= GUI (tkinter - ships with Python)
import contextlib, io, queue, re, struct, threading, time, traceback, zlib
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

APP_TITLE = 'Contour Verification  -  review, fix & export structures for Luna'
ERR_RED = '#e53935'
WARN_ORANGE = '#fb8c00'
PALETTE = ['#1976d2', '#2e7d32', '#8e24aa', '#f57c00', '#00838f', '#6d4c41', '#d81b60', '#7cb342', '#5c6bc0', '#546e7a']


def hex_rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)


def png_bytes(a):
    """RGB uint8 array -> PNG bytes (Tk can load these directly; no PIL needed)."""
    h, w, _ = a.shape
    raw = np.concatenate([np.zeros((h, 1), np.uint8), a.reshape(h, w * 3)], 1).tobytes()

    def chunk(t, d):
        c = struct.pack('>I', len(d)) + t + d
        return c + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(raw, 1)) + chunk(b'IEND', b'')


# ----------------------------------------------------------------------------- analysis helpers
def flag_map(cons, issues):
    """(roi, z) -> {contour index: {codes}} : which individual contours the issues refer to."""
    fm = collections.defaultdict(dict)
    for i in issues:
        if i.sev == 'INFO' or i.z is None or i.roi not in cons:
            continue
        z = round(float(i.z), 2)
        lst = cons[i.roi].get(z)
        if not lst:
            continue
        areas = [abs(shoelace(p[:, :2])) for p, _ in lst]
        for k, (p, _) in enumerate(lst):
            q = p[:, :2]
            if i.code == 'SELF_INTERSECT':
                hit = len(q) >= 4 and not Polygon(q).is_valid
            elif i.code == 'SLIVER':
                hit = areas[k] < SLIVER_AREA_MM2
            elif i.code == 'DUP_POINTS':
                hit = bool(np.any(np.all(np.isclose(q[1:], q[:-1]), axis=1)) or np.allclose(q[0], q[-1]))
            elif i.code == 'HOLE':
                hit = areas[k] < max(areas) and any(Polygon(o[:, :2]).buffer(0).contains(Polygon(q).buffer(0)) for o, _ in lst if o is not p)
            else:
                hit = True
            if hit:
                fm[(i.roi, z)].setdefault(k, set()).add(i.code)
    return fm


def load_structure(path, ref):
    ds = rd(path)
    cons = roi_contours(ds)
    iss = qa_struct(ds, ref)
    return ds, cons, iss, flag_map(cons, iss)


def roi_types(ds):
    nm = roi_names(ds)
    return {nm[int(o.ReferencedROINumber)]: str(o.get('RTROIInterpretedType', '')) for o in ds.get('RTROIObservationsSequence', [])}


def count_sev(issues, roi):
    e = sum(1 for i in issues if i.roi == roi and i.sev == 'ERROR')
    w = sum(1 for i in issues if i.roi == roi and i.sev == 'WARN')
    return e, w


def export_files(ds_work, ss_name, plan_path, ref, keep, body_roi, set_external, match_label, part10, outdir, log):
    ss = copy.deepcopy(ds_work)
    ss.SOPInstanceUID = generate_uid(prefix='2.25.')
    rtype = {body_roi: 'EXTERNAL'} if (set_external and body_roi) else None
    log(f'Exporting ROIs: {", ".join(sorted(keep))}')
    unm = relabel_struct(ss, ref, set(keep), rtype)
    if unm:
        log(f'WARNING: {unm} contour(s) had no Mosaiq CT slice at their z')
    plan = None
    if plan_path:
        plan = rd(plan_path)
        mq = find_mosaiq_plan(plan, ref)
        log(f'Plan: "{plan.RTPlanLabel}"   Mosaiq plan with identical beams: ' + (f'"{mq.RTPlanLabel}"' if mq else 'none'))
        relabel_plan(plan, ref, ss.SOPInstanceUID, mq if (match_label and mq) else None)
    os.makedirs(outdir, exist_ok=True)
    so = os.path.join(outdir, 'RS.' + ss.SOPInstanceUID + '.dcm')
    wr(ss, so, part10)
    log(f'Wrote {so}')
    po = None
    if plan is not None:
        po = os.path.join(outdir, 'RP.' + plan.SOPInstanceUID + '.dcm')
        wr(plan, po, part10)
        log(f'Wrote {po}')
    log('\nVerification (re-reading the written files):')
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ok = verify_files(ref, rd(so), rd(po) if po else None, ref_plan_label=bool(plan))
    log(buf.getvalue().rstrip())
    return ok


# ----------------------------------------------------------------------------- 3D point-cloud renderer
class Cloud:
    """Surface point cloud of one or more ROIs (rings + terraced fill) with per-point normals and error flags."""
    OFFS = (-0.9, -0.675, -0.45, -0.225, 0.0, 0.225, 0.45, 0.675, 0.9)

    def __init__(self):
        self.P = np.zeros((0, 3), np.float32); self.N = np.zeros((0, 3), np.float32)
        self.C = np.zeros((0, 3), np.float32); self.F = np.zeros(0, bool); self.Z = np.zeros(0, np.float32)
        self.labels = []

    @classmethod
    def build(cls, cons, flags, colors, rois, max_pts=1500000):
        c = cls()
        P, N, C, F, Z = [], [], [], [], []
        total = sum(len(p) for r in rois for lst in cons[r].values() for p, _ in lst)
        stride_g = max(1, int(np.ceil(total * len(cls.OFFS) / max_pts)))
        for r in rois:
            col = hex_rgb(colors.get(r, '#1976d2'))
            zs = sorted(cons[r])
            step = float(np.median(np.diff(zs))) if len(zs) > 1 else 2.0
            offs = np.array(cls.OFFS) * step / 2.0
            for z in zs:
                for k, (p, _) in enumerate(cons[r][z]):
                    q = p[:, :2]
                    if len(q) < 4:
                        continue
                    seg = np.mean(np.linalg.norm(np.roll(q, -1, 0) - q, axis=1))
                    st = max(1, int(1.0 / max(seg, 1e-3))) * stride_g
                    q = q[::st]
                    if len(q) < 3:
                        continue
                    t = np.roll(q, -1, 0) - np.roll(q, 1, 0)
                    nl = np.linalg.norm(t, axis=1, keepdims=True); nl[nl == 0] = 1
                    n2 = np.column_stack([t[:, 1], -t[:, 0]]) / nl
                    if shoelace(q) < 0:
                        n2 = -n2
                    n3 = np.column_stack([n2, np.zeros(len(n2))])
                    flagged = k in flags.get((r, z), {})
                    for o in offs:
                        P.append(np.column_stack([q, np.full(len(q), z + o)])); N.append(n3)
                        C.append(np.tile(col, (len(q), 1))); F.append(np.full(len(q), flagged)); Z.append(np.full(len(q), z))
                    if flagged:
                        ctr = q.mean(0)
                        c.labels.append((np.array([ctr[0], q[:, 1].min(), z]), f'{r} z={z:g}: ' + '/'.join(sorted(flags[(r, z)][k]))))
        if P:
            c.P = np.vstack(P).astype(np.float32); c.N = np.vstack(N).astype(np.float32); c.C = np.vstack(C).astype(np.float32)
            c.F = np.concatenate(F); c.Z = np.concatenate(Z).astype(np.float32)
        return c

    @staticmethod
    def rot(az, el):
        a, e = np.radians(az), np.radians(el)
        Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        Rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
        return Rx @ Rz

    def render(self, W, H, az, el, zoom, center, radius, cur_z=None, stride=1, show_errors=True):
        img = np.full((H, W, 3), 247, np.uint8)
        labels = []
        if not len(self.P):
            return img, labels
        R = self.rot(az, el)
        scale = 0.46 * min(W, H) / max(radius, 1) * zoom

        def proj(v):
            w = (v - center) @ R.T
            return w[:, 0] * scale + W / 2, -w[:, 2] * scale + H / 2, w[:, 1]
        sel = slice(None, None, stride) if stride > 1 else slice(None)
        P, N, C, F, Z = self.P[sel], self.N[sel], self.C[sel], self.F[sel], self.Z[sel]
        sx, sy, d = proj(P)
        nn = N @ R.T
        lum = np.clip(nn @ np.array([-0.3, -0.8, 0.5]), 0, 1) * 0.62 + 0.38
        keep = nn[:, 1] < 0.2
        order = np.argsort(-d[keep])
        idx = np.nonzero(keep)[0][order]
        col = (C[idx] * lum[idx, None]).clip(0, 255).astype(np.uint8)
        ix, iy = np.rint(sx[idx]).astype(int), np.rint(sy[idx]).astype(int)

        def put(ix, iy, col, r):
            for dx in range(r):
                for dy in range(r):
                    x, y = ix + dx - r // 2, iy + dy - r // 2
                    m = (x >= 0) & (x < W) & (y >= 0) & (y < H)
                    img[y[m], x[m]] = col[m] if col.ndim == 2 else col
        put(ix, iy, col, 3 if stride == 1 else 4)
        if cur_z is not None:
            m = np.abs(Z - cur_z) < 0.05
            if m.any():
                put(np.rint(sx[m]).astype(int), np.rint(sy[m]).astype(int), np.array([255, 193, 7], np.uint8), 2)
        if show_errors and F.any():
            put(np.rint(sx[F]).astype(int), np.rint(sy[F]).astype(int), np.array([229, 57, 53], np.uint8), 4)
            if self.labels:
                lx, ly, _ = proj(np.array([l[0] for l in self.labels]))
                labels = [(lx[k], ly[k], self.labels[k][1]) for k in range(min(len(self.labels), 14))]
        return img, labels


# ----------------------------------------------------------------------------- application
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry('1500x940')
        self.minsize(1100, 720)
        self.q = queue.Queue()
        self.busy = False
        self.ref = None
        self.ss_items, self.plan_items = [], []
        self.ss_path = None
        self.orig = self.work = None
        self.cons_o, self.cons_w = {}, {}
        self.iss_o, self.iss_w = [], []
        self.flag_o, self.flag_w = {}, {}
        self.fixed, self.changed = set(), set()
        self.colors, self.exp_vars, self.rois = {}, {}, []
        self.zs = []
        self.cur = 0
        self.bounds = None
        self.az, self.el, self.zoom3d = 20.0, 12.0, 1.0
        self.cloud_cache = {}
        self.photo3d = None
        self._drag = None
        self._rows = []
        self._build()
        self.after(100, self._poll)

    # ------------------------------------------------------------------ layout
    def _build(self):
        P = dict(padx=4, pady=2)
        top = ttk.LabelFrame(self, text='Source'); top.pack(fill='x', padx=8, pady=(6, 2))
        self.src, self.out = tk.StringVar(), tk.StringVar()
        ttk.Label(top, text='Mosaiq export folder').grid(row=0, column=0, sticky='w', **P)
        ttk.Entry(top, textvariable=self.src).grid(row=0, column=1, sticky='we', **P)
        ttk.Button(top, text='Browse...', command=lambda: self._browse(self.src)).grid(row=0, column=2, **P)
        self.scan_btn = ttk.Button(top, text='Scan', command=self.scan); self.scan_btn.grid(row=0, column=3, **P)
        ttk.Label(top, text='Structure set').grid(row=1, column=0, sticky='w', **P)
        self.ss_cb = ttk.Combobox(top, state='readonly'); self.ss_cb.grid(row=1, column=1, sticky='we', **P)
        self.ss_cb.bind('<<ComboboxSelected>>', lambda e: self._ss_selected())
        ttk.Label(top, text='Plan').grid(row=2, column=0, sticky='w', **P)
        self.plan_cb = ttk.Combobox(top, state='readonly'); self.plan_cb.grid(row=2, column=1, sticky='we', **P)
        self.plan_cb.bind('<<ComboboxSelected>>', lambda e: self._plan_selected())
        self.ovr_ss, self.ovr_plan = tk.StringVar(), tk.StringVar()
        ttk.Label(top, text='...or Monaco structure file').grid(row=3, column=0, sticky='w', **P)
        ttk.Entry(top, textvariable=self.ovr_ss).grid(row=3, column=1, sticky='we', **P)
        ttk.Button(top, text='Browse...', command=lambda: self._browse_file(self.ovr_ss)).grid(row=3, column=2, **P)
        ttk.Button(top, text='Load', command=self._load_override).grid(row=3, column=3, **P)
        ttk.Label(top, text='...or Monaco plan file').grid(row=4, column=0, sticky='w', **P)
        ttk.Entry(top, textvariable=self.ovr_plan).grid(row=4, column=1, sticky='we', **P)
        ttk.Button(top, text='Browse...', command=lambda: self._browse_file(self.ovr_plan)).grid(row=4, column=2, **P)
        top.columnconfigure(1, weight=1)

        body = ttk.PanedWindow(self, orient='horizontal'); body.pack(fill='both', expand=True, padx=8, pady=2)
        # ---- left: ROI table + actions + options
        left = ttk.Frame(body); body.add(left, weight=1)
        rf = ttk.LabelFrame(left, text='Structures  (click the box to choose what is exported to Luna)'); rf.pack(fill='both', expand=True)
        cols = ('exp', 'roi', 'type', 'orig', 'now')
        self.rtree = ttk.Treeview(rf, columns=cols, show='headings', height=9, selectmode='browse')
        for c, w, t in (('exp', 48, 'Export'), ('roi', 150, 'ROI'), ('type', 70, 'Type'), ('orig', 80, 'As imported'), ('now', 80, 'After fix')):
            self.rtree.heading(c, text=t); self.rtree.column(c, width=w, anchor='center' if c != 'roi' else 'w')
        self.rtree.pack(fill='both', expand=True, padx=4, pady=4)
        self.rtree.bind('<Button-1>', self._roi_click)
        self.rtree.bind('<<TreeviewSelect>>', lambda e: self._after_move())
        bf = ttk.Frame(rf); bf.pack(fill='x', padx=4, pady=(0, 4))
        ttk.Button(bf, text='Fix all with problems', command=lambda: self.fix(None)).pack(side='left', padx=2)
        ttk.Button(bf, text='Fix selected', command=lambda: self.fix('sel')).pack(side='left', padx=2)
        ttk.Button(bf, text='Revert fixes', command=self.revert).pack(side='left', padx=2)
        bf2 = ttk.Frame(rf); bf2.pack(fill='x', padx=4, pady=(0, 4))
        ttk.Button(bf2, text='Select all', command=lambda: self._set_all(True)).pack(side='left', padx=2)
        ttk.Button(bf2, text='None', command=lambda: self._set_all(False)).pack(side='left', padx=2)
        ttk.Button(bf2, text='SGRT only (body / free breathing)', command=self._sgrt_preset).pack(side='left', padx=2)

        of = ttk.LabelFrame(left, text='Repair & export options'); of.pack(fill='x', pady=4)
        self.fill_holes, self.normalize = tk.BooleanVar(), tk.BooleanVar()
        self.match_label, self.part10, self.set_ext = tk.BooleanVar(), tk.BooleanVar(), tk.BooleanVar()
        self.body_roi = tk.StringVar()
        for v, t in ((self.fill_holes, 'Fill interior holes when fixing'), (self.normalize, 'Make contours counter-clockwise when fixing'),
                     (self.match_label, 'Use Mosaiq plan label/name in exported plan'), (self.part10, 'Write DICOM file header (Part 10)')):
            ttk.Checkbutton(of, text=t, variable=v).pack(anchor='w', padx=6)
        f2 = ttk.Frame(of); f2.pack(fill='x', padx=6, pady=2)
        ttk.Checkbutton(f2, text='Mark as EXTERNAL:', variable=self.set_ext).pack(side='left')
        self.body_cb = ttk.Combobox(f2, textvariable=self.body_roi, state='readonly', width=22); self.body_cb.pack(side='left', padx=4)
        ef = ttk.LabelFrame(left, text='Export to Luna'); ef.pack(fill='x')
        f3 = ttk.Frame(ef); f3.pack(fill='x', padx=4, pady=2)
        ttk.Label(f3, text='Output folder').pack(side='left')
        ttk.Entry(f3, textvariable=self.out).pack(side='left', fill='x', expand=True, padx=4)
        ttk.Button(f3, text='...', width=3, command=lambda: self._browse(self.out)).pack(side='left')
        f4 = ttk.Frame(ef); f4.pack(fill='x', padx=4, pady=4)
        self.ex_btn = ttk.Button(f4, text='Export checked structures + plan', command=self.export); self.ex_btn.pack(side='left', padx=2)
        ttk.Button(f4, text='Open folder', command=self.open_out).pack(side='left', padx=2)
        self.status = tk.StringVar(value='Choose the Mosaiq export folder and press Scan.')
        ttk.Label(left, textvariable=self.status, foreground='#1565c0', wraplength=420, justify='left').pack(fill='x', pady=4)
        self.prog = ttk.Progressbar(left, mode='indeterminate'); self.prog.pack(fill='x')

        # ---- right: views
        right = ttk.Frame(body); body.add(right, weight=4)
        vb = ttk.Frame(right); vb.pack(fill='x')
        self.mode = tk.StringVar(value='before')
        for v, t in (('before', 'Before (as imported)'), ('after', 'After fix'), ('compare', 'Compare (repair highlighted)')):
            ttk.Radiobutton(vb, text=t, variable=self.mode, value=v, command=self.refresh_all).pack(side='left', padx=6)
        self.nb = ttk.Notebook(right); self.nb.pack(fill='both', expand=True)
        self.slice_tab, self.tab3d = ttk.Frame(self.nb), ttk.Frame(self.nb)
        self.nb.add(self.slice_tab, text=' Slices '); self.nb.add(self.tab3d, text=' 3D surface ')
        self.nb.bind('<<NotebookTabChanged>>', lambda e: self.refresh_all())
        self.cv = tk.Canvas(self.slice_tab, bg='white', highlightthickness=0); self.cv.pack(fill='both', expand=True)
        self.cv.bind('<Configure>', lambda e: self.draw_slice())
        self.cv.bind('<Button-4>', lambda e: self.step(-1)); self.cv.bind('<Button-5>', lambda e: self.step(1))
        self.cv.bind('<MouseWheel>', lambda e: self.step(-1 if e.delta > 0 else 1))
        t3 = ttk.Frame(self.tab3d); t3.pack(fill='x')
        ttk.Label(t3, text='Show:').pack(side='left', padx=4)
        self.roi3d = tk.StringVar(); self.roi3d_cb = ttk.Combobox(t3, textvariable=self.roi3d, state='readonly', width=26)
        self.roi3d_cb.pack(side='left'); self.roi3d_cb.bind('<<ComboboxSelected>>', lambda e: self.draw3d())
        self.show_err3d = tk.BooleanVar(value=True)
        ttk.Checkbutton(t3, text='Highlight errors', variable=self.show_err3d, command=self.draw3d).pack(side='left', padx=8)
        ttk.Button(t3, text='Reset view', command=self._reset3d).pack(side='left')
        ttk.Label(t3, text='drag = rotate, wheel = zoom, yellow ring = current slice', foreground='#666').pack(side='left', padx=10)
        self.cv3 = tk.Canvas(self.tab3d, bg='#f7f7f7', highlightthickness=0); self.cv3.pack(fill='both', expand=True)
        self.cv3.bind('<Configure>', lambda e: self.draw3d())
        self.cv3.bind('<ButtonPress-1>', self._p3); self.cv3.bind('<B1-Motion>', self._m3); self.cv3.bind('<ButtonRelease-1>', lambda e: self._r3())
        self.cv3.bind('<Double-Button-1>', lambda e: self._reset3d())
        self.cv3.bind('<Button-4>', lambda e: self._zoom3(1.1)); self.cv3.bind('<Button-5>', lambda e: self._zoom3(1 / 1.1))
        self.cv3.bind('<MouseWheel>', lambda e: self._zoom3(1.1 if e.delta > 0 else 1 / 1.1))
        # shared slice navigation
        nav = ttk.Frame(right); nav.pack(fill='x', pady=(2, 0))
        ttk.Button(nav, text='<< prev problem', command=lambda: self.jump_problem(-1)).pack(side='left', padx=2)
        ttk.Button(nav, text='<', width=3, command=lambda: self.step(-1)).pack(side='left')
        self.scale = ttk.Scale(nav, from_=0, to=1, orient='horizontal', command=self._scale_moved); self.scale.pack(side='left', fill='x', expand=True, padx=4)
        ttk.Button(nav, text='>', width=3, command=lambda: self.step(1)).pack(side='left')
        ttk.Button(nav, text='next problem >>', command=lambda: self.jump_problem(1)).pack(side='left', padx=2)
        self.slice_lbl = tk.StringVar(); ttk.Label(nav, textvariable=self.slice_lbl, width=30).pack(side='left', padx=6)
        self.strip = tk.Canvas(right, height=14, bg='#eeeeee', highlightthickness=0); self.strip.pack(fill='x')
        self.strip.bind('<Configure>', lambda e: self.draw_strip())
        self.strip.bind('<Button-1>', self._strip_click)
        # bottom: issues / log
        bot = ttk.Notebook(self); bot.pack(fill='x', padx=8, pady=(2, 8))
        itab, ltab = ttk.Frame(bot), ttk.Frame(bot)
        bot.add(itab, text=' Problems '); bot.add(ltab, text=' Log ')
        cols = ('sev', 'roi', 'z', 'code', 'msg', 'status')
        self.tree = ttk.Treeview(itab, columns=cols, show='headings', height=7)
        for c, w, t in (('sev', 60, 'Severity'), ('roi', 140, 'ROI'), ('z', 70, 'z (mm)'), ('code', 120, 'Problem'), ('msg', 560, 'Detail'), ('status', 90, 'Status')):
            self.tree.heading(c, text=t); self.tree.column(c, width=w, anchor='w')
        self.tree.tag_configure('ERROR', foreground=ERR_RED); self.tree.tag_configure('WARN', foreground='#b26a00'); self.tree.tag_configure('INFO', foreground='#666')
        sb = ttk.Scrollbar(itab, command=self.tree.yview); self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side='left', fill='both', expand=True); sb.pack(side='right', fill='y')
        self.tree.bind('<<TreeviewSelect>>', self._issue_clicked)
        self.logbox = tk.Text(ltab, height=7, wrap='none', font=('Courier', 9))
        lsb = ttk.Scrollbar(ltab, command=self.logbox.yview); self.logbox.configure(yscrollcommand=lsb.set)
        self.logbox.pack(side='left', fill='both', expand=True); lsb.pack(side='right', fill='y')
        self.bind('<Left>', lambda e: self.step(-1)); self.bind('<Right>', lambda e: self.step(1))
        self.bind('<Prior>', lambda e: self.step(-10)); self.bind('<Next>', lambda e: self.step(10))

    # ------------------------------------------------------------------ plumbing
    def _browse(self, var):
        d = filedialog.askdirectory(initialdir=var.get() or os.path.expanduser('~'))
        if d:
            var.set(d)
            if var is self.src and not self.out.get():
                self.out.set(os.path.join(d, 'SGRT_fixed_export'))

    def _browse_file(self, var):
        f = filedialog.askopenfilename(filetypes=[('DICOM', '*.dcm'), ('All files', '*')])
        if f:
            var.set(f)

    def log(self, msg):
        self.q.put(('log', msg))

    def _poll(self):
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == 'log':
                    self.logbox.insert('end', payload + '\n'); self.logbox.see('end')
                elif kind == 'done':
                    payload()
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def bg(self, work, done, msg):
        if self.busy:
            return
        self.busy = True
        self.status.set(msg); self.prog.start(12)

        def runner():
            try:
                res, err = work(), None
            except Exception:
                res, err = None, traceback.format_exc()

            def fin():
                self.busy = False; self.prog.stop()
                if err:
                    self.log(err); self.status.set('Error - see Log tab'); messagebox.showerror('Error', err.strip().splitlines()[-1])
                else:
                    done(res)
            self.q.put(('done', fin))
        threading.Thread(target=runner, daemon=True).start()

    # ------------------------------------------------------------------ scan / load
    def scan(self):
        folder = self.src.get().strip()
        if not os.path.isdir(folder):
            return messagebox.showwarning('Folder', 'Choose the Mosaiq export folder first.')

        def work():
            self.log(f'Scanning {folder} ...')
            ref = RefCT(folder)
            ss = []
            for p, d in ref.inv.get('RTSTRUCT', []):
                self.log(f'  QA of {os.path.basename(p)} ...')
                ss.append((p, d, qa_struct(rd(p), ref)))
            return ref, ss, ref.inv.get('RTPLAN', [])

        def done(res):
            self.ref, self.ss_items, self.plan_items = res
            r = self.ref
            self.log(f'CT: {r.n} slices, patient {r.fields.get("PatientID")} "{r.fields.get("PatientName")}"')
            lab = []
            for p, d, iss in self.ss_items:
                e = sum(i.sev == 'ERROR' for i in iss)
                lab.append(f'{d.get("InstanceCreationTime", "")[:6]}  {d.get("StructureSetLabel", "")}  [{", ".join(roi_names(d).values())}]  ->  '
                           + (f'{e} ERROR(S)' if e else 'no errors'))
            self.ss_cb['values'] = lab
            idx = {d.SOPInstanceUID: n for n, (_, d, _) in enumerate(self.ss_items)}
            pl = ['(no plan - structure set only)']
            for p, d in self.plan_items:
                n = idx.get(plan_struct_uid(d))
                pl.append(f'{d.get("InstanceCreationTime", "")[:6]}  "{d.RTPlanLabel}" / "{d.get("RTPlanName")}"  {len(d.BeamSequence)} beams  ->  structure set #{n + 1 if n is not None else "?"}')
            self.plan_cb['values'] = pl
            self.plan_cb.current(0)
            if self.ss_items:
                worst = max(range(len(self.ss_items)), key=lambda i: sum(x.sev == 'ERROR' for x in self.ss_items[i][2]))
                self.ss_cb.current(worst)
                self._ss_selected()
            self.status.set(f'Found {len(self.ss_items)} structure set(s) and {len(self.plan_items)} plan(s).')
        self.bg(work, done, 'Scanning ...')

    def _confirm_discard(self):
        return not self.fixed or messagebox.askyesno('Unsaved repairs', 'Loading another structure set discards the repairs made so far. Continue?')

    def _ss_selected(self):
        i = self.ss_cb.current()
        if i >= 0 and self._confirm_discard():
            self.load(self.ss_items[i][0])

    def _plan_selected(self):
        i = self.plan_cb.current() - 1
        if i >= 0:
            uid = plan_struct_uid(self.plan_items[i][1])
            for n, (p, d, _) in enumerate(self.ss_items):
                if d.SOPInstanceUID == uid and p != self.ss_path and self._confirm_discard():
                    self.ss_cb.current(n); self.load(p)

    def _load_override(self):
        p = self.ovr_ss.get().strip()
        if not self.ref:
            return messagebox.showinfo('Load', 'Scan the Mosaiq folder first - its CT is the reference.')
        if p and os.path.isfile(p) and self._confirm_discard():
            self.load(p)

    def plan_path(self):
        if self.ovr_plan.get().strip():
            return self.ovr_plan.get().strip()
        i = self.plan_cb.current() - 1
        return self.plan_items[i][0] if i >= 0 else None

    def load(self, path):
        def work():
            self.log(f'\nLoading {path} ...')
            return load_structure(path, self.ref)

        def done(res):
            ds, cons, iss, fl = res
            self.ss_path = path
            self.orig, self.work = ds, copy.deepcopy(ds)
            self.cons_o = self.cons_w = cons
            self.iss_o = self.iss_w = iss
            self.flag_o = self.flag_w = fl
            self.fixed, self.changed = set(), set()
            self.cloud_cache.clear()
            self.rois = list(roi_names(ds).values())
            self.colors = {n: PALETTE[k % len(PALETTE)] for k, n in enumerate(self.rois)}
            self.exp_vars = {n: True for n in self.rois}
            self.zs = sorted({z for by in cons.values() for z in by})
            allp = np.vstack([p[:, :2] for by in cons.values() for lst in by.values() for p, _ in lst])
            self.bounds = (allp.min(0), allp.max(0))
            errz = {round(float(i.z), 2) for i in iss if i.sev == 'ERROR' and i.z is not None}
            self.cur = next((k for k, z in enumerate(self.zs) if z in errz), 0)
            self.scale.configure(to=max(len(self.zs) - 1, 1)); self.scale.set(self.cur)
            self.body_cb['values'] = self.rois
            g = [n for n in self.rois if re.search(r'body|external|patient', n, re.I)]
            self.body_roi.set(g[0] if g else '')
            self.roi3d_cb['values'] = ['All structures'] + self.rois
            self.roi3d.set(g[0] if g else 'All structures')
            self.mode.set('before')
            self.log(f'Loaded: {len(self.rois)} ROIs, {len(self.zs)} slices.  {summarize(iss)}')
            self.status.set(f'{os.path.basename(path)}: {summarize(iss)}. Scroll the slices, then fix.')
            self.refresh_all()
        self.bg(work, done, 'Loading and analysing ...')

    # ------------------------------------------------------------------ ROI table
    def vis(self):
        """ROIs ticked in the table: only these are drawn and counted in the viewer."""
        return [n for n in self.rois if self.exp_vars.get(n)]

    def _view(self):
        """(cons, flags, issues) shown for the current mode, limited to ticked ROIs."""
        if self.mode.get() == 'before':
            cons, flags, iss = self.cons_o, self.flag_o, self.iss_o
        elif self.mode.get() == 'after':
            cons, flags, iss = self.cons_w, self.flag_w, self.iss_w
        else:
            cons, flags, iss = self.cons_w, self.flag_o, self.iss_o
        v = set(self.vis())
        return cons, flags, [i for i in iss if i.roi in v or i.roi not in self.rois]

    def _refresh_table(self):
        sel = self.rtree.selection()
        self.rtree.delete(*self.rtree.get_children())
        types = roi_types(self.orig) if self.orig else {}
        for k, n in enumerate(self.rois):
            eo, wo = count_sev(self.iss_o, n); ew, ww = count_sev(self.iss_w, n)
            orig = 'OK' if not (eo or wo) else f'{eo} err / {wo} warn'
            now = ('fixed' if n in self.fixed and not ew else ('OK' if not (ew or ww) else f'{ew} err / {ww} warn')) if self.fixed else '-'
            self.rtree.insert('', 'end', iid=str(k), values=('[x]' if self.exp_vars.get(n) else '[ ]', n, types.get(n, ''), orig, now), tags=(f'r{k}',))
            self.rtree.tag_configure(f'r{k}', foreground=self.colors.get(n, 'black'))
        if sel and self.rtree.exists(sel[0]):
            self.rtree.selection_set(sel[0])

    def _roi_click(self, e):
        if self.rtree.identify_region(e.x, e.y) != 'cell' or self.rtree.identify_column(e.x) != '#1':
            return
        row = self.rtree.identify_row(e.y)
        if row:
            n = self.rois[int(row)]
            self.exp_vars[n] = not self.exp_vars[n]
            self.cloud_cache.clear()
            self.refresh_all()
            return 'break'

    def _set_all(self, v):
        self.exp_vars = {n: v for n in self.rois}; self.cloud_cache.clear(); self.refresh_all()

    def _sgrt_preset(self):
        self.exp_vars = {n: bool(re.search(r'body|external|patient|free|breath|dibh', n, re.I)) for n in self.rois}; self.cloud_cache.clear(); self.refresh_all()

    def sel_roi(self):
        s = self.rtree.selection()
        return self.rois[int(s[0])] if s else None

    # ------------------------------------------------------------------ fix / revert
    def fix(self, which):
        if not self.work:
            return
        if which == 'sel':
            n = self.sel_roi()
            if not n:
                return messagebox.showinfo('Fix', 'Select a structure in the table first.')
            targets = {n}
        else:
            targets = {n for n in self.rois if any(i.roi == n and i.sev != 'INFO' for i in self.iss_w)}
            if not targets:
                return messagebox.showinfo('Fix', 'No structure has problems to fix.')
        fh, nm = self.fill_holes.get(), self.normalize.get()

        def work():
            self.log(f'\nFIXING: {", ".join(sorted(targets))}')
            log = fix_struct(self.work, targets, fill_holes=fh, normalize=nm)
            for name, z, what, b, a in log:
                self.log(f'   {name:22} z={z:<8} {what:28} area {b:10.1f} -> {a:10.1f} mm2 ({(a - b) / b * 100 if b else 0:+.2f}%)')
            cons = roi_contours(self.work)
            iss = qa_struct(self.work, self.ref)
            return log, cons, iss, flag_map(cons, iss)

        def done(res):
            log, cons, iss, fl = res
            self.cons_w, self.iss_w, self.flag_w = cons, iss, fl
            self.fixed |= targets
            self.changed |= {(n, z) for n, z, *_ in log}
            self.cloud_cache.clear()
            self.log(f'Repaired {len(log)} slice(s). Now: {summarize(iss)}')
            self.status.set(f'Repaired {len(log)} slice(s). {summarize(iss)}. Review in Compare mode, then export.')
            self.mode.set('compare')
            errz = {round(float(i.z), 2) for i in self.iss_o if i.sev == 'ERROR' and i.z is not None}
            first = next((k for k, z in enumerate(self.zs) if z in errz and any(c[1] == z for c in self.changed)), None)
            if first is None:
                first = next((k for k, z in enumerate(self.zs) if any(c[1] == z for c in self.changed)), None)
            if first is not None:
                self.cur = first; self.scale.set(first)
            self.refresh_all()
        self.bg(work, done, 'Repairing ...')

    def revert(self):
        if not self.orig:
            return
        self.work = copy.deepcopy(self.orig)
        self.cons_w, self.iss_w, self.flag_w = self.cons_o, self.iss_o, self.flag_o
        self.fixed, self.changed = set(), set()
        self.cloud_cache.clear(); self.mode.set('before')
        self.status.set('Repairs reverted.'); self.log('Repairs reverted.')
        self.refresh_all()

    # ------------------------------------------------------------------ navigation
    def _goto(self, k):
        if not self.zs:
            return
        self.cur = int(min(max(k, 0), len(self.zs) - 1))
        self.scale.set(self.cur)
        self._after_move()

    def _scale_moved(self, v):
        k = int(round(float(v)))
        if k != self.cur and self.zs:
            self.cur = min(max(k, 0), len(self.zs) - 1)
            self._after_move()

    def step(self, d):
        self._goto(self.cur + d)

    def _after_move(self):
        if not self.orig:
            return
        if self.nb.index(self.nb.select()) == 0:
            self.draw_slice()
        else:
            self.draw3d(quick=True)
        self.draw_strip()
        z = self.zs[self.cur]
        n = self._issues_at(z)
        self.slice_lbl.set(f'slice {self.cur + 1}/{len(self.zs)}  z={z:g}' + (f'  [{n} problem(s)]' if n else ''))

    def _issues_at(self, z):
        return sum(1 for i in self._view()[2] if i.sev != 'INFO' and i.z is not None and round(float(i.z), 2) == z)

    def _problem_slices(self):
        zs = {round(float(i.z), 2) for i in self._view()[2] if i.sev != 'INFO' and i.z is not None}
        if self.mode.get() == 'compare':
            zs |= {c[1] for c in self.changed}
        return [k for k, z in enumerate(self.zs) if z in zs]

    def jump_problem(self, d):
        ps = self._problem_slices()
        if not ps:
            return
        cand = [k for k in ps if (k > self.cur if d > 0 else k < self.cur)]
        self._goto((cand[0] if d > 0 else cand[-1]) if cand else (ps[0] if d > 0 else ps[-1]))

    def _strip_click(self, e):
        if self.zs:
            self._goto(int(e.x / max(self.strip.winfo_width(), 1) * (len(self.zs) - 1) + 0.5))

    def draw_strip(self):
        s = self.strip
        s.delete('all')
        if not self.zs:
            return
        W, n = max(s.winfo_width(), 10), len(self.zs)
        iss = self._view()[2]
        err = {round(float(i.z), 2) for i in iss if i.sev == 'ERROR' and i.z is not None}
        warn = {round(float(i.z), 2) for i in iss if i.sev == 'WARN' and i.z is not None}
        for k, z in enumerate(self.zs):
            x = k / max(n - 1, 1) * (W - 4) + 2
            if z in err:
                s.create_rectangle(x - 1.5, 0, x + 1.5, 14, fill=ERR_RED, outline='')
            elif z in warn:
                s.create_rectangle(x - 1, 3, x + 1, 11, fill=WARN_ORANGE, outline='')
            if self.mode.get() == 'compare' and any(c[1] == z for c in self.changed):
                s.create_rectangle(x - 1.5, 11, x + 1.5, 14, fill='#2e7d32', outline='')
        x = self.cur / max(n - 1, 1) * (W - 4) + 2
        s.create_line(x, 0, x, 14, fill='black', width=2)

    # ------------------------------------------------------------------ problems list
    def _issue_clicked(self, e):
        sel = self.tree.selection()
        if not sel:
            return
        i = self._rows[int(sel[0])]
        if i.roi in self.rois:
            self.rtree.selection_set(str(self.rois.index(i.roi)))
        if i.z is not None and self.zs:
            z = round(float(i.z), 2)
            if z in self.zs:
                self._goto(self.zs.index(z))

    def _fill_issues(self):
        self.tree.delete(*self.tree.get_children())
        iss = self._view()[2]
        order = {'ERROR': 0, 'WARN': 1, 'INFO': 2}
        self._rows = sorted(iss, key=lambda i: (order[i.sev], i.roi, i.z if i.z is not None else -1e9))
        remaining = {(i.roi, None if i.z is None else round(float(i.z), 2), i.code) for i in self.iss_w}
        for n, i in enumerate(self._rows):
            key = (i.roi, None if i.z is None else round(float(i.z), 2), i.code)
            st = ''
            if self.fixed and self.mode.get() != 'after':
                st = 'still present' if key in remaining else ('repaired' if i.roi in self.fixed else '')
            self.tree.insert('', 'end', iid=str(n), values=(i.sev, i.roi, '' if i.z is None else f'{i.z:g}', i.code, i.msg, st), tags=(i.sev,))

    def refresh_all(self):
        if not self.orig:
            return
        self._refresh_table(); self._fill_issues()
        self._after_move()

    # ------------------------------------------------------------------ 2D slice view
    def _tf(self):
        (x0, y0), (x1, y1) = self.bounds
        W, H = max(self.cv.winfo_width(), 200), max(self.cv.winfo_height(), 200)
        s = 0.94 * min(W / max(x1 - x0, 1), H / max(y1 - y0, 1))
        ox, oy = (W - s * (x1 - x0)) / 2, (H - s * (y1 - y0)) / 2
        return (lambda p: np.column_stack([(p[:, 0] - x0) * s + ox, (p[:, 1] - y0) * s + oy]).ravel().tolist()), s, ox, oy, x0, y0

    def draw_slice(self):
        cv = self.cv
        cv.delete('all')
        if not self.zs or not self.orig:
            cv.create_text(20, 20, anchor='nw', fill='#777', text='Scan a folder / load a structure set to begin.')
            return
        z = self.zs[self.cur]
        cons, flags, iss = self._view()
        tf, s, ox, oy, x0, y0 = self._tf()
        sel, mode = self.sel_roi(), self.mode.get()
        vis = self.vis()
        if mode == 'compare':
            for n in vis:
                if (n, z) in self.changed:
                    for p, _ in self.cons_o.get(n, {}).get(z, []):
                        c = tf(p[:, :2]); cv.create_line(*c, c[0], c[1], fill=ERR_RED, width=2, dash=(5, 3))
        for n in vis:
            for j, (p, _) in enumerate(cons.get(n, {}).get(z, [])):
                c = tf(p[:, :2])
                codes = flags.get((n, z), {}).get(j)
                if mode == 'compare' and (n, z) in self.changed:
                    cv.create_line(*c, c[0], c[1], fill='#2e7d32', width=3)
                elif codes and mode != 'compare':
                    cv.create_line(*c, c[0], c[1], fill=ERR_RED, width=4)
                    top = p[np.argmin(p[:, 1]), :2]
                    cv.create_text((top[0] - x0) * s + ox, (top[1] - y0) * s + oy - 6, anchor='s', fill=ERR_RED,
                                   font=('TkDefaultFont', 10, 'bold'), text=f'! {n}: {", ".join(sorted(codes))}')
                    if 'SELF_INTERSECT' in codes:
                        m = re.search(r'\[(-?[\d.]+) (-?[\d.]+)\]', explain_validity(Polygon(p[:, :2])))
                        if m:
                            cx, cy = (float(m.group(1)) - x0) * s + ox, (float(m.group(2)) - y0) * s + oy
                            cv.create_oval(cx - 9, cy - 9, cx + 9, cy + 9, outline=ERR_RED, width=3)
                else:
                    cv.create_line(*c, c[0], c[1], fill=self.colors[n], width=3 if n == sel else 2)
        if mode == 'compare' and any((n, z) in self.changed for n in vis):
            cv.create_text(12, 34, anchor='nw', fill='#2e7d32', font=('TkDefaultFont', 10, 'bold'), text='green = repaired contour    red dashed = original')
        ne = sum(1 for i in iss if i.sev == 'ERROR' and i.z is not None and round(float(i.z), 2) == z)
        cv.create_text(12, 8, anchor='nw', font=('TkDefaultFont', 11, 'bold'), fill=ERR_RED if (ne and mode == 'before') else '#222',
                       text=f'z = {z:g} mm   (slice {self.cur + 1}/{len(self.zs)})' + (f'   {ne} ERROR(S) ON THIS SLICE' if ne and mode == 'before' else ''))
        y = max(cv.winfo_height(), 200) - 8
        if not vis:
            cv.create_text(12, 34, anchor='nw', fill='#777', text='No structures ticked - tick [x] in the table to show them.')
        for n in reversed(vis):
            e, w = count_sev(iss, n)
            cv.create_text(12, y, anchor='sw', fill=self.colors[n], font=('TkDefaultFont', 10, 'bold'),
                           text=f'-- {n}' + (f'   [{e} err / {w} warn]' if (e or w) else ''))
            y -= 16

    # ------------------------------------------------------------------ 3D view
    def _reset3d(self):
        self.az, self.el, self.zoom3d = 20.0, 12.0, 1.0; self.draw3d()

    def _zoom3(self, f):
        self.zoom3d = min(max(self.zoom3d * f, 0.3), 6); self.draw3d(quick=True)

    def _p3(self, e):
        self._drag = (e.x, e.y)

    def _m3(self, e):
        if self._drag:
            self.az += (e.x - self._drag[0]) * 0.5
            self.el = min(max(self.el + (e.y - self._drag[1]) * 0.5, -89), 89)
            self._drag = (e.x, e.y)
            self.draw3d(quick=True)

    def _r3(self):
        self._drag = None
        self.draw3d()

    def _cloud(self):
        cons, flags, _ = self._view()
        which = self.roi3d.get() or 'All structures'
        vis = self.vis()
        rois = vis if which == 'All structures' else [r for r in [which] if r in vis]
        key = (self.mode.get(), which, tuple(vis))
        if key not in self.cloud_cache:
            self.cloud_cache[key] = Cloud.build(cons, flags, self.colors, [r for r in rois if r in cons])
        return self.cloud_cache[key]

    def draw3d(self, quick=False):
        if not self.orig or self.nb.index(self.nb.select()) != 1:
            return
        W, H = max(self.cv3.winfo_width(), 200), max(self.cv3.winfo_height(), 200)
        c = self._cloud()
        if not len(c.P):
            self.cv3.delete('all')
            self.cv3.create_text(12, 12, anchor='nw', fill='#777', text='Nothing to show - tick the structure in the table.')
            return
        (lo, hi) = self.bounds
        zlo, zhi = self.zs[0], self.zs[-1]
        center = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (zlo + zhi) / 2])
        radius = float(np.linalg.norm([hi[0] - lo[0], hi[1] - lo[1], zhi - zlo]) / 2)
        cur_z = self.zs[self.cur]
        img, labels = c.render(W, H, self.az, self.el, self.zoom3d, center, radius, cur_z, stride=4 if quick else 1, show_errors=self.show_err3d.get())
        self.photo3d = tk.PhotoImage(data=png_bytes(img))
        self.cv3.delete('all')
        self.cv3.create_image(0, 0, anchor='nw', image=self.photo3d)
        for x, y, t in labels:
            self.cv3.create_text(x + 8, y - 8, anchor='sw', fill=ERR_RED, font=('TkDefaultFont', 10, 'bold'), text='! ' + t)
        self.cv3.create_text(10, 8, anchor='nw', fill='#333', text=f'{self.mode.get()}   current slice z={cur_z:g}   az {self.az:.0f}  el {self.el:.0f}')
        for n, r in enumerate(reversed(self.vis())):
            self.cv3.create_text(10, H - 10 - 16 * n, anchor='sw', fill=self.colors[r], font=('TkDefaultFont', 10, 'bold'), text=f'-- {r}')

    # ------------------------------------------------------------------ export
    def export(self):
        if not self.work or not self.ref:
            return messagebox.showinfo('Export', 'Scan a folder and load a structure set first.')
        keep = [n for n in self.rois if self.exp_vars.get(n)]
        outdir = self.out.get().strip()
        if not keep:
            return messagebox.showwarning('Export', 'Tick at least one structure to export.')
        if not outdir:
            return messagebox.showwarning('Export', 'Choose an output folder.')
        bad = [n for n in keep if any(i.roi == n and i.sev == 'ERROR' for i in self.iss_w)]
        if bad and not messagebox.askyesno('Unrepaired errors', f'These structures still have ERRORS and may fail in Luna:\n  {", ".join(bad)}\n\nExport anyway?'):
            return
        if os.path.isdir(outdir) and os.listdir(outdir) and not messagebox.askyesno('Output folder', f'{outdir}\nalready has files. Add to it?'):
            return
        args = dict(ds_work=self.work, ss_name=self.ss_path, plan_path=self.plan_path(), ref=self.ref, keep=keep, body_roi=self.body_roi.get(),
                    set_external=self.set_ext.get(), match_label=self.match_label.get(), part10=self.part10.get(), outdir=outdir)

        def work():
            self.log(f'\n{"=" * 70}\nEXPORT  {time.strftime("%Y-%m-%d %H:%M:%S")}   source: {os.path.basename(self.ss_path)}\n{"=" * 70}')
            return export_files(log=self.log, **args)

        def done(ok):
            try:
                with open(os.path.join(outdir, 'sgrt_fix_report.txt'), 'w') as f:
                    f.write(self.logbox.get('1.0', 'end'))
            except OSError:
                pass
            if ok:
                self.status.set('EXPORT COMPLETE - all verification checks passed.')
                messagebox.showinfo('Export complete', f'Files written to:\n{outdir}\n\nAll verification checks passed.')
            else:
                self.status.set('Export written but verification FAILED - see Log.')
                messagebox.showwarning('Check the log', 'Files were written, but at least one check failed. See the Log tab.')
        self.bg(work, done, 'Exporting ...')

    def open_out(self):
        d = self.out.get().strip()
        if not os.path.isdir(d):
            return messagebox.showinfo('Output', 'The output folder does not exist yet.')
        import subprocess
        if sys.platform.startswith('win'):
            os.startfile(d)
        elif sys.platform == 'darwin':
            subprocess.Popen(['open', d])
        else:
            subprocess.Popen(['xdg-open', d])


if __name__ == '__main__':
    App().mainloop()
