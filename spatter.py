"""SpatterTrace: examiner-guided bloodstain pattern analysis."""
import hashlib, html, io, json, math, sqlite3
from datetime import datetime, timezone

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage
from streamlit_image_coordinates import streamlit_image_coordinates

DB, ERR = "spattertrace.db", 2.0
STEPS = ["the rounded (entry) end of the stain", "the far end, towards the tail", "one side at the widest part", "the other side"]

# name: (category, observed features, scientific reason)
PATTERNS = {
    "Drip trail": ("Passive", ["Round drops", "Drops in a line or path"], "Gravity-formed drops falling from a moving source leave a sequence along its path."),
    "Pool": ("Passive", ["Large continuous volume", "Smooth, settled edges"], "Blood accumulates where a source stays over a level or non-absorbent area."),
    "Flow": ("Passive", ["Streak running downhill", "Large continuous volume"], "Liquid blood moves under gravity following the slope of the surface."),
    "Swipe": ("Transfer", ["Feathered or fading edge", "Clean surface around the smear"], "A bloodied object moving across a clean surface deposits blood that thins along the motion."),
    "Wipe": ("Transfer", ["Feathered or fading edge", "Earlier stain disturbed, with a remaining outline"], "An object moving through an existing stain removes and redistributes it."),
    "Contact transfer": ("Transfer", ["Recognisable object, hand or shoe shape", "Clean surface around the smear"], "Static contact with a bloodied item can reproduce part of its shape."),
    "Cast-off": ("Projected", ["Elongated stains", "Drops in a line or path", "Stains in an arc or linear series"], "Blood released from a swinging object lands in a linear or curved series."),
    "Impact spatter": ("Projected", ["Many small stains", "Elongated stains", "Stains radiate from one area"], "A force applied to liquid blood breaks it into droplets that travel outwards."),
    "Expirated": ("Projected", ["Many small stains", "Air bubbles or bubble rings", "Diluted or mucus-mixed appearance"], "Blood expelled by breath can mix with air, saliva or mucus."),
}


def classify(seen):
    """Rank patterns by share of their features observed. Needs two matches."""
    ranked = []
    for name, (group, features, why) in PATTERNS.items():
        hits = [f for f in features if f in seen]
        if len(hits) >= 2:
            ranked.append((len(hits) / len(features), len(hits), name, group, hits, why))
    return sorted(ranked, reverse=True)


def stain_geometry(p):
    length, width = math.dist(p[0], p[1]), math.dist(p[2], p[3])
    if length < 8 or width < 3 or width > length * 1.05:
        return None
    angle = lambda w, l: math.degrees(math.asin(min(w / l, 1)))
    d = ERR * math.sqrt(2)
    return {"centre": np.mean(p[:2], axis=0), "dir": (np.array(p[1]) - p[0]) / length,
            "angle": angle(width, length), "low": angle(max(width - d, 1), length + d),
            "high": angle(width + d, max(length - d, 1))}


def reconstruct(stains, px_per_cm):
    """Least-squares convergence of back-projected lines, then heights."""
    use = [s for s in stains if s["angle"] <= 64]
    if len(use) < 2:
        return None
    A, b = np.zeros((2, 2)), np.zeros(2)
    for s in use:
        M = np.eye(2) - np.outer(s["dir"], s["dir"])
        A += M
        b += M @ s["centre"]
    if np.linalg.cond(A) > 100:
        return None  # lines nearly parallel
    point = np.linalg.solve(A, b)
    if any(np.dot(point - s["centre"], s["dir"]) >= 0 for s in use):
        return None  # directions disagree
    rows = []
    for s in use:
        dist = np.linalg.norm(s["centre"] - point) / px_per_cm
        rows.append([dist * math.tan(math.radians(s[k])) for k in ("angle", "low", "high")])
    rows = np.array(rows)
    return {"point": point, "used": use, "heights": rows[:, 0], "height": float(np.median(rows[:, 0])),
            "low": float(rows[:, 1].min()), "high": float(rows[:, 2].max())}


def add_record(data):
    con = sqlite3.connect(DB)
    with con:
        con.execute("CREATE TABLE IF NOT EXISTS log(id INTEGER PRIMARY KEY, entry TEXT, hash TEXT)")
        con.execute("BEGIN IMMEDIATE")
        last = con.execute("SELECT hash FROM log ORDER BY id DESC LIMIT 1").fetchone()
        entry = json.dumps({**data, "time_utc": datetime.now(timezone.utc).isoformat(),
                            "previous": last[0] if last else "0" * 64}, sort_keys=True)
        h = hashlib.sha256(entry.encode()).hexdigest()
        con.execute("INSERT INTO log(entry, hash) VALUES(?,?)", (entry, h))
    con.close()
    return h


def read_log():
    con = sqlite3.connect(DB)
    try:
        rows = con.execute("SELECT id, entry, hash FROM log ORDER BY id").fetchall()
    except sqlite3.OperationalError:
        rows = []
    con.close()
    previous, ok = "0" * 64, True
    for _, entry, h in rows:
        ok &= hashlib.sha256(entry.encode()).hexdigest() == h and json.loads(entry)["previous"] == previous
        previous = h
    return rows, ok


def scene(result, px):
    fig = go.Figure()
    o = result["point"] / px
    top = [o[0], -o[1], result["height"]]
    for i, (s, h) in enumerate(zip(result["used"], result["heights"]), 1):
        c = s["centre"] / px
        fig.add_trace(go.Scatter3d(x=[c[0], o[0]], y=[-c[1], -o[1]], z=[0, h], mode="lines+markers",
                                   line={"color": "#c1121f", "width": 6}, marker={"size": 4}, name=f"Stain {i}"))
    fig.add_trace(go.Scatter3d(x=[top[0]] * 2, y=[top[1]] * 2, z=[result["low"], result["high"]], mode="lines",
                               line={"color": "#ffd60a", "width": 14}, name="Height range"))
    fig.add_trace(go.Scatter3d(x=[top[0]], y=[top[1]], z=[top[2]], mode="markers",
                               marker={"size": 8, "color": "#ffd60a"}, name="Estimated origin"))
    fig.update_layout(scene={"aspectmode": "data", "zaxis_title": "Height (cm)"}, margin={"l": 0, "r": 0, "t": 0, "b": 0}, height=520)
    return fig


def main():
    st.set_page_config(page_title="SpatterTrace", page_icon="🩸", layout="wide")
    st.markdown("""<style>
    .tape{background:repeating-linear-gradient(45deg,#ffd60a 0 22px,#111 22px 44px);height:16px}
    .hero{background:linear-gradient(120deg,#14080a,#4a0d14);padding:28px 32px;color:#fff}
    .hero h1{font-family:Georgia,serif;font-size:3rem;margin:0;color:#fff}
    .stTabs [data-baseweb=tab]{font-weight:700}
    </style><div class=tape></div><div class=hero><h1>SpatterTrace</h1>
    Read the stain. Show the reasoning. Protect the record.</div><div class=tape></div>""", unsafe_allow_html=True)

    a, b = st.columns(2)
    case, examiner = a.text_input("Case ID"), b.text_input("Examiner")
    upload = st.file_uploader("Photo of stains on a flat floor, taken from directly above with a ruler", ["jpg", "jpeg", "png"])
    pattern_tab, origin_tab, report_tab, log_tab = st.tabs(["Pattern type", "Trajectory and 3D", "Opinion and report", "Evidence log"])

    with log_tab:
        rows, ok = read_log()
        if rows:
            (st.success if ok else st.error)("Chain consistent." if ok else "Log has been altered.")
            st.write("Latest seal (note it down to detect a rewritten log)")
            st.code(rows[-1][2])
            for rid, entry, _ in rows:
                with st.expander(f"Record {rid}"):
                    st.json(entry)
        else:
            st.info("Save a report to start the log.")
    if not upload:
        st.info("Upload a photo to begin.")
        return

    raw = upload.getvalue()
    file_hash = hashlib.sha256(raw).hexdigest()
    if st.session_state.get("file") != file_hash:
        st.session_state.update(file=file_hash, points=[], last=None)
    points = st.session_state.points
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    img.thumbnail((800, 1200))

    with pattern_tab:
        rgb = np.array(img, dtype=float)
        r, g, bl = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        labels, n = ndimage.label((r > 50) & (r > 1.4 * g) & (r > 1.4 * bl))
        count = int((np.bincount(labels.ravel())[1:] > 15).sum()) if n else 0
        left, right = st.columns(2)
        left.image(img)
        left.metric("Red regions detected (screening only)", count)
        features = sorted({f for _, fs, _ in PATTERNS.values() for f in fs})
        seen = right.multiselect("What do you observe?", features, key="seen" + file_hash)
        ranked = classify(seen)
        if not ranked:
            verdict = None
            right.warning("Indeterminate. Select at least two features that fit one pattern.")
        else:
            tied = [x for x in ranked if x[:2] == ranked[0][:2]]
            verdict = None if len(tied) > 1 else ranked[0]
            if verdict is None:
                right.warning("Indeterminate between: " + ", ".join(x[2] for x in tied))
            else:
                right.subheader(f"{verdict[3]}: {verdict[2]}")
                right.write(f"**Observed:** {', '.join(verdict[4])}. **Reason:** {verdict[5]}")
                if ranked[1:]:
                    right.caption("Also consider: " + ", ".join(x[2] for x in ranked[1:3]))

    with origin_tab:
        st.write("For spatter only. First click two ruler points, then four points per stain (at least two stains, ideally five or more).")
        ruler = st.number_input("Distance between ruler points (cm)", 0.5, 200.0, 10.0)
        k = len(points)
        st.subheader("Click " + (f"ruler point {k + 1}" if k < 2 else f"stain {(k - 2) // 4 + 1}: {STEPS[(k - 2) % 4]}"))
        shown = img.copy()
        d = ImageDraw.Draw(shown)
        for i, (x, y) in enumerate(points):
            d.ellipse((x - 3, y - 3, x + 3, y + 3), outline="#00e5ff" if i < 2 else "#ffd60a", width=2)
        click = streamlit_image_coordinates(shown, key=file_hash)
        if click and click != st.session_state.last:
            st.session_state.last = click
            f = shown.width / click.get("width", shown.width)
            points.append((click["x"] * f, click["y"] * f))
            st.rerun()
        u, c = st.columns(2)
        if u.button("Undo last point") and points:
            points.pop()
            st.rerun()
        if c.button("Clear all points"):
            points.clear()
            st.rerun()

        px = math.dist(points[0], points[1]) / ruler if k >= 2 else 0
        stains = []
        for i in range(2, k - 3, 4):
            s = stain_geometry(points[i:i + 4])
            number = (i - 2) // 4 + 1
            if s is None:
                st.warning(f"Stain {number} is not measurable. Width must not exceed length.")
                continue
            stains.append(s)
            st.write(f"Stain {number}: impact angle **{s['angle']:.0f}°** (range {s['low']:.0f} to {s['high']:.0f}°), from sin⁻¹(width ÷ length)."
                     + (" Too round for origin estimate, excluded." if s["angle"] > 64 else ""))
        result = reconstruct(stains, px) if px > 0 else None
        if result:
            st.metric("Estimated height of origin", f"{result['height']:.1f} cm", f"marking range {result['low']:.1f} to {result['high']:.1f} cm", delta_color="off")
            st.plotly_chart(scene(result, px))
            st.caption("Straight-line method: ignores gravity and drag, so height is often overestimated.")
        elif len(stains) >= 2:
            st.warning("No reliable convergence. Check travel directions and choose elongated stains that are not parallel.")

    with report_tab:
        if verdict:
            text = (f"It is opined that the observed features are consistent with a {verdict[2].lower()} pattern "
                    f"({verdict[3].lower()} category), based on: {', '.join(verdict[4]).lower()}. {verdict[5]}")
        else:
            text = "It is opined that the pattern type is indeterminate from the features recorded."
        if result:
            text += (f" From {len(result['used'])} stains, the estimated height of origin is about {result['height']:.0f} cm "
                     f"(marking range {result['low']:.0f} to {result['high']:.0f} cm) by the straight-line method, which tends to overestimate.")
        text += " This opinion does not by itself establish how the event occurred or who was involved."
        st.info(text)

        known = st.number_input("Validation: true source height in cm (0 if unknown)", 0.0)
        error = result["height"] - known if result and known > 0 else None
        if error is not None:
            st.metric("Error against known height", f"{error:+.1f} cm", f"{error / known * 100:+.1f}%", delta_color="off")
        agreed = st.checkbox("I have reviewed this opinion and its reasons")
        if st.button("Save and prepare report", disabled=not (agreed and case and examiner)):
            data = {"case": case, "examiner": examiner, "photo_sha256": file_hash, "features": seen,
                    "points": points, "ruler_cm": ruler, "opinion": text,
                    "validation_error_cm": None if error is None else round(error, 2)}
            data["seal"] = add_record(data)
            body = "".join(f"<h3>{key}</h3><p>{html.escape(str(val))}</p>" for key, val in data.items())
            st.session_state.report = (file_hash, f"<meta charset=utf-8><h1>SpatterTrace report</h1>{body}")
        saved = st.session_state.get("report")
        if saved and saved[0] == file_hash:
            st.download_button("Download report", saved[1], "spatter_report.html", "text/html")


if __name__ == "__main__":
    main()
