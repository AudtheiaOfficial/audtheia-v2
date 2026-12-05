/* Audtheia local interface behavior.

   This script binds the static shell to the local backend. It reads the
   record through the /api endpoints, renders each panel, keeps the live views
   current on a gentle poll, and wires the two actions the backend supports
   today: pausing or resuming a longitudinal pass, and asking for a report.

   Everything runs against the same local origin that served the page, so there
   is no outside request at any point. Interactive features that would change
   stored data (editing memory, adding models or skills, running training) need
   backend write paths that are added in a later step; where the interface
   offers them, it says clearly that they are not active yet, rather than
   pretending to act.

   Structure:
     1. Constants and small helpers
     2. Preferences (theme, display timezone, last panel) held in the browser
     3. Connection status
     4. Router: primary panels and the Brain sub-panels
     5. Rendering helpers (badges, tables, simple charts, a coordinate plot)
     6. One loader per panel
     7. Startup
*/

(function () {
  "use strict";

  // ----------------------------------------------------------------------
  // 1. Constants and small helpers
  // ----------------------------------------------------------------------

  var API = "/api";

  // The "All" page size: large enough to return every match at Audtheia's scale
  // while staying within the endpoint's accepted limit.
  var PAGE_ALL = 100000;

  // How often the active live view re-reads the record. The backend keeps
  // detection event-driven; this only controls how quickly the screen catches
  // up, and a manual refresh is always available.
  var POLL_INTERVAL_MS = 10000;
  var HEALTH_INTERVAL_MS = 15000;

  // Keys under which the browser remembers a user's display choices.
  var STORE = {
    theme: "audtheia.theme",
    lastDark: "audtheia.theme.lastDark",
    lastLight: "audtheia.theme.lastLight",
    panel: "audtheia.panel",
    subpanel: "audtheia.subpanel",
    settingsGroup: "audtheia.settingsGroup",
    timezone: "audtheia.timezone",
    station: "audtheia.station",
    stationDetections: "audtheia.station.detections",
    stationAudio: "audtheia.station.audio",
    gpsView: "audtheia.gpsView"
  };

  // The theme names the stylesheet defines, and which mode each one is, so the
  // top-bar control can flip between a dark and a light choice.
  var THEMES = {
    ocean: { label: "Ocean", mode: "dark" },
    forest: { label: "Forest", mode: "light" },
    "cloud-dancer": { label: "Cloud Dancer", mode: "light" },
    cyberpunk: { label: "Cyberpunk", mode: "dark" },
    retro: { label: "Retro-Futurism", mode: "dark" },
    glass: { label: "Glassmorphism", mode: "dark" },
    neumorph: { label: "Neumorphism", mode: "light" }
  };
  var DEFAULT_THEME = "ocean";

  function $(sel, root) { return (root || document).querySelector(sel); }
  function $all(sel, root) { return Array.prototype.slice.call((root || document).querySelectorAll(sel)); }

  function store(key, value) {
    try {
      if (value === undefined) { return window.localStorage.getItem(key); }
      window.localStorage.setItem(key, value);
    } catch (e) { return null; }
  }

  // Build a DOM element from a tag, a set of properties, and children.
  function el(tag, props, children) {
    var node = document.createElement(tag);
    if (props) {
      Object.keys(props).forEach(function (k) {
        if (k === "class") { node.className = props[k]; }
        else if (k === "text") { node.textContent = props[k]; }
        else if (k === "html") { node.innerHTML = props[k]; }
        else if (k.indexOf("data-") === 0 || k.indexOf("aria-") === 0) { node.setAttribute(k, props[k]); }
        else if (k === "onclick") { node.addEventListener("click", props[k]); }
        else { node[k] = props[k]; }
      });
    }
    (children || []).forEach(function (c) {
      if (c === null || c === undefined) { return; }
      node.appendChild(typeof c === "string" ? document.createTextNode(c) : c);
    });
    return node;
  }

  function clear(node) { while (node && node.firstChild) { node.removeChild(node.firstChild); } }

  function region(name) { return $('[data-region="' + name + '"]'); }

  function setState(node, kind, message) {
    if (!node) { return; }
    clear(node);
    node.appendChild(el("p", { class: kind, text: message }));
  }

  // Read one endpoint as JSON. Throws on a non-success response so callers can
  // show a clear message instead of rendering half a view.
  // Surface the backend's own message on failure (FastAPI returns it under
  // "detail"), so a person sees why a request was refused, not just its status.
  // The thrown error carries the HTTP status, so a caller can tell an
  // out-of-date screen (409) from a real failure.
  function apiError(r) {
    function fail(message) {
      var err = new Error(message);
      err.status = r.status;
      throw err;
    }
    return r.json().then(
      function (data) { fail(data && data.detail ? data.detail : "request failed (" + r.status + ")"); },
      function () { fail("request failed (" + r.status + ")"); }
    );
  }

  function apiGet(path) {
    return fetch(API + path, { headers: { "Accept": "application/json" } }).then(function (r) {
      if (!r.ok) { return apiError(r); }
      return r.json();
    });
  }

  function apiSend(path, method, body) {
    var opts = { method: method, headers: { "Accept": "application/json" } };
    if (body !== undefined) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body);
    }
    return fetch(API + path, opts).then(function (r) {
      if (!r.ok) { return apiError(r); }
      return r.json();
    });
  }

  function query(params) {
    var parts = [];
    Object.keys(params).forEach(function (k) {
      var v = params[k];
      if (v !== undefined && v !== null && v !== "") {
        parts.push(encodeURIComponent(k) + "=" + encodeURIComponent(v));
      }
    });
    return parts.length ? "?" + parts.join("&") : "";
  }

  // ----------------------------------------------------------------------
  // 2. Formatting
  // ----------------------------------------------------------------------

  function displayTimezone() {
    return store(STORE.timezone) || state.serverTimezone || Intl.DateTimeFormat().resolvedOptions().timeZone;
  }

  // Timestamps are stored in UTC; localize only for display, per the record's
  // time rule.
  function fmtTime(iso) {
    if (!iso) { return "not recorded"; }
    var d = new Date(iso);
    if (isNaN(d.getTime())) { return String(iso); }
    try {
      return new Intl.DateTimeFormat(undefined, {
        dateStyle: "medium", timeStyle: "short", timeZone: displayTimezone()
      }).format(d);
    } catch (e) {
      return d.toISOString();
    }
  }

  function fmtNum(v, digits) {
    if (v === null || v === undefined || v === "") { return "-"; }
    var n = Number(v);
    if (isNaN(n)) { return String(v); }
    return digits ? n.toFixed(digits) : String(Math.round(n));
  }

  function fmtPct(fraction) {
    if (fraction === null || fraction === undefined) { return "-"; }
    return (Number(fraction) * 100).toFixed(1) + "%";
  }

  function fmtConfidence(v) {
    if (v === null || v === undefined) { return "-"; }
    return (Number(v) * 100).toFixed(0) + "%";
  }

  function taxonName(det) {
    return det.common_name || det.scientific_name || det.gbif_usage_key || "unresolved taxon";
  }

  // One identity per species. The server resolves every label through the same
  // rules the Train tab uses and sends the result with the detection; the label as
  // written stays on the record and is shown beside the identity as provenance.
  function identityName(det) {
    var id = det && det.identity;
    return (id && id.display) || taxonName(det || {});
  }

  function identityNote(det) {
    var id = det && det.identity;
    var raw = taxonName(det || {});
    if (!id) { return ""; }
    if (id.unresolved) { return "label " + raw + " is not matched to the taxonomic backbone"; }
    if (id.kept) { return "label " + raw + " is kept as its own taxon by your decision"; }
    if (raw && raw !== id.display && raw.toLowerCase() !== String(id.scientific_name || "").toLowerCase()) {
      return "model label: " + raw;
    }
    return "";
  }

  // Whether any of an event's labels could not be matched to the backbone, for a
  // short badge on the card; the full explanation is in the event's detail view.
  function hasUnresolved(dets) {
    return (dets || []).some(function (d) { return d.identity && d.identity.unresolved; });
  }

  // The verification badge for a card: a few words naming the gate. The full
  // sentence, with versions, frames and floors, is in the event's detail view. A pure
  // sound event can only pass an acoustic confidence gate; an event with frames is
  // checked by a second model; an event no model checked is said to be unchecked.
  function verificationBadge(view, v) {
    var state = view ? view.state : (v ? (v.verified ? "verified" : "not_verified") : "pending");
    if (state === "verified") { return badge("verified", "ok"); }
    if (state === "cleared") { return badge("cleared by confidence gate", "ok"); }
    if (state === "not_cleared") { return badge("below confidence gate", "muted"); }
    if (state === "not_run") { return badge("not checked by a second model", "muted"); }
    if (state === "pending") { return badge(view && view.gate === "acoustic_confidence_gate" ? "not yet checked" : "verification not run", "muted"); }
    return badge("not verified", "muted");
  }

  // ----------------------------------------------------------------------
  // 3. Reusable render pieces
  // ----------------------------------------------------------------------

  function badge(text, kind) {
    return el("span", { class: "badge badge-" + (kind || "neutral"), text: text });
  }

  // Every value shown carries its origin and status where the record has them,
  // so measured and inferred data stay visibly distinct.
  function provenanceBadges(source, status) {
    var out = [];
    if (source) { out.push(badge(source, "source")); }
    if (status) { out.push(badge(status, "status")); }
    return out;
  }

  function metricCard(label, value) {
    return el("div", { class: "metric-card" }, [
      el("div", { class: "metric-label", text: label }),
      el("div", { class: "metric-value", text: value })
    ]);
  }

  function metricRow(cards) {
    return el("div", { class: "metric-row" }, cards);
  }

  // A note for a control that is intentionally not active until a later
  // backend step. It is shown, not hidden, and it never looks operational.
  function deferredNote(text) {
    return el("div", { class: "deferred" }, [
      el("span", { class: "deferred-tag", text: "Not active yet" }),
      el("span", { class: "deferred-text", text: text })
    ]);
  }

  function svgEl(name, attrs) {
    var node = document.createElementNS("http://www.w3.org/2000/svg", name);
    Object.keys(attrs || {}).forEach(function (k) { node.setAttribute(k, attrs[k]); });
    return node;
  }

  var _chartSeq = 0;

  // A simple horizontal bar chart drawn as inline SVG, themed through the CSS
  // variables so it matches every palette. Values is an array of {label,value}.
  //
  // Taxon labels are long and of unpredictable length: a scientific name joined
  // to a common name ("Haemorhous mexicanus_House Finch") is routinely wider than
  // the gutter. SVG text does not wrap and does not clip on its own, so an
  // untreated label runs underneath its own bar and the chart becomes unreadable
  // exactly where the record is richest.
  //
  // Two mechanisms, deliberately overlapping. The label is truncated to a
  // character budget so the reader sees an ellipsis and knows the name continues,
  // and the whole gutter is additionally clipped so that a name whose glyphs are
  // wider than the estimate still cannot reach the bars. The estimate alone would
  // be a guess about font metrics; the clip makes the guarantee structural. The
  // full, untruncated name is always available through a <title>, which is also
  // what a screen reader announces.
  function barChart(values, opts) {
    opts = opts || {};
    var width = 640, rowH = 30, pad = 8;
    // Widened from 170 so ordinary binomials fit outright, with a gap held back
    // so a truncated label never sits flush against the bar it labels.
    var labelW = 210, labelGap = 14;
    var textMax = labelW - labelGap;
    // 13px in the sans stack, from .chart-label. Averaged across mixed-case
    // Latin, which is what a scientific name is; deliberately generous, since
    // over-truncating costs a few characters and under-truncating is caught by
    // the clip below.
    var avgGlyph = 6.8;
    var charBudget = Math.max(4, Math.floor(textMax / avgGlyph));

    var max = values.reduce(function (m, d) { return Math.max(m, Number(d.value) || 0); }, 0) || 1;
    var height = pad * 2 + values.length * rowH;
    var svg = svgEl("svg", {
      viewBox: "0 0 " + width + " " + height, width: "100%", height: height,
      role: "img", "aria-label": opts.title || "bar chart", class: "chart"
    });

    var clipId = "chart-label-clip-" + (++_chartSeq);
    var defs = svgEl("defs", {});
    var clip = svgEl("clipPath", { id: clipId });
    clip.appendChild(svgEl("rect", { x: 0, y: 0, width: textMax, height: height }));
    defs.appendChild(clip);
    svg.appendChild(defs);

    values.forEach(function (d, i) {
      var y = pad + i * rowH;
      var barMax = width - labelW - 60;
      var w = Math.max(2, Math.round((Number(d.value) || 0) / max * barMax));

      var full = String(d.label == null ? "" : d.label);
      var shown = full.length > charBudget ? full.slice(0, charBudget - 1) + "…" : full;
      var label = svgEl("text", {
        x: 0, y: y + 19, class: "chart-label", "clip-path": "url(#" + clipId + ")"
      });
      label.appendChild(document.createTextNode(shown));
      // Present whether or not the label was shortened, so hovering any bar
      // always confirms the taxon rather than only sometimes.
      var title = svgEl("title", {});
      title.appendChild(document.createTextNode(full));
      label.appendChild(title);
      svg.appendChild(label);

      svg.appendChild(svgEl("rect", { x: labelW, y: y + 6, width: w, height: rowH - 14, rx: 4, class: "chart-bar" }));
      var val = svgEl("text", { x: labelW + w + 8, y: y + 19, class: "chart-value" });
      val.appendChild(document.createTextNode(String(d.value)));
      svg.appendChild(val);
    });
    return svg;
  }

  var _plotSeq = 0;

  // A coordinate plot drawn as inline SVG with no map tiles, so it works fully
  // offline. It renders an equirectangular (Plate Carree) plane: longitude on x,
  // latitude on y, both linear, the same projection a world wall map uses. A
  // bundled, generic land outline sits behind a labelled degree grid for
  // orientation, and the real markers go on top. Everything is either a real
  // value or generic reference geography; nothing per observation is invented,
  // and there is no imagery, depth, or boundary data.
  //   points: array of { lat, lon, label, kind, status }
  //   opts:   { view: {minLon, maxLon, minLat, maxLat}, world: {polygons:[...]} | null }
  function coordinatePlot(points, opts) {
    opts = opts || {};
    var view = opts.view || boundsOf(points);
    var maxW = 660, maxH = 420, pad = 40;
    var lonSpan = (view.maxLon - view.minLon) || 0.001;
    var latSpan = (view.maxLat - view.minLat) || 0.001;
    var innerW = maxW - pad * 2, innerH = maxH - pad * 2;
    // Preserve the geographic aspect ratio so continents are not stretched: one
    // degree of longitude and one of latitude get the same number of pixels.
    var ppd = Math.min(innerW / lonSpan, innerH / latSpan);
    var plotW = lonSpan * ppd, plotH = latSpan * ppd;
    var ox = pad + (innerW - plotW) / 2, oy = pad + (innerH - plotH) / 2;

    function px(lon) { return ox + (lon - view.minLon) * ppd; }
    function py(lat) { return oy + (view.maxLat - lat) * ppd; }

    var svg = svgEl("svg", {
      viewBox: "0 0 " + maxW + " " + maxH, width: "100%", height: maxH,
      role: "img", "aria-label": "detection and station locations on a world grid", class: "chart map-plot"
    });

    var clipId = "mapclip" + (++_plotSeq);
    var defs = svgEl("defs", {});
    var clip = svgEl("clipPath", { id: clipId });
    clip.appendChild(svgEl("rect", { x: ox, y: oy, width: plotW, height: plotH }));
    defs.appendChild(clip);
    svg.appendChild(defs);

    // Ocean background.
    svg.appendChild(svgEl("rect", { x: ox, y: oy, width: plotW, height: plotH, class: "map-ocean" }));

    // Generic land outline, clipped to the plot rectangle.
    if (opts.world && opts.world.polygons) {
      var landG = svgEl("g", { "clip-path": "url(#" + clipId + ")" });
      opts.world.polygons.forEach(function (poly) {
        var d = "";
        for (var i = 0; i < poly.length; i++) {
          d += (i === 0 ? "M " : " L ") + px(poly[i][0]).toFixed(1) + " " + py(poly[i][1]).toFixed(1);
        }
        d += " Z";
        landG.appendChild(svgEl("path", { d: d, class: "map-land" }));
      });
      svg.appendChild(landG);
    }

    // Degree grid with edge labels.
    svg.appendChild(graticule(view, px, py, ox, oy, plotW, plotH, clipId));

    // Frame.
    svg.appendChild(svgEl("rect", { x: ox, y: oy, width: plotW, height: plotH, class: "map-frame", fill: "none" }));

    // Markers, clipped so nothing spills past the frame. Detections first, then
    // stations on top, so a station marker is never lost behind a cluster of dots.
    // Names are shown in an on-demand callout (hover, keyboard focus, or click to
    // pin) instead of a permanently drawn label, so labels never overlap when two
    // sites sit close together.
    var pts = svgEl("g", { "clip-path": "url(#" + clipId + ")" });

    // One shared, styled callout drawn on top and OUTSIDE the clip, so it renders
    // in full even next to an edge. It carries the same name and position the old
    // always-drawn label and the browser's default tooltip showed, in the panel's
    // own styling rather than the browser's box.
    var callout = svgEl("g", { class: "map-callout", "aria-hidden": "true" });
    callout.setAttribute("display", "none");
    var calloutBox = svgEl("rect", { class: "map-callout-box", rx: 4, x: 0, y: 0, width: 10, height: 10 });
    var calloutName = svgEl("text", { class: "map-callout-name", x: 0, y: 0 });
    var calloutMeta = svgEl("text", { class: "map-callout-meta", x: 0, y: 0 });
    callout.appendChild(calloutBox);
    callout.appendChild(calloutName);
    callout.appendChild(calloutMeta);

    var pinned = null;  // the marker element whose callout a click has pinned

    function placeCallout(p, ax, ay) {
      calloutName.textContent = p.label || "(unnamed)";
      calloutMeta.textContent = pointKind(p) + "  " + p.lat.toFixed(5) + ", " + p.lon.toFixed(5);
      callout.removeAttribute("display");  // make visible before measuring text
      var padX = 8, padY = 6, gap = 4, nameH = 13, metaH = 11;
      var boxW = Math.max(calloutName.getComputedTextLength(), calloutMeta.getComputedTextLength()) + padX * 2;
      var boxH = padY * 2 + nameH + gap + metaH;
      // Prefer above-and-right of the marker; flip or drop below to stay in frame.
      var bx = ax + 10, by = ay - boxH - 8;
      if (bx + boxW > ox + plotW) { bx = ax - boxW - 10; }
      if (bx < ox) { bx = ox + 2; }
      if (bx + boxW > ox + plotW) { bx = ox + plotW - boxW - 2; }
      if (by < oy) { by = ay + 12; }
      if (by + boxH > oy + plotH) { by = oy + plotH - boxH - 2; }
      calloutBox.setAttribute("x", bx.toFixed(1));
      calloutBox.setAttribute("y", by.toFixed(1));
      calloutBox.setAttribute("width", boxW.toFixed(1));
      calloutBox.setAttribute("height", boxH.toFixed(1));
      calloutName.setAttribute("x", (bx + padX).toFixed(1));
      calloutName.setAttribute("y", (by + padY + nameH - 2).toFixed(1));
      calloutMeta.setAttribute("x", (bx + padX).toFixed(1));
      calloutMeta.setAttribute("y", (by + padY + nameH + gap + metaH - 2).toFixed(1));
    }

    function hideCallout() { callout.setAttribute("display", "none"); }

    function wireMarker(mk, p, ax, ay) {
      mk.setAttribute("tabindex", "0");
      mk.setAttribute("role", "button");
      mk.setAttribute("aria-label",
        (p.label || "unnamed") + ", " + pointKind(p) + ", " + p.lat.toFixed(5) + ", " + p.lon.toFixed(5));
      mk.style.cursor = "pointer";
      mk.addEventListener("mouseenter", function () { if (!pinned) { placeCallout(p, ax, ay); } });
      mk.addEventListener("mouseleave", function () { if (!pinned) { hideCallout(); } });
      mk.addEventListener("focus", function () { if (!pinned) { placeCallout(p, ax, ay); } });
      mk.addEventListener("blur", function () { if (!pinned) { hideCallout(); } });
      mk.addEventListener("click", function (e) {
        e.stopPropagation();
        if (pinned === mk) { pinned = null; hideCallout(); }
        else { pinned = mk; placeCallout(p, ax, ay); }
      });
    }

    points.forEach(function (p) {
      if (p.kind === "station") { return; }
      var cls = "map-point" + (p.status === "station_configured" ? " is-configured" : "");
      var ax = px(p.lon), ay = py(p.lat);
      var c = svgEl("circle", { cx: ax.toFixed(1), cy: ay.toFixed(1), r: 5, class: cls });
      wireMarker(c, p, ax, ay);
      pts.appendChild(c);
    });
    points.forEach(function (p) {
      if (p.kind !== "station") { return; }
      var x = px(p.lon), y = py(p.lat), s = 7;
      var d = "M " + x + " " + (y - s) + " L " + (x + s) + " " + y + " L " + x + " " + (y + s) + " L " + (x - s) + " " + y + " Z";
      var mk = svgEl("path", { d: d, class: "map-station" });
      wireMarker(mk, p, x, y);
      pts.appendChild(mk);
    });
    svg.appendChild(pts);
    svg.appendChild(callout);
    // A click on empty map space dismisses a pinned callout.
    svg.addEventListener("click", function () { pinned = null; hideCallout(); });

    return el("div", { class: "map-wrap" }, [svg, coordinateLegend(points)]);
  }

  function boundsOf(points) {
    if (!points.length) { return { minLon: -180, maxLon: 180, minLat: -90, maxLat: 90 }; }
    var lons = points.map(function (p) { return p.lon; });
    var lats = points.map(function (p) { return p.lat; });
    return {
      minLon: Math.min.apply(null, lons), maxLon: Math.max.apply(null, lons),
      minLat: Math.min.apply(null, lats), maxLat: Math.max.apply(null, lats)
    };
  }

  // The view window for the plot. "world" is the whole globe; "fit" frames the
  // data with enough padding that even a single tight site still shows the
  // coastline around it rather than one lonely dot in empty space.
  function gpsViewWindow(points, mode) {
    if (mode === "world" || !points.length) { return { minLon: -180, maxLon: 180, minLat: -90, maxLat: 90 }; }
    var b = boundsOf(points);
    var padLon = Math.max((b.maxLon - b.minLon) * 0.6, 1.6);
    var padLat = Math.max((b.maxLat - b.minLat) * 0.6, 1.6);
    return {
      minLon: Math.max(-180, b.minLon - padLon), maxLon: Math.min(180, b.maxLon + padLon),
      minLat: Math.max(-90, b.minLat - padLat), maxLat: Math.min(90, b.maxLat + padLat)
    };
  }

  function niceDegStep(span) {
    var steps = [0.25, 0.5, 1, 2, 5, 10, 15, 30, 45];
    for (var i = 0; i < steps.length; i++) { if (span / steps[i] <= 8) { return steps[i]; } }
    return 45;
  }

  function fmtDeg(v, pos, neg, dec) {
    if (Math.abs(v) < 1e-9) { return "0°"; }
    return Math.abs(v).toFixed(dec) + "°" + (v > 0 ? pos : neg);
  }

  // Meridians and parallels at a readable interval for the current span, drawn
  // clipped to the plot with degree labels down the left edge and along the
  // bottom.
  function graticule(view, px, py, ox, oy, plotW, plotH, clipId) {
    var g = svgEl("g", {});
    var lines = svgEl("g", { "clip-path": "url(#" + clipId + ")", class: "map-graticule" });
    var lonStep = niceDegStep(view.maxLon - view.minLon);
    var latStep = niceDegStep(view.maxLat - view.minLat);
    var lonDec = lonStep < 1 ? 2 : (lonStep < 5 ? 1 : 0);
    var latDec = latStep < 1 ? 2 : (latStep < 5 ? 1 : 0);

    var lon = Math.ceil(view.minLon / lonStep) * lonStep;
    for (; lon <= view.maxLon + 1e-9; lon += lonStep) {
      var x = px(lon);
      lines.appendChild(svgEl("line", { x1: x, y1: oy, x2: x, y2: oy + plotH }));
      var xlbl = svgEl("text", { x: x, y: oy + plotH + 13, class: "map-graticule-label", "text-anchor": "middle" });
      xlbl.appendChild(document.createTextNode(fmtDeg(lon, "E", "W", lonDec)));
      g.appendChild(xlbl);
    }
    var lat = Math.ceil(view.minLat / latStep) * latStep;
    for (; lat <= view.maxLat + 1e-9; lat += latStep) {
      var y = py(lat);
      lines.appendChild(svgEl("line", { x1: ox, y1: y, x2: ox + plotW, y2: y }));
      var ylbl = svgEl("text", { x: ox - 6, y: y + 3, class: "map-graticule-label", "text-anchor": "end" });
      ylbl.appendChild(document.createTextNode(fmtDeg(lat, "N", "S", latDec)));
      g.appendChild(ylbl);
    }
    g.insertBefore(lines, g.firstChild);
    return g;
  }

  // The human-readable kind of a plotted point, shared by the map callout text
  // and each marker's accessible label. "station position" is a station's own
  // configured coordinates; "entered position" is a detection whose location came
  // from those configured coordinates rather than a live fix; "measured fix" is a
  // live satellite reading.
  function pointKind(p) {
    return p.kind === "station"
      ? "Station position"
      : (p.status === "station_configured" ? "Entered position" : "Measured fix");
  }

  // A legend that names only the point kinds actually on the plot, so a reader
  // sees exactly what each marker means and, for a detection, whether its
  // position was a measured satellite fix or a position entered for the station.
  function coordinateLegend(points) {
    var present = { measured: false, configured: false, station: false };
    points.forEach(function (p) {
      if (p.kind === "station") { present.station = true; }
      else if (p.status === "station_configured") { present.configured = true; }
      else { present.measured = true; }
    });
    var items = [];
    if (present.measured) { items.push(legendItem("dot", "map-point", "Measured GPS fix")); }
    if (present.configured) { items.push(legendItem("dot", "map-point is-configured", "Entered position (no live fix)")); }
    if (present.station) { items.push(legendItem("diamond", "map-station", "Station (configured coordinates)")); }
    return el("div", { class: "map-legend" }, items);
  }

  function legendItem(shape, cls, label) {
    var sw = svgEl("svg", { width: 16, height: 16, viewBox: "0 0 16 16", class: "map-legend-swatch", "aria-hidden": "true" });
    if (shape === "diamond") { sw.appendChild(svgEl("path", { d: "M 8 2 L 14 8 L 8 14 L 2 8 Z", class: cls })); }
    else { sw.appendChild(svgEl("circle", { cx: 8, cy: 8, r: 5, class: cls })); }
    return el("span", { class: "map-legend-item" }, [sw, el("span", { text: label })]);
  }

  function filterBar(onChange, opts) {
    opts = opts || {};
    // A panel that owns a list context keeps its own station choice, so
    // Detections and Audio can show different stations at the same time. Every
    // other panel shares the one app-wide choice, exactly as before.
    var scope = (opts.ctx && opts.ctx.stationStoreKey) ? opts.ctx : null;
    function chosenStation() { return scope ? scope.stationId : state.stationId; }
    function chooseStation(value) {
      if (scope) { scope.stationId = value; store(scope.stationStoreKey, value); }
      else { state.stationId = value; store(STORE.station, value); }
    }

    var bar = el("div", { class: "filter-bar" });
    var select = el("select", { class: "filter-station", "aria-label": "Station" });
    select.appendChild(el("option", { value: "", text: "All stations" }));
    (state.stations || []).forEach(function (s) {
      var o = el("option", { value: s.id, text: s.station_name || s.id });
      if (s.id === chosenStation()) { o.selected = true; }
      select.appendChild(o);
    });
    select.addEventListener("change", function () {
      chooseStation(select.value);
      onChange();
    });
    bar.appendChild(el("label", { class: "filter-field" }, [el("span", { text: "Station" }), select]));

    // An optional species dropdown, sitting beside the station one. Its options
    // are filled in by the detections loader from the species actually present,
    // so the same control adapts to whatever a deployment has recorded.
    if (opts.species) {
      var spCtx = opts.ctx;
      var sp = el("select", { class: "filter-species", "aria-label": "Species" });
      sp.appendChild(el("option", { value: "", text: "All species" }));
      sp.addEventListener("change", function () {
        spCtx.speciesFilter = sp.value;
        onChange();
      });
      bar.appendChild(el("label", { class: "filter-field" }, [el("span", { text: "Species" }), sp]));
      // The model that made each call, filled from the versions actually stored
      // on the loaded record, with "not recorded" for events stored without one.
      var ms = el("select", { class: "filter-model", "aria-label": "Model" });
      ms.appendChild(el("option", { value: "", text: "All models" }));
      ms.addEventListener("change", function () {
        spCtx.modelFilter = ms.value;
        onChange();
      });
      spCtx.modelSelect = ms;
      bar.appendChild(el("label", { class: "filter-field" }, [el("span", { text: "Model" }), ms]));
    }

    var refresh = el("button", { type: "button", class: "btn", "aria-label": "Refresh" }, [
      el("span", { class: "nav-icon", "aria-hidden": "true", html: iconRefresh() }),
      el("span", { text: "Refresh" })
    ]);
    refresh.addEventListener("click", onChange);
    bar.appendChild(refresh);
    return bar;
  }

  function iconRefresh() {
    return '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">' +
      '<path d="M21 12a9 9 0 1 1-3-6.7L21 8"></path><path d="M21 3v5h-5"></path></svg>';
  }

  // The panel dock for the Detections and Audio toolbars. The toolbar row holds
  // only buttons and never changes shape. Whatever a button opens (the capture
  // source form, the capture panel, the delete panel) is mounted in one shared
  // region directly beneath the row, which expands downward and collapses back
  // up, so the buttons stay exactly where they are. Only one panel is open at a
  // time: pressing another button collapses the open panel quickly and then
  // expands the new one, and pressing the same button again collapses it. The
  // motion itself is in the stylesheet (.toolbar-dock); the collapse wait below
  // matches its closing transition.
  var DOCK_COLLAPSE_MS = 150;
  var DOCK_EXPAND_MS = 240;
  var dockCount = 0;

  function toolbarDock(toolbar) {
    if (toolbar._dock) { return toolbar._dock; }
    dockCount += 1;
    var root = el("div", { class: "toolbar-dock", id: "toolbar-dock-" + dockCount });
    var inner = el("div", { class: "toolbar-dock-inner" });
    root.appendChild(inner);
    toolbar.parentNode.insertBefore(root, toolbar.nextSibling);

    var dock = { root: root, inner: inner, key: null, button: null, onClose: null,
                 closing: false, pending: null, timer: null, settleTimer: null };

    // A button announces which panel it controls and whether it is open. Only the
    // button that owns the open panel reads as expanded.
    dock.register = function (button) {
      button.setAttribute("aria-controls", root.id);
      button.setAttribute("aria-expanded", "false");
    };

    function render(req) {
      clear(inner);
      inner.appendChild(req.build());
      dock.key = req.key;
      dock.button = req.button;
      dock.onClose = req.onClose || null;
      if (req.button) { req.button.setAttribute("aria-expanded", "true"); }
      // Let the collapsed size be laid out first so the expansion animates.
      void root.offsetHeight;
      root.classList.add("is-open");
      // Once fully open, let shadows and focus rings draw outside the region.
      clearTimeout(dock.settleTimer);
      dock.settleTimer = setTimeout(function () {
        if (dock.key === req.key) { root.classList.add("is-settled"); }
      }, DOCK_EXPAND_MS);
      if (req.onOpen) { req.onOpen(); }
    }

    function collapse() {
      var onClose = dock.onClose;
      if (dock.button) { dock.button.setAttribute("aria-expanded", "false"); }
      dock.key = null;
      dock.button = null;
      dock.onClose = null;
      dock.closing = true;
      clearTimeout(dock.settleTimer);
      root.classList.remove("is-settled");
      root.classList.remove("is-open");
      clearTimeout(dock.timer);
      dock.timer = setTimeout(function () {
        dock.closing = false;
        clear(inner);
        var next = dock.pending;
        dock.pending = null;
        if (next) { render(next); }
      }, DOCK_COLLAPSE_MS);
      if (onClose) { onClose(); }
    }

    // Open a panel: `build` returns its element, `onOpen` runs once it is on the
    // page, and `onClose` runs whenever it closes for any reason.
    dock.show = function (req) {
      if (dock.key === req.key && !dock.closing) { dock.hide(); return; }
      if (dock.pending && dock.pending.key === req.key) { dock.pending = null; return; }
      if (dock.key !== null || dock.closing) {
        dock.pending = req;
        if (!dock.closing) { collapse(); }
        return;
      }
      render(req);
    };

    dock.hide = function () {
      dock.pending = null;
      if (dock.key !== null && !dock.closing) { collapse(); }
    };

    toolbar._dock = dock;
    return dock;
  }

  // The add-a-source control for the Detections and Audio panels. A detection or
  // audio source on the desktop is a station's desktop capture source (a webcam,
  // stream, URL, or file), which is why this sets capture.source rather than any
  // physical sensor. Physical environmental sensors and GPS are Pi-side and are
  // configured per station under Sensors, so they are deliberately not here.
  function captureSourceControl(kind, reload, dock) {
    var wrap = el("div", { class: "source-control" });
    var btn = el("button", { type: "button", class: "btn", text: kind === "audio" ? "Set audio source" : "Set capture source" });
    dock.register(btn);
    btn.addEventListener("click", function () {
      dock.show({ key: "source", button: btn, build: function () { return buildSourceForm(kind, reload, dock); } });
    });
    wrap.appendChild(btn);
    return wrap;
  }

  function buildSourceForm(kind, reload, dock) {
    var form = el("div", { class: "source-form card" });
    var msg = el("p", { class: "form-message" });
    var stSel = el("select", { class: "form-input" });
    stSel.appendChild(el("option", { value: "", text: "Loading stations." }));
    apiGet("/settings").then(function (s) {
      clear(stSel);
      var stations = (s.config && s.config.stations) || [];
      if (!stations.length) { stSel.appendChild(el("option", { value: "", text: "No stations yet. Add one under Settings, Stations." })); return; }
      stations.forEach(function (st) {
        var o = el("option", { value: st.station_id, text: st.station_name || st.station_id });
        if (st.station_id === state.stationId) { o.selected = true; }
        stSel.appendChild(o);
      });
    }).catch(function () { clear(stSel); stSel.appendChild(el("option", { value: "", text: "Could not load stations." })); });
    var srcIn = el("input", { type: "text", class: "form-input" });
    srcIn.placeholder = kind === "audio" ? "file:C:/clip.wav, or a YouTube/stream link (blank for none)" : "webcam:0, a YouTube or stream link, or file:C:/clip.mp4";
    var field = kind === "audio" ? "capture_source_audio" : "capture_source_video";
    var save = el("button", { type: "button", class: "btn btn-primary", text: "Save" });
    save.addEventListener("click", function () {
      var sid = stSel.value;
      if (!sid) { msg.textContent = "Choose a station."; return; }
      save.disabled = true; msg.textContent = "Saving.";
      apiSend("/settings/update", "POST", { changes: [{ scope: "station", station_id: sid, field: field, value: srcIn.value.trim() || null }] })
        .then(function () { dock.hide(); reload(); })
        .catch(function (e) { save.disabled = false; msg.textContent = "Could not save: " + e.message; });
    });
    var cancel = el("button", { type: "button", class: "btn", text: "Cancel", onclick: function () { dock.hide(); } });
    form.appendChild(el("div", { class: "card-title", text: kind === "audio" ? "Desktop audio source" : "Desktop capture source" }));
    form.appendChild(el("label", { class: "form-field" }, [el("span", { class: "form-label", text: "Station" }), stSel]));
    form.appendChild(el("label", { class: "form-field" }, [el("span", { class: "form-label", text: kind === "audio" ? "Audio source" : "Video source" }), srcIn]));
    form.appendChild(el("p", { class: "form-hint", text: kind === "audio"
      ? "The desktop hardware-free audio source: a local file (file:C:/clip.wav) or a YouTube/stream link. A .wav plays with no extra setup; mp3, m4a, and flac need ffmpeg on PATH. A quoted path from Copy as path is fine, and blank means no desktop audio. Physical microphones and hydrophones are wired to a Pi and set per station under Sensors."
      : "This runs desktop capture without a Pi. Live detection also needs a desktop model; set its path under Settings, Model paths, and place the file under models/." }));
    form.appendChild(msg);
    form.appendChild(el("div", { class: "form-actions" }, [save, cancel]));
    return form;
  }

  // Start and stop desktop capture from the interface, per station, so detection
  // runs without a terminal. `kind` is "video" (default) or "audio"; the audio
  // variant lists stations with an audio source and drives the acoustic endpoints.
  function captureRunControl(kind, reload, dock) {
    kind = kind || "video";
    var wrap = el("div", { class: "capture-control" });
    var btn = el("button", { type: "button", class: "btn", text: "Capture" });
    dock.register(btn);
    btn.addEventListener("click", function () {
      dock.show({ key: "capture", button: btn, build: function () { return buildCapturePanel(kind, reload); } });
    });
    wrap.appendChild(btn);
    return wrap;
  }

  function buildCapturePanel(kind, reload) {
    kind = kind || "video";
    var isAudio = kind === "audio";
    var panel = el("div", { class: "capture-panel card" });
    panel.appendChild(el("div", { class: "card-title", text: isAudio ? "Desktop audio capture" : "Desktop capture" }));
    var body = el("div");
    panel.appendChild(body);

    // Fill the station list. The first fill shows a loading note; a refresh after
    // Start or Stop keeps the current rows on screen until the new ones arrive,
    // so the panel does not collapse and re-expand while it updates.
    function load(showLoading) {
      if (showLoading) { clear(body); body.appendChild(el("p", { class: "card-note", text: "Loading." })); }
      Promise.all([apiGet("/settings"), apiGet("/capture/status")]).then(function (res) {
        var cfg = res[0].config || {};
        var running = (isAudio ? res[1].running_audio : res[1].running) || [];
        var starting = (isAudio ? res[1].starting_audio : res[1].starting) || [];
        var startErrors = isAudio ? (res[1].audio_start_errors || {}) : {};
        var verifying = isAudio ? [] : (res[1].verifying || []);
        clear(body);
        var stations = cfg.stations || [];
        if (!stations.length) {
          body.appendChild(el("p", { class: "card-note", text: "No stations yet. Add one under Settings, Stations." }));
          return;
        }
        // Every station is listed; one that has no source of this kind simply has
        // its Start disabled with a hint, rather than being hidden, so any station
        // can be seen and set up from here.
        stations.forEach(function (st) {
          var src = (st.capture && st.capture.source) || {};
          var sourceVal = isAudio ? src.audio : src.video;
          var isRun = running.indexOf(st.station_id) !== -1;
          // A station whose source is still opening shows as starting, so a panel
          // reopened in the meantime offers neither a second Start nor a Stop
          // that has nothing to stop yet.
          var isStarting = !isRun && starting.indexOf(st.station_id) !== -1;
          var isVerifying = !isRun && !isStarting && verifying.indexOf(st.station_id) !== -1;
          var toggle = el("button", { type: "button", class: "btn btn-small" + (isRun || isStarting ? "" : " btn-primary"),
            text: isRun ? "Stop" : (isStarting ? "Starting" : "Start") });
          if ((!sourceVal && !isRun) || isStarting) { toggle.disabled = true; }
          if (isStarting) { setTimeout(function () { if (body.isConnected) { load(false); } }, 1500); }
          toggle.addEventListener("click", function () {
            toggle.disabled = true;
            toggle.textContent = isRun ? "Stopping" : "Starting";
            var url = "/capture/" + encodeURIComponent(st.station_id) + (isAudio ? "/audio" : "") + (isRun ? "/stop" : "/start");
            apiSend(url, "POST").then(function (r) {
              if (r && r.warning) { window.alert(r.warning); }
              load(false);
              reload();
            }).catch(function (e) {
              // Already running or already starting means the state on screen was
              // out of date, for example after the panel was closed during a
              // start; showing the current state is the answer, not an error.
              if (e && e.status === 409) { load(false); return; }
              toggle.disabled = false;
              toggle.textContent = isRun ? "Stop" : "Start";
              window.alert("Could not " + (isRun ? "stop" : "start") + " capture: " + e.message);
            });
          });
          var hint = isAudio ? "no audio source, use Set audio source" : "no video source, use Set capture source";
          body.appendChild(el("div", { class: "capture-row" }, [
            el("span", { class: "capture-row-name", text: (st.station_name || st.station_id) + " . " + (sourceVal || hint) }),
            isRun ? badge(isAudio ? "listening" : "capturing", "source") : null,
            isVerifying ? badge("verifying the last capture", "muted") : null,
            toggle
          ]));
          if (startErrors[st.station_id] && !isRun && !isStarting) {
            body.appendChild(el("p", { class: "form-hint", text: startErrors[st.station_id] }));
          }
        });
        body.appendChild(el("p", { class: "form-hint", text: isAudio
          ? "Start opens the audio source and runs this station's acoustic model; detections appear below as sounds are recognized. The model must be placed under models/acoustic/ and set on the station, with its labels file."
          : "Start opens the source and runs detection; detections appear below as they are found. A desktop model must be set for anything to be detected. While a capture runs, detection has the processor to itself; the second model verifies its events once it ends." }));
      }).catch(function (e) { clear(body); body.appendChild(el("p", { class: "card-note", text: "Could not load capture: " + e.message })); });
    }

    load(true);
    return panel;
  }

  // Refill the species dropdown from the names present in the current load,
  // keeping the active choice selected even when nothing matches it this time,
  // so a chosen species does not silently reset on refresh.
  function populateModels(ctx, list) {
    var select = ctx.modelSelect;
    if (!select) { return; }
    var current = ctx.modelFilter || "";
    clear(select);
    select.appendChild(el("option", { value: "", text: "All models" }));
    var found = false;
    list.forEach(function (m) {
      var o = el("option", { value: m.value, text: m.label + " (" + fmtNum(m.count) + ")" });
      if (m.value === current) { o.selected = true; found = true; }
      select.appendChild(o);
    });
    if (current && !found) {
      var o = el("option", { value: current, text: current });
      o.selected = true;
      select.appendChild(o);
    }
  }

  // Which models made a card's call, from the versions stored on the event when
  // it was captured. An empty version is said plainly rather than filled in.
  function modelLine(parts) {
    return el("div", { class: "card-model", text: parts.map(function (p) {
      return p[0] + " " + (p[1] ? p[1] : "model version not recorded");
    }).join("  \u00b7  ") });
  }

  function populateSpecies(ctx, names) {
    var select = document.querySelector(".filter-species");
    if (!select) { return; }
    var current = ctx.speciesFilter || "";
    clear(select);
    select.appendChild(el("option", { value: "", text: "All species" }));
    var found = false;
    names.forEach(function (n) {
      var o = el("option", { value: n, text: n });
      if (n === current) { o.selected = true; found = true; }
      select.appendChild(o);
    });
    if (current && !found) {
      var o = el("option", { value: current, text: current });
      o.selected = true;
      select.appendChild(o);
    }
  }

  // The Delete control: a button that turns the grid into a selection mode, and a
  // panel (opened in the dock like the others) with Select all, a live count, and
  // Delete selected. Nothing is removed until Delete selected is confirmed, so
  // entering the mode is always safe. Closing the panel for any reason, including
  // opening a different toolbar panel, leaves selection mode and clears the ticks.
  function deleteControl(ctx, dock) {
    var wrap = el("div", { class: "delete-control" });
    var btn = el("button", { type: "button", class: "btn", text: "Delete" });
    dock.register(btn);

    function setMode(on) {
      btn.textContent = on ? "Cancel" : "Delete";
      btn.classList.toggle("btn-danger", on);
    }

    btn.addEventListener("click", function () {
      dock.show({
        key: "delete",
        button: btn,
        build: function () { return buildDeletePanel(ctx, dock); },
        onOpen: function () {
          ctx.selecting = true;
          setMode(true);
          ctx.reload();
        },
        onClose: function () {
          ctx.selecting = false;
          ctx.selection = {};
          setMode(false);
          ctx.reload();
        }
      });
    });
    wrap.appendChild(btn);
    return wrap;
  }

  function buildDeletePanel(ctx, dock) {
    var unit = ctx.unit || "detection";
    var panel = el("div", { class: "delete-panel card" });
    panel.appendChild(el("div", { class: "card-title", text: "Delete " + unit + "s" }));

    var selectAll = el("button", { type: "button", class: "btn btn-small select-all", text: "Select all" });
    selectAll.addEventListener("click", function () {
      var ids = ctx.ids || [];
      var allSel = ids.length && ids.every(function (id) { return ctx.selection[id]; });
      ctx.selection = {};
      if (!allSel) { ids.forEach(function (id) { ctx.selection[id] = true; }); }
      ctx.reload();
    });

    var count = el("span", { class: "delete-count", text: "0 selected" });

    var del = el("button", { type: "button", class: "btn btn-small btn-danger delete-selected", text: "Delete selected" });
    del.disabled = true;
    del.addEventListener("click", function () {
      var ids = Object.keys(ctx.selection).filter(function (id) { return ctx.selection[id]; });
      if (!ids.length) { return; }
      if (!window.confirm("Delete " + ids.length + " " + unit + (ids.length > 1 ? "s" : "") +
        " and their stored media? This cannot be undone.")) { return; }
      del.disabled = true;
      ctx.deleting = true;
      invalidateList(ctx);
      apiSend(ctx.deleteEndpoint, "POST", { ids: ids }).then(function (r) {
        ctx.deleting = false;
        invalidateList(ctx);
        // Closing the panel leaves selection mode, clears the ticks, and reloads.
        dock.hide();
        // The deletion succeeded; a note says what still needs doing, such as the
        // migration that lets candidate patterns on deleted events be withdrawn.
        if (r && r.note) { window.alert("Deleted. Note: " + r.note); }
      }).catch(function (e) {
        ctx.deleting = false;
        invalidateList(ctx);
        del.disabled = false;
        window.alert("Could not delete: " + e.message);
      });
    });

    panel.appendChild(el("div", { class: "delete-panel-row" }, [selectAll, count, del]));
    panel.appendChild(el("p", { class: "form-hint", text: "Tick the " + unit + "s to remove, then Delete selected." }));
    return panel;
  }

  // Keep the delete panel's count, the Delete-selected enabled state, and the
  // Select-all label in step with the current selection after every render.
  function updateDeleteUI(ctx) {
    var selected = Object.keys(ctx.selection).filter(function (id) { return ctx.selection[id]; });
    var count = document.querySelector(".delete-count");
    if (count) { count.textContent = selected.length + " selected"; }
    var del = document.querySelector(".delete-selected");
    if (del) { del.disabled = selected.length === 0; }
    var selectAll = document.querySelector(".select-all");
    if (selectAll) {
      var ids = ctx.ids || [];
      var allSel = ids.length && ids.every(function (id) { return ctx.selection[id]; });
      selectAll.textContent = allSel ? "Unselect all" : "Select all";
    }
  }

  // The top-right selection checkbox shared by the Detections and Audio cards.
  // It stops its click from reaching the card body so ticking a card never also
  // opens its audit view, and keeps the delete panel's count in step.
  function attachSelectCheckbox(ctx, obs, cardEl) {
    cardEl.classList.add("selectable");
    var checked = !!ctx.selection[obs.id];
    if (checked) { cardEl.classList.add("selected"); }
    var cb = el("button", {
      type: "button",
      class: "card-select" + (checked ? " checked" : ""),
      "aria-label": "Select this " + (ctx.unit || "item"),
      "aria-pressed": checked ? "true" : "false"
    });
    cb.addEventListener("click", function (ev) {
      ev.stopPropagation();
      if (ctx.selection[obs.id]) {
        delete ctx.selection[obs.id];
        cardEl.classList.remove("selected"); cb.classList.remove("checked"); cb.setAttribute("aria-pressed", "false");
      } else {
        ctx.selection[obs.id] = true;
        cardEl.classList.add("selected"); cb.classList.add("checked"); cb.setAttribute("aria-pressed", "true");
      }
      updateDeleteUI(ctx);
    });
    cardEl.appendChild(cb);
  }

  // A stable colour per species, derived from its name, with no stored state, so the
  // same species is always the same colour on every machine and session, and
  // there is nothing to persist, migrate, or lose. The name is hashed (FNV-1a) to
  // a hue; saturation and lightness are nudged by the hash for extra separation
  // but kept in a readable band, and the label text colour is chosen for contrast.
  function _hslToRgb(h, s, l) {
    var c = (1 - Math.abs(2 * l - 1)) * s;
    var hp = h / 60;
    var x = c * (1 - Math.abs((hp % 2) - 1));
    var r = 0, g = 0, b = 0;
    if (hp < 1) { r = c; g = x; }
    else if (hp < 2) { r = x; g = c; }
    else if (hp < 3) { g = c; b = x; }
    else if (hp < 4) { g = x; b = c; }
    else if (hp < 5) { r = x; b = c; }
    else { r = c; b = x; }
    var m = l - c / 2;
    return [Math.round((r + m) * 255), Math.round((g + m) * 255), Math.round((b + m) * 255)];
  }

  // Colour is deterministic first (a species tends to the same hue from its name
  // hash), then de-collided: if a new species would land within a small angle of a
  // hue already in use, it is stepped by the golden angle until it is clear, so no
  // two species on screen ever share a near-identical colour.
  var _speciesColorCache = {};
  var _usedHues = [];
  function _hueClear(hue) {
    for (var k = 0; k < _usedHues.length; k++) {
      var d = Math.abs(hue - _usedHues[k]) % 360;
      if (d > 180) { d = 360 - d; }
      if (d < 28) { return false; }
    }
    return true;
  }
  function speciesColor(name) {
    name = String(name == null ? "unknown" : name);
    if (_speciesColorCache[name]) { return _speciesColorCache[name]; }
    var h = 2166136261;
    for (var i = 0; i < name.length; i++) {
      h ^= name.charCodeAt(i);
      h = (h * 16777619) >>> 0;
    }
    var hue = h % 360;
    var guard = 0;
    while (!_hueClear(hue) && guard < 24) { hue = (hue + 137.508) % 360; guard++; }
    _usedHues.push(hue);
    var sat = 0.60 + ((h >>> 9) % 1000) / 1000 * 0.18;
    var light = 0.50 + ((h >>> 17) % 1000) / 1000 * 0.08;
    var rgb = _hslToRgb(hue, sat, light);
    var lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
    var pair = { bg: "rgb(" + rgb[0] + "," + rgb[1] + "," + rgb[2] + ")", fg: lum > 150 ? "#0b1f18" : "#ffffff" };
    _speciesColorCache[name] = pair;
    return pair;
  }

  // Draw each stored detection box over its frame. Boxes are recorded in the
  // frame's own pixels and the saved frame keeps its native size, so once the
  // image has loaded its naturalWidth/Height give the exact scale, and each box
  // is placed as a percentage so it tracks the image at any displayed size. The
  // saved JPEG is never altered; the box is an overlay the interface draws.
  function drawBoxes(container, img, boxes) {
    var old = container.querySelectorAll(".detection-box");
    Array.prototype.forEach.call(old, function (n) { if (n.parentNode) { n.parentNode.removeChild(n); } });
    var nw = img.naturalWidth, nh = img.naturalHeight;
    if (!nw || !nh || !boxes) { return; }
    var wrapW = container.clientWidth || 0;
    boxes.forEach(function (b) {
      if (b.bbox_x == null || b.bbox_y == null || b.bbox_w == null || b.bbox_h == null) { return; }
      var box = el("div", { class: "detection-box" });
      var leftPct = b.bbox_x / nw * 100;
      box.style.cssText = "left:" + leftPct + "%;top:" + (b.bbox_y / nh * 100) +
        "%;width:" + (b.bbox_w / nw * 100) + "%;height:" + (b.bbox_h / nh * 100) + "%;";
      var conf = (b.confidence == null) ? "" : "  " + Math.round(Number(b.confidence) * 100) + "%";
      var label = el("span", { class: "detection-box-label", text: taxonName(b) + conf });
      // Colour the box and its label by species, so each taxon reads distinctly.
      var col = speciesColor(taxonName(b));
      box.style.borderColor = col.bg;
      label.style.backgroundColor = col.bg;
      label.style.color = col.fg;
      box.appendChild(label);
      container.appendChild(box);
      // Keep a long label from spilling past the frame. The label is capped to
      // the frame width, and when its box sits near the right edge the label is
      // shifted left so its right end lands on the image edge instead of running
      // outside the card. The box itself is untouched; only its label moves.
      if (wrapW) {
        label.style.maxWidth = wrapW + "px";
        var boxLeftPx = leftPct / 100 * wrapW;
        var labelW = label.offsetWidth;
        var shift = Math.max(-boxLeftPx, Math.min(0, wrapW - labelW - boxLeftPx));
        if (shift < 0) { label.style.left = shift + "px"; }
      }
    });
  }

  // Attach box drawing to an image, both for the case where it is already
  // decoded and for the normal asynchronous load.
  function withBoxes(container, img, boxes) {
    if (!boxes || !boxes.length) { return; }
    var draw = function () { drawBoxes(container, img, boxes); };
    img.addEventListener("load", draw);
    if (img.complete && img.naturalWidth) { draw(); }
  }

  function detectionFrame(path, caption, boxes, onClick) {
    var src = API + "/media" + query({ path: path });
    var wrap = el("div", { class: "detection-frame-wrap" });
    var img = el("img", { class: "detection-frame", src: src, alt: caption || "detection frame", loading: "lazy" });
    img.addEventListener("click", onClick || function () { openLightbox(src, caption, boxes); });
    wrap.appendChild(img);
    withBoxes(wrap, img, boxes);
    return wrap;
  }

  function openLightbox(src, caption, boxes) {
    var overlay = el("div", { class: "lightbox" });
    overlay.addEventListener("click", function () { if (overlay.parentNode) { overlay.parentNode.removeChild(overlay); } });
    var frame = el("div", { class: "lightbox-frame" });
    var img = el("img", { class: "lightbox-img", src: src, alt: caption || "" });
    frame.appendChild(img);
    withBoxes(frame, img, boxes);
    overlay.appendChild(frame);
    if (caption) { overlay.appendChild(el("div", { class: "lightbox-caption", text: caption })); }
    document.body.appendChild(overlay);
  }

  // ----------------------------------------------------------------------
  // Expert corrections
  //
  // A correction is an additional claim standing beside the model's, never an
  // edit to it. The field call and the desktop verdict are shown unchanged
  // above the controls so the reviewer can see exactly what they are agreeing
  // with or overruling, and so a later reader can tell the machine's assertion
  // from the person's. Nothing here displays a confidence for a human
  // judgement: a percentage is a property of a model's output and means
  // nothing attached to an expert.
  // ----------------------------------------------------------------------

  // Every detection an event holds, whichever list it arrived in.
  function eventDets(obs) {
    if (!obs) { return []; }
    return (obs.vision_detections || []).concat(obs.audio_detections || []);
  }

  // The species an event holds, each with the detections that name it. An event
  // stores one detection per species, so a group normally holds one detection;
  // grouping by identity keeps two labels for the same taxon as one species.
  function speciesGroups(dets) {
    var groups = [];
    var byKey = {};
    (dets || []).forEach(function (d) {
      var key = (d.identity && d.identity.key) || identityName(d);
      if (!byKey[key]) {
        byKey[key] = { key: key, name: identityName(d), dets: [] };
        groups.push(byKey[key]);
      }
      byKey[key].dets.push(d);
    });
    return groups;
  }

  // An event is reviewed species by species when it holds more than one
  // detection, because a single verdict could not say which species it meant.
  function reviewedPerSpecies(obs) {
    return eventDets(obs).length > 1;
  }

  // The verdict that stands on one species: the newest across its detections.
  function groupCorrection(group) {
    var latest = null;
    group.dets.forEach(function (d) {
      var c = d.correction;
      if (c && (!latest || String(c.corrected_at || "") > String(latest.corrected_at || ""))) { latest = c; }
    });
    return latest;
  }

  // Where the expert stands on a multi-species event: how many species have a
  // verdict, and the names that survive those verdicts.
  function speciesReviewState(obs) {
    var groups = speciesGroups(eventDets(obs));
    var reviewed = 0, relabelled = 0, rejected = 0;
    var names = [];
    groups.forEach(function (g) {
      var c = groupCorrection(g);
      if (c) { reviewed += 1; }
      if (c && c.verdict === "reject") { rejected += 1; return; }
      if (c && c.verdict === "relabel") {
        relabelled += 1;
        names.push(c.corrected_common_name || c.corrected_scientific_name || g.name);
        return;
      }
      names.push(g.name);
    });
    return { total: groups.length, reviewed: reviewed, relabelled: relabelled,
             rejected: rejected, names: names };
  }

  // The name an expert put on this event, or null when nobody has ruled on it.
  function correctedName(obs) {
    if (reviewedPerSpecies(obs)) {
      var st = speciesReviewState(obs);
      if (!st.reviewed) { return null; }
      return st.names.length ? st.names.join(", ") : null;
    }
    var c = obs && obs.correction;
    if (!c) { return null; }
    if (c.verdict === "reject") { return null; }
    return c.corrected_common_name || c.corrected_scientific_name || null;
  }

  // The badges a reviewed event carries, appended to the provenance row so the
  // expert's position is visible without opening the card.
  function correctionBadges(obs) {
    if (reviewedPerSpecies(obs)) {
      var st = speciesReviewState(obs);
      if (!st.reviewed) {
        return (obs && obs.correction) ? [badge("review each species", "muted")] : [];
      }
      if (st.reviewed < st.total) {
        return [badge("expert reviewed " + st.reviewed + " of " + st.total + " species", "muted")];
      }
      if (st.rejected === st.total) { return [badge("rejected · none present", "warn")]; }
      if (st.relabelled || st.rejected) { return [badge("expert identification", "ok")]; }
      return [badge("expert confirmed", "ok")];
    }
    var c = obs && obs.correction;
    if (!c) { return []; }
    if (c.verdict === "reject") { return [badge("rejected · not an organism", "warn")]; }
    if (c.verdict === "relabel") { return [badge("expert identification", "ok")]; }
    return [badge("expert confirmed", "ok")];
  }

  // The species line for a card: the corrected name when there is one, so the
  // reviewed identification is what the reader sees first.
  function displaySpecies(obs, modelSpecies) {
    var name = correctedName(obs);
    if (name) { return name; }
    if (reviewedPerSpecies(obs)) {
      var st = speciesReviewState(obs);
      if (st.total && st.rejected === st.total) { return "no organism present"; }
      return modelSpecies;
    }
    if (obs && obs.correction && obs.correction.verdict === "reject") {
      return "no organism present";
    }
    return modelSpecies;
  }

  // The confidence cell for a card. A corrected or confirmed event reports an
  // expert identification in place of the model's percentage, because the
  // number no longer describes the claim being made. A multi-species event does
  // so only once every species has a verdict.
  function displayConfidence(obs, modelConfidence) {
    if (reviewedPerSpecies(obs)) {
      var st = speciesReviewState(obs);
      if (st.total && st.reviewed === st.total) { return "expert identification"; }
      return "confidence " + fmtConfidence(modelConfidence);
    }
    if (obs && obs.correction) { return "expert identification"; }
    return "confidence " + fmtConfidence(modelConfidence);
  }

  // A one-line restatement of a stored correction, used to show the reviewer
  // what they or a colleague said last time. `perSpecies` words a rejection as
  // the one species being absent rather than the whole event.
  function correctionSummary(c, perSpecies) {
    if (!c) { return "not yet reviewed"; }
    var who = c.corrector || "expert";
    var when = c.corrected_at ? fmtTime(c.corrected_at) : "";
    var what;
    if (c.verdict === "reject") { what = perSpecies ? "not present" : "not an organism"; }
    else if (c.verdict === "relabel") {
      what = "corrected to " + (c.corrected_scientific_name || c.corrected_gbif_usage_key);
    } else { what = "confirmed as identified"; }
    return what + " · " + who + (when ? " · " + when : "");
  }

  // The species picker. Only a key the backbone returned is ever submitted, so
  // typing a name and walking away cannot put free text into the record.
  // onPick(usageKey, name) fires on a choice and onType() whenever the typed
  // text changes, which voids any earlier choice.
  function reviewSpeciesPicker(onPick, onType) {
    var box = el("div", { class: "correction-search hidden" });
    var input = el("input", { type: "text", class: "correction-input",
      placeholder: "Type at least two letters, for example junco" });
    var results = el("div", { class: "correction-results" });
    box.appendChild(input);
    box.appendChild(results);

    var searchTimer = null;
    input.addEventListener("input", function () {
      onType();
      if (searchTimer) { clearTimeout(searchTimer); }
      var term = input.value.trim();
      if (term.length < 2) { clear(results); return; }
      searchTimer = setTimeout(function () {
        apiGet("/species/search" + query({ q: term })).then(function (data) {
          clear(results);
          if (data.index_available === false) {
            results.appendChild(el("p", { class: "form-hint", text:
              "The taxonomic index has not been built yet, so a species cannot be chosen. Confirm and reject still work." }));
            return;
          }
          var list = data.results || [];
          if (!list.length) {
            results.appendChild(el("p", { class: "form-hint", text: "No matching taxon in the shipped backbone." }));
            return;
          }
          list.forEach(function (r) {
            var line = r.canonical_name;
            if (r.status === "SYNONYM" && r.accepted_name) {
              line += "  (synonym of " + r.accepted_name + ")";
            }
            var opt = el("button", { type: "button", class: "correction-result", text: line });
            opt.addEventListener("click", function () {
              input.value = r.canonical_name;
              clear(results);
              onPick(r.usage_key, r.accepted_name || r.canonical_name);
            });
            results.appendChild(opt);
          });
        }).catch(function (e) {
          clear(results);
          results.appendChild(el("p", { class: "form-hint", text: "Species search failed: " + e.message }));
        });
      }, 150);
    });
    return box;
  }

  // The correction control block, shared by the Detections and Audio audits.
  // `modality` tags the row so a call heard and an organism seen stay
  // distinguishable in the review record. `onSaved` lets the calling view
  // refresh itself without a full page reload.
  function correctionPanel(obs, modality, onSaved) {
    var wrap = el("div", { class: "correction-panel" });
    wrap.appendChild(el("div", { class: "card-title", text: "Was this right?" }));

    // What is being judged, laid out before the controls.
    var context = el("div", { class: "correction-context" });
    function ctxRow(k, v) {
      return el("div", { class: "audit-row" }, [
        el("span", { class: "audit-k", text: k }),
        el("span", { class: "audit-v", text: v })
      ]);
    }
    var dets = (modality === "audio") ? (obs.audio_detections || []) : (obs.vision_detections || []);
    var fieldCall = dets.map(taxonName).join(", ") || "no resolved taxon";
    context.appendChild(ctxRow("Field call", fieldCall));
    // The identity each label resolves to, with the label as written kept above
    // as provenance. Shown here rather than on the card so the card stays short.
    var idLines = dets.map(function (d) {
      var note = identityNote(d);
      return identityName(d) + (note ? " (" + note + ")" : "");
    }).filter(function (line, i, all) { return line && all.indexOf(line) === i; });
    if (idLines.length) { context.appendChild(ctxRow("Identified as", idLines.join("; "))); }
    var v = obs.verification;
    if (obs.verification_view && obs.verification_view.reading) {
      context.appendChild(ctxRow("Desktop verification", obs.verification_view.reading));
    } else if (v && (v.rfdetr_scientific_name || v.verified)) {
      context.appendChild(ctxRow("Desktop verification",
        v.rfdetr_scientific_name || (v.verified ? "verified, no species recorded" : "not verified")));
    } else {
      context.appendChild(ctxRow("Desktop verification", "not verified"));
    }
    var perSpecies = dets.length > 1;
    if (perSpecies) {
      var st = speciesReviewState(obs);
      context.appendChild(ctxRow("Expert review", st.reviewed + " of " + st.total + " species reviewed"));
      if (obs.correction) {
        // An older verdict on the whole event, saved before species could be
        // judged one by one. It names no species, so it is shown as history and
        // is not counted for any of them.
        context.appendChild(ctxRow("Earlier review", correctionSummary(obs.correction) +
          ", given to the whole event, so it is not counted for any one species"));
      }
    } else {
      context.appendChild(ctxRow("Expert review", correctionSummary(obs.correction)));
    }
    wrap.appendChild(context);

    var status = el("p", { class: "form-hint", text: "" });
    var saveBtn = el("button", { type: "button", class: "btn btn-primary", text: "Save review" });
    saveBtn.disabled = true;

    // One set of controls: a verdict, and a species when the verdict is a
    // relabel. `target` is the list of detections a save writes against, or
    // null for the whole event.
    function makeControls(target, labels) {
      var ctl = { target: target, chosen: null, chosenKey: null, btns: {} };
      ctl.row = el("div", { class: "correction-actions" });
      ctl.hint = el("p", { class: "form-hint", text: "" });
      ctl.search = reviewSpeciesPicker(function (key, name) {
        ctl.chosenKey = key;
        ctl.hint.textContent = "Will record " + name + ".";
        refreshSave();
      }, function () {
        ctl.chosenKey = null;
        refreshSave();
      });
      [
        { verdict: "confirm", label: "Correct" },
        { verdict: "relabel", label: "Not this species" },
        { verdict: "reject", label: labels.reject }
      ].forEach(function (d) {
        var b = el("button", { type: "button", class: "btn correction-btn", text: d.label });
        b.addEventListener("click", function () {
          ctl.chosen = d.verdict;
          Object.keys(ctl.btns).forEach(function (k) { ctl.btns[k].classList.remove("selected"); });
          b.classList.add("selected");
          if (d.verdict === "relabel") {
            ctl.search.classList.remove("hidden");
            ctl.hint.textContent = "Search for the correct species, then choose it from the list.";
          } else {
            ctl.search.classList.add("hidden");
            ctl.chosenKey = null;
            ctl.hint.textContent = "";
          }
          refreshSave();
        });
        ctl.btns[d.verdict] = b;
        ctl.row.appendChild(b);
      });
      return ctl;
    }

    function ready(ctl) {
      if (!ctl.chosen) { return false; }
      if (ctl.chosen === "relabel") { return !!ctl.chosenKey; }
      return true;
    }

    var controls = [];
    function refreshSave() {
      var any = false, blocked = false;
      controls.forEach(function (ctl) {
        if (!ctl.chosen) { return; }
        if (ready(ctl)) { any = true; } else { blocked = true; }
      });
      saveBtn.disabled = !any || blocked;
    }

    if (perSpecies) {
      wrap.appendChild(el("p", { class: "form-hint", text:
        "This event holds more than one species, so judge each one on its own. You may save some now and the rest later." }));
      var list = el("div", { class: "species-review-list" });
      speciesGroups(dets).forEach(function (g) {
        var ctl = makeControls(g.dets, { reject: "Not present" });
        ctl.group = g;
        var item = el("div", { class: "species-review" });
        item.appendChild(el("div", { class: "species-review-name", text: g.name }));
        ctl.current = el("div", { class: "species-review-state", text: correctionSummary(groupCorrection(g), true) });
        item.appendChild(ctl.current);
        item.appendChild(ctl.row);
        item.appendChild(ctl.search);
        item.appendChild(ctl.hint);
        list.appendChild(item);
        controls.push(ctl);
      });
      wrap.appendChild(list);
    } else {
      var single = makeControls(null, { reject: "Not an organism" });
      controls.push(single);
      wrap.appendChild(single.row);
      wrap.appendChild(single.search);
      wrap.appendChild(single.hint);
    }

    function post(ctl, detectionId) {
      return apiSend("/observations/" + encodeURIComponent(obs.id) + "/correct", "POST", {
        verdict: ctl.chosen,
        modality: modality,
        detection_id: detectionId,
        gbif_usage_key: (ctl.chosen === "relabel") ? ctl.chosenKey : null
      });
    }

    saveBtn.addEventListener("click", function () {
      var pending = controls.filter(ready);
      if (!pending.length) { return; }
      saveBtn.disabled = true;
      status.textContent = "Saving.";
      // Saved one after another so the review history keeps the order the
      // reviewer worked in.
      var chain = Promise.resolve();
      pending.forEach(function (ctl) {
        if (!ctl.target) {
          chain = chain.then(function () {
            return post(ctl, null).then(function (data) { obs.correction = data.correction; });
          });
          return;
        }
        ctl.target.forEach(function (d) {
          chain = chain.then(function () {
            return post(ctl, d.id).then(function (data) { d.correction = data.correction; });
          });
        });
      });
      chain.then(function () {
        // Update the record in hand so the modal and the card behind it both
        // reflect the new state without a reload.
        if (perSpecies) {
          controls.forEach(function (ctl) {
            ctl.current.textContent = correctionSummary(groupCorrection(ctl.group), true);
          });
          var after = speciesReviewState(obs);
          status.textContent = "Saved · " + after.reviewed + " of " + after.total + " species reviewed";
        } else {
          status.textContent = "Saved · " + correctionSummary(obs.correction);
        }
        // Clear the choices just saved, so a second press cannot save them twice.
        controls.forEach(function (ctl) {
          ctl.chosen = null;
          ctl.chosenKey = null;
          Object.keys(ctl.btns).forEach(function (k) { ctl.btns[k].classList.remove("selected"); });
          ctl.search.classList.add("hidden");
          ctl.hint.textContent = "";
        });
        refreshSave();
        if (onSaved) { onSaved(obs.correction); }
      }).catch(function (e) {
        // Anything saved before the failure stays saved, so show it.
        if (perSpecies) {
          controls.forEach(function (ctl) {
            ctl.current.textContent = correctionSummary(groupCorrection(ctl.group), true);
          });
        }
        status.textContent = "Could not save: " + e.message;
        refreshSave();
      });
    });

    var footer = el("div", { class: "correction-footer" });
    footer.appendChild(saveBtn);
    wrap.appendChild(footer);
    wrap.appendChild(status);
    return wrap;
  }

  // The frame-audit modal: a zoom-style view opened from a detection card. It
  // shows every stored frame of the event with its own box and confidence, and a
  // panel deriving the card's numbers (frame count, duration, confidence,
  // salience) from those frames, so a scientist can verify the stats rather than
  // trust them.
  // A short playback of an event, reconstructed from the frames it already saved.
  // No new storage and no continuous video: the event's saved detection frames are
  // shown in sequence with the detection box, which is the platform's
  // event-driven, bounded-storage design in action rather than hoarding video.
  // Returns { el, stop }; the caller stops it when the modal closes so no timer
  // leaks. The box drawer is the same one the card and strip use, so a frame in
  // the clip is drawn identically, coloured and labelled by species.
  var CLIP_FPS = 5;
  function detectionClip(frames) {
    if (!frames || !frames.length) { return null; }
    var ordered = frames.slice().sort(function (a, b) { return (a.index || 0) - (b.index || 0); });
    var wrap = el("div", { class: "detection-clip" });
    var stage = el("div", { class: "detection-frame-wrap clip-stage" });
    var img = el("img", { class: "detection-frame clip-img", alt: "event playback" });
    stage.appendChild(img);
    wrap.appendChild(stage);

    var i = 0, timer = null, boxes = [];
    var counter = el("span", { class: "clip-counter" });
    var playBtn = el("button", { type: "button", class: "btn btn-small", text: "Pause" });

    function boxFor(f) {
      if (f.bbox_x == null || f.bbox_w == null) { return []; }
      // common_name carries the per-frame class label so the shared drawer names
      // and colours the box exactly as the card and strip do.
      return [{ bbox_x: f.bbox_x, bbox_y: f.bbox_y, bbox_w: f.bbox_w, bbox_h: f.bbox_h,
                confidence: f.confidence, common_name: f.class_name }];
    }
    img.addEventListener("load", function () { drawBoxes(stage, img, boxes); });
    function show(k) {
      i = ((k % ordered.length) + ordered.length) % ordered.length;
      var f = ordered[i];
      boxes = boxFor(f);
      img.src = API + "/media" + query({ path: f.path });
      counter.textContent = (i + 1) + " / " + ordered.length;
      if (img.complete && img.naturalWidth) { drawBoxes(stage, img, boxes); }
    }
    function stop() {
      if (timer) { clearInterval(timer); timer = null; }
      playBtn.textContent = "Play";
    }
    function start() {
      if (timer || ordered.length < 2) { return; }
      timer = setInterval(function () { show(i + 1); }, Math.round(1000 / CLIP_FPS));
      playBtn.textContent = "Pause";
    }
    playBtn.addEventListener("click", function () { timer ? stop() : start(); });
    img.addEventListener("click", function () { timer ? stop() : start(); });

    show(0);
    if (ordered.length > 1) {
      wrap.appendChild(el("div", { class: "clip-controls" }, [
        playBtn, counter,
        el("span", { class: "clip-hint", text: "reconstructed from this event's saved frames" })
      ]));
      start();
    }
    return { el: wrap, stop: stop };
  }

  function openFrameAudit(obs, onCorrected) {
    var overlay = el("div", { class: "audit-modal" });
    var clipController = null;
    function close() {
      if (clipController) { clipController.stop(); }
      if (overlay.parentNode) { overlay.parentNode.removeChild(overlay); }
      document.removeEventListener("keydown", onKey);
    }
    function onKey(e) { if (e.key === "Escape") { close(); } }
    overlay.addEventListener("click", function (e) { if (e.target === overlay) { close(); } });
    document.addEventListener("keydown", onKey);

    var panel = el("div", { class: "audit-panel" });
    var closeBtn = el("button", { type: "button", class: "audit-close", "aria-label": "Close", text: "×" });
    closeBtn.addEventListener("click", close);
    panel.appendChild(closeBtn);

    var species = (obs.vision_detections || []).map(identityName).join(", ") || "no resolved taxon";
    var title = el("div", { class: "audit-title", text: displaySpecies(obs, species) });
    panel.appendChild(title);
    panel.appendChild(el("div", { class: "card-meta", text: obs.event_name || obs.id }));

    var body = el("div", { class: "audit-body" });
    // The event playback sits at the very top, directly under the title, so a
    // reviewer sees how the event looked before judging it. It is reconstructed
    // from the event's saved frames, so it adds no storage.
    var clipHost = el("div", { class: "clip-host" });
    clipHost.appendChild(el("p", { class: "card-note", text: "Loading clip." }));
    body.appendChild(clipHost);
    // The review controls sit above the frames, because the question the modal
    // exists to answer is whether the call was right, not what the numbers were.
    body.appendChild(correctionPanel(obs, "vision", function () {
      title.textContent = displaySpecies(obs, species);
      if (onCorrected) { onCorrected(obs); }
    }));
    // The frames load into their own host so that refreshing them never removes
    // the review controls the reviewer may already be part-way through using.
    var framesHost = el("div", { class: "audit-frames" });
    framesHost.appendChild(el("p", { class: "card-note", text: "Loading frames." }));
    body.appendChild(framesHost);
    panel.appendChild(body);
    overlay.appendChild(panel);
    document.body.appendChild(overlay);

    apiGet("/detections/" + encodeURIComponent(obs.id) + "/frames").then(function (data) {
      clear(framesHost);
      var frames = data.frames || [];
      // Fill the playback band from the same frames the strip uses.
      clear(clipHost);
      clipController = detectionClip(frames);
      if (clipController) {
        clipHost.appendChild(clipController.el);
      } else {
        clipHost.appendChild(el("p", { class: "card-note", text: "No stored frames to play for this event." }));
      }
      framesHost.appendChild(auditDerivation(obs, frames));
      // Any field-skill flags that fired on this event, shown as derived
      // readings that stand beside the measurement, never as a correction to it.
      var skillFlags = data.skill_flags || [];
      if (skillFlags.length) {
        var flagWrap = el("div", { class: "audit-derivation" });
        flagWrap.appendChild(el("div", { class: "card-title", text: "Field-skill flags" }));
        flagWrap.appendChild(el("p", { class: "form-hint", text:
          "Each flag is a derived reading of this event's measured values, recorded by a field skill. It stands beside the measurement and never alters it." }));
        var flagRow = el("div", { class: "badge-row" });
        skillFlags.forEach(function (f) { flagRow.appendChild(badge(f.skill_title, "source")); });
        flagWrap.appendChild(flagRow);
        framesHost.appendChild(flagWrap);
      }
      if (!frames.length) {
        framesHost.appendChild(el("p", { class: "empty-state", text: "No stored frames were found for this event on disk." }));
      } else {
        // A curation summary that repaints as frames are reviewed, above the
        // strip, so the effect of a verdict is visible without scrolling.
        var summaryHost = el("div", { class: "audit-curation" });
        function paintCuration(sum) {
          clear(summaryHost);
          summaryHost.appendChild(curationView(data.distribution || [], sum || data.review_summary));
        }
        paintCuration(data.review_summary);
        framesHost.appendChild(summaryHost);
        framesHost.appendChild(auditFrameStrip(frames, species, obs.id, paintCuration));
      }
    }).catch(function (e) {
      clear(clipHost);
      clear(framesHost);
      framesHost.appendChild(el("p", { class: "empty-state", text: "Could not load frames: " + e.message }));
    });
  }

  // The expert-curation view: the per-frame species distribution, and what an
  // expert's frame verdicts have done to the trusted set. It never restates a
  // measured number as changed; the measured stats live in auditDerivation above
  // and stay as captured. An 'inaccurate' frame is subtracted here and nowhere
  // else.
  function curationView(distribution, summary) {
    var wrap = el("div", { class: "audit-derivation" });
    wrap.appendChild(el("div", { class: "card-title", text: "Per-frame review" }));

    if (distribution.length) {
      var parts = distribution.map(function (d) { return d.count + " " + d.class_name; });
      wrap.appendChild(el("div", { class: "audit-row" }, [
        el("span", { class: "audit-k", text: "Frames by species" }),
        el("span", { class: "audit-v", text: parts.join(", ") })
      ]));
    }
    if (summary && summary.multiple_candidates) {
      wrap.appendChild(el("p", { class: "form-hint", text:
        "This track was read as more than one species across its frames. If it is one organism the model second-guessed, relabel the whole event above and mark the wrong frames Inaccurate; if two organisms really were present, mark each frame accordingly." }));
    }
    if (summary) {
      var total = summary.total_frames || 0;
      var kept = summary.curated_frame_count != null ? summary.curated_frame_count : total;
      // Frame precision is the standard precision of the per-frame review: of the
      // frames an expert has actually judged, the share marked Accurate, that is
      // accurate / (accurate + inaccurate). It is left uncomputed until at least
      // one frame is judged, rather than shown as a share of frames that includes
      // the unreviewed ones, so it reads as a real precision and not a curation
      // ratio.
      var nAccurate = summary.accurate || 0;
      var nInaccurate = summary.inaccurate || 0;
      var judged = nAccurate + nInaccurate;
      var precision = judged > 0 ? Math.round((nAccurate / judged) * 100) + "%" : "not reviewed";
      wrap.appendChild(el("div", { class: "audit-row" }, [
        el("span", { class: "audit-k", text: "Expert-curated" }),
        el("span", { class: "audit-v", text: kept + " of " + total + " frames kept  (" +
          nInaccurate + " marked inaccurate, " + nAccurate + " confirmed accurate)" })
      ]));
      wrap.appendChild(el("div", { class: "audit-row" }, [
        el("span", { class: "audit-k", text: "Frame precision" }),
        el("span", { class: "audit-v", text: precision +
          (judged > 0 ? "  = " + nAccurate + " accurate / " + judged + " reviewed frames" : "") })
      ]));
    }
    wrap.appendChild(el("p", { class: "form-hint", text:
      "Frame precision is the precision of the per-frame review: of the frames an expert judged, the share marked Accurate. Marking a frame Inaccurate subtracts it from this curated view and from the frame count the longitudinal pass and analytics trust; an event whose every frame is Inaccurate, or one you reject above, is left out of the pass entirely. The measured numbers above never change, so what the model did stays on the record." }));
    return wrap;
  }

  // The two per-frame verdict buttons. A second click on the active verdict
  // clears it, so a frame can return to unreviewed without leaving a false
  // record. The measured frame is never altered; this only appends a verdict.
  function frameReviewButtons(f, obsId, cell, onReviewed, painters) {
    var rowEl = el("div", { class: "frame-review" });
    var accBtn = el("button", { type: "button", class: "frame-review-btn acc", text: "Accurate" });
    var badBtn = el("button", { type: "button", class: "frame-review-btn bad", text: "Inaccurate" });
    function paint() {
      accBtn.classList.toggle("is-on", f.review === "accurate");
      badBtn.classList.toggle("is-on", f.review === "inaccurate");
      accBtn.setAttribute("aria-pressed", f.review === "accurate" ? "true" : "false");
      badBtn.setAttribute("aria-pressed", f.review === "inaccurate" ? "true" : "false");
      cell.classList.toggle("frame-inaccurate", f.review === "inaccurate");
      cell.classList.toggle("frame-accurate", f.review === "accurate");
    }
    // Let a "mark all accurate" action set this frame and repaint it, so the
    // whole strip reflects the bulk verdict without rebuilding.
    if (painters) { painters.push(function () { f.review = "accurate"; paint(); }); }
    // The verdict shows at once and is saved in the background. If the save
    // fails the frame returns to what it was and says why, so the screen never
    // shows a verdict that is not stored. Saves of one frame go out in order.
    var queue = Promise.resolve();
    function send(target) {
      var before = f.review;
      var verdict = (f.review === target) ? "cleared" : target;
      f.review = (verdict === "cleared") ? null : verdict;
      paint();
      var err = cell.querySelector(".frame-review-err");
      if (err) { err.parentNode.removeChild(err); }
      queue = queue.then(function () {
        return apiSend("/detections/" + encodeURIComponent(obsId) + "/frames/" + f.index + "/review", "POST",
          { verdict: verdict }).then(function (res) {
            if (onReviewed) { onReviewed(res.review_summary); }
          }).catch(function (e) {
            f.review = before;
            paint();
            cell.appendChild(el("div", { class: "frame-review-err", text: "Not saved: " + e.message }));
          });
      });
    }
    accBtn.addEventListener("click", function () { send("accurate"); });
    badBtn.addEventListener("click", function () { send("inaccurate"); });
    paint();
    rowEl.appendChild(accBtn);
    rowEl.appendChild(badBtn);
    // The box tool sits on its own line under the two verdicts, so all three
    // controls fit a frame tile however narrow the strip is.
    var boxBtn = el("button", { type: "button", class: "frame-review-btn box-edit", text: "Edit boxes",
      title: "Adjust, remove or add boxes on this frame for training" });
    boxBtn.addEventListener("click", function () { openBoxEditor(obsId, f); });
    rowEl.appendChild(boxBtn);
    return rowEl;
  }

  // The box tool. An expert adjusts the model's box, removes it, or draws a box the
  // model missed with its taxon chosen from the backbone search. Each change is
  // appended as the expert's own record and is used only when building training
  // datasets; the captured frame and the model's box stay on the record unchanged.
  function speciesPicker(placeholder, onChoose) {
    var box = el("div", { class: "correction-search" });
    var input = el("input", { type: "text", class: "correction-input", placeholder: placeholder, "aria-label": placeholder });
    var results = el("div", { class: "correction-results" });
    box.appendChild(input);
    box.appendChild(results);
    var timer = null;
    input.addEventListener("input", function () {
      if (timer) { clearTimeout(timer); }
      var term = input.value.trim();
      if (term.length < 2) { clear(results); return; }
      timer = setTimeout(function () {
        apiGet("/species/search" + query({ q: term })).then(function (data) {
          clear(results);
          if (data.index_available === false) {
            results.appendChild(el("p", { class: "form-hint", text: "The taxonomic index has not been built yet, so a species cannot be chosen." }));
            return;
          }
          (data.results || []).forEach(function (r) {
            var opt = el("button", { type: "button", class: "correction-result",
              text: r.canonical_name + (r.status === "SYNONYM" && r.accepted_name ? ", a synonym of " + r.accepted_name : "") });
            opt.addEventListener("click", function () {
              clear(results);
              input.value = r.accepted_name || r.canonical_name;
              onChoose(r);
            });
            results.appendChild(opt);
          });
          if (!(data.results || []).length) { results.appendChild(el("p", { class: "form-hint", text: "No matching taxon in the shipped backbone." })); }
        }).catch(function (e) { clear(results); results.appendChild(el("p", { class: "form-hint", text: "Species search failed: " + e.message })); });
      }, 150);
    });
    return box;
  }

  function openBoxEditor(obsId, frame) {
    var overlay = el("div", { class: "audit-modal" });
    var panel = el("div", { class: "audit-panel box-editor" });
    function close() { if (overlay.parentNode) { overlay.parentNode.removeChild(overlay); } document.removeEventListener("keydown", onKey); }
    function onKey(e) { if (e.key === "Escape") { close(); } }
    document.addEventListener("keydown", onKey);
    overlay.addEventListener("click", function (e) { if (e.target === overlay) { close(); } });
    var closeBtn = el("button", { type: "button", class: "audit-close", "aria-label": "Close", text: "\u00d7" });
    closeBtn.addEventListener("click", close);
    panel.appendChild(closeBtn);
    panel.appendChild(el("div", { class: "audit-title", text: "Boxes on frame " + frame.index }));
    panel.appendChild(el("p", { class: "form-hint", text:
      "Changes here are your own boxes for training models. The captured frame and the model's box stay on the record as they were." }));
    var stage = el("div", { class: "box-stage" });
    var img = el("img", { class: "box-image", src: API + "/media" + query({ path: frame.path }), alt: "Frame " + frame.index });
    var svg = svgEl("svg", { class: "box-overlay", preserveAspectRatio: "none" });
    stage.appendChild(img);
    stage.appendChild(svg);
    panel.appendChild(stage);
    var list = el("div", { class: "box-list" });
    var status = el("p", { class: "form-message", role: "status" });
    var tools = el("div", { class: "form-actions" });
    panel.appendChild(tools);
    panel.appendChild(list);
    panel.appendChild(status);
    overlay.appendChild(panel);
    document.body.appendChild(overlay);

    var state = null;
    var drawing = null;  // { box_key or null, action, gbif_usage_key }
    var url = "/detections/" + encodeURIComponent(obsId) + "/frames/" + frame.index + "/boxes";

    function current() {
      var out = [];
      if (!state) { return out; }
      var byKey = {};
      (state.corrections || []).forEach(function (r) { byKey[r.box_key] = r; });
      if (state.model_box) {
        var m = byKey.model;
        out.push({ key: "model", label: "The model's box" + (frame.class_name ? ", " + frame.class_name : ""),
          xyxy: m && m.action === "adjust" ? [m.x1, m.y1, m.x2, m.y2] : state.model_box,
          state: m ? m.action : null });
      }
      Object.keys(byKey).forEach(function (k) {
        var r = byKey[k];
        if (k === "model" || r.action !== "add") { return; }
        out.push({ key: k, label: "Your box, " + (r.corrected_scientific_name || "unnamed"), xyxy: [r.x1, r.y1, r.x2, r.y2], state: "add" });
      });
      return out;
    }

    function paint() {
      while (svg.firstChild) { svg.removeChild(svg.firstChild); }
      clear(list);
      if (!state) { return; }
      svg.setAttribute("viewBox", "0 0 " + state.frame_width + " " + state.frame_height);
      current().forEach(function (b, i) {
        var removed = b.state === "remove";
        svg.appendChild(svgEl("rect", { x: b.xyxy[0], y: b.xyxy[1], width: b.xyxy[2] - b.xyxy[0], height: b.xyxy[3] - b.xyxy[1],
          "vector-effect": "non-scaling-stroke",
          style: "fill: none; stroke: " + (b.key === "model" ? "var(--series-1)" : "var(--series-2)") + "; stroke-width: 2;" +
            (removed ? " stroke-dasharray: 4 4; opacity: 0.6;" : "") }));
        var row = el("div", { class: "box-row" }, [el("span", { text: b.label + (removed ? ", removed by you" : b.state === "adjust" ? ", adjusted by you" : "") })]);
        if (!removed) {
          var adj = el("button", { type: "button", class: "btn btn-small", text: "Redraw" });
          adj.addEventListener("click", function () { startDraw({ box_key: b.key, action: "adjust" }, "Drag across the frame to draw the box again."); });
          var rem = el("button", { type: "button", class: "btn btn-small", text: "Remove" });
          rem.addEventListener("click", function () { send({ action: "remove", box_key: b.key }); });
          row.appendChild(adj);
          row.appendChild(rem);
        }
        if (b.state) {
          var undo = el("button", { type: "button", class: "btn btn-small", text: b.key === "model" ? "Use the model's box again" : "Delete your box" });
          undo.addEventListener("click", function () { send({ action: "cleared", box_key: b.key }); });
          row.appendChild(undo);
        }
        list.appendChild(row);
      });
      if (!current().length) { list.appendChild(el("p", { class: "form-hint", text: "This frame has no box yet." })); }
    }

    function send(body) {
      status.textContent = "Saving.";
      return apiSend(url, "POST", body).then(function (res) {
        state.corrections = res.corrections;
        status.textContent = "Saved.";
        paint();
      }).catch(function (e) { status.textContent = "Could not save: " + e.message; });
    }

    function startDraw(spec, hint) {
      drawing = spec;
      stage.classList.add("is-drawing");
      status.textContent = hint;
    }

    function point(e) {
      var r = svg.getBoundingClientRect();
      var x = (e.clientX - r.left) / r.width * state.frame_width;
      var y = (e.clientY - r.top) / r.height * state.frame_height;
      return [Math.max(0, Math.min(state.frame_width, x)), Math.max(0, Math.min(state.frame_height, y))];
    }
    var start = null;
    var ghost = null;
    svg.addEventListener("pointerdown", function (e) {
      if (!drawing || !state) { return; }
      start = point(e);
      ghost = svgEl("rect", { "vector-effect": "non-scaling-stroke", style: "fill: none; stroke: var(--text); stroke-width: 2; stroke-dasharray: 3 3;" });
      svg.appendChild(ghost);
      svg.setPointerCapture(e.pointerId);
    });
    svg.addEventListener("pointermove", function (e) {
      if (!start || !ghost) { return; }
      var p = point(e);
      ghost.setAttribute("x", Math.min(start[0], p[0])); ghost.setAttribute("y", Math.min(start[1], p[1]));
      ghost.setAttribute("width", Math.abs(p[0] - start[0])); ghost.setAttribute("height", Math.abs(p[1] - start[1]));
    });
    svg.addEventListener("pointerup", function (e) {
      if (!start || !drawing) { return; }
      var p = point(e);
      var xyxy = [Math.min(start[0], p[0]), Math.min(start[1], p[1]), Math.max(start[0], p[0]), Math.max(start[1], p[1])]
        .map(function (v) { return Math.round(v * 10) / 10; });
      start = null;
      if (ghost && ghost.parentNode) { ghost.parentNode.removeChild(ghost); }
      ghost = null;
      if (xyxy[2] - xyxy[0] < 2 || xyxy[3] - xyxy[1] < 2) { status.textContent = "That box is too small. Drag across the animal."; return; }
      var body = { action: drawing.action, xyxy: xyxy };
      if (drawing.box_key) { body.box_key = drawing.box_key; }
      if (drawing.gbif_usage_key) { body.gbif_usage_key = drawing.gbif_usage_key; }
      drawing = null;
      stage.classList.remove("is-drawing");
      send(body);
    });

    var addBtn = el("button", { type: "button", class: "btn", text: "Draw a box the model missed" });
    var pickerHost = el("div");
    addBtn.addEventListener("click", function () {
      clear(pickerHost);
      pickerHost.appendChild(speciesPicker("Taxon of the new box, at least two letters", function (r) {
        clear(pickerHost);
        startDraw({ action: "add", gbif_usage_key: r.usage_key }, "Now drag across the frame to draw the box for " + (r.accepted_name || r.canonical_name) + ".");
      }));
    });
    tools.appendChild(addBtn);
    panel.insertBefore(pickerHost, list);

    apiGet(url).then(function (res) { state = res; paint(); })
      .catch(function (e) { status.textContent = "Could not read the boxes: " + e.message; });
  }

  // Model trust, an inferred reliability score for a single detection. It is the
  // detection evidence D (the same quantity salience uses) times the model's
  // expert-judged accuracy for the species it called. It is distinct from the
  // per-frame "Frame precision" in the curation view below, which is the share of
  // reviewed frames marked accurate. It is never a measurement, so it is always shown
  // labelled as inference and tagged with the model it belongs to. When the
  // species has no expert reviews under that model it is not computable, and it
  // says "not yet rated" rather than showing a false number. (The response field
  // is still named event_trust internally.)
  function eventTrustText(et) {
    if (!et) { return null; }
    if (et.multiple_species) {
      var names = (et.species_labels || []).join(", ");
      return "multiple species" + (names ? " (" + names + ")" : "") +
        "  -  a single score would represent only one; review each species to rate them (inferred)";
    }
    if (et.computable) {
      return fmtNum(et.value, 2) + "  = detection evidence " + fmtNum(et.detection_evidence, 2) +
        " × accuracy " + fmtNum(et.accuracy, 2) + " for " + (et.species_label || "this species") +
        "  (model " + (et.model_version || "version not recorded") + ", inferred)";
    }
    return "not yet rated  (" + (et.reason || "not computable") + ", inferred)";
  }

  function eventTrustAuditRow(et) {
    if (!et) { return null; }
    return el("div", { class: "audit-row" }, [
      el("span", { class: "audit-k", text: "Model trust" }),
      el("span", { class: "audit-v", text: eventTrustText(et) })
    ]);
  }

  // The compact chip shown on a Detections or Audio card. Computable trust reads
  // as a value; an unrated event reads plainly as such, muted, never as a zero.
  // The full derivation is carried in the title so a hover discloses the model.
  function eventTrustChip(et) {
    if (!et) { return null; }
    if (et.multiple_species) {
      var multi = el("span", { class: "trust-chip muted", text: "model trust: multiple species" });
      multi.title = et.reason || "more than one species in this event";
      return multi;
    }
    if (et.computable) {
      var chip = el("span", { class: "trust-chip", text: "model trust " + fmtNum(et.value, 2) });
      chip.title = "Inferred: detection evidence " + fmtNum(et.detection_evidence, 2) +
        " × accuracy " + fmtNum(et.accuracy, 2) + " for " + (et.species_label || "this species") +
        " under model " + (et.model_version || "version not recorded");
      return chip;
    }
    var muted = el("span", { class: "trust-chip muted", text: "model trust: not yet rated" });
    muted.title = et.reason || "not yet computable";
    return muted;
  }

  function auditDerivation(obs, frames) {
    var wrap = el("div", { class: "audit-derivation" });
    var n = frames.length;
    var confs = frames.map(function (f) { return Number(f.confidence) || 0; });
    var maxConf = confs.length ? Math.max.apply(null, confs) : null;
    var times = frames.map(function (f) { return f.captured_at; }).filter(Boolean);
    function row(label, value, ok) {
      var v = el("span", { class: "audit-v", text: value });
      if (ok === true) { v.appendChild(el("span", { class: "audit-ok", text: "  matches" })); }
      return el("div", { class: "audit-row" }, [el("span", { class: "audit-k", text: label }), v]);
    }
    wrap.appendChild(el("div", { class: "card-title", text: "How these numbers were derived" }));
    wrap.appendChild(row("Tracked across", n + " frames  (= " + n + " saved frames below)",
      obs.frame_count != null && Number(obs.frame_count) === n));
    if (times.length >= 2) {
      var t0 = new Date(times[0]).getTime(), t1 = new Date(times[times.length - 1]).getTime();
      var secs = (t1 - t0) / 1000;
      wrap.appendChild(row("Duration", secs.toFixed(1) + " s  (last frame " + fmtTime(times[times.length - 1]) +
        " − first frame " + fmtTime(times[0]) + ")"));
    }
    if (maxConf != null) {
      wrap.appendChild(row("Confidence", Math.round(maxConf * 100) + "%  (highest of the " + n + " per-frame values)"));
    }
    wrap.appendChild(row("Salience", fmtNum(obs.salience_provisional, 2) +
      "  = D · (0.5·N + 0.5·R), Shannon-surprisal novelty & rarity (docs/salience.md)"));
    var etRow = eventTrustAuditRow(obs.event_trust);
    if (etRow) { wrap.appendChild(etRow); }
    wrap.appendChild(el("p", { class: "form-hint", text:
      "Each frame below is a saved detection with its own confidence and box, so the frame count and the true duration are directly verifiable. Confidence is the peak across frames; salience is computed from the whole record at capture. Model trust is inferred, not measured: it multiplies the detection evidence by this model's expert-judged accuracy for the species, and it never changes a stored value. It is a different quantity from the per-frame Frame precision in the curation section." }));
    return wrap;
  }

  function auditFrameStrip(frames, caption, obsId, onReviewed) {
    var wrap = el("div", { class: "audit-strip-wrap" });
    var painters = [];
    // The caption doubles as a control: a "mark all Accurate" link lets a
    // reviewer accept the whole event at once and then only mark the few wrong
    // frames Inaccurate (a later per-frame verdict wins). It reads as plain text
    // set apart from the buttons, per the review layout.
    var cap = el("div", { class: "card-note" }, [
      el("span", { text: frames.length + " frames · scroll to review · click a frame to enlarge · mark each Accurate or Inaccurate · " })
    ]);
    var markAll = el("span", { class: "link-inline", text: "mark all Accurate", role: "button", tabindex: "0" });
    function doMarkAll() {
      if (!obsId || !frames.length) { return; }
      if (!window.confirm("Mark all " + frames.length + " frames as accurate? You can still mark individual frames Inaccurate afterward.")) { return; }
      markAll.textContent = "marking all accurate...";
      apiSend("/detections/" + encodeURIComponent(obsId) + "/frames/review-all", "POST", { verdict: "accurate" })
        .then(function (res) {
          painters.forEach(function (fn) { fn(); });
          if (onReviewed) { onReviewed(res.review_summary); }
          markAll.textContent = "all marked Accurate";
        })
        .catch(function (e) { markAll.textContent = "could not mark all: " + e.message; });
    }
    markAll.addEventListener("click", doMarkAll);
    markAll.addEventListener("keydown", function (e) { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); doMarkAll(); } });
    if (obsId && frames.length) { cap.appendChild(markAll); }
    wrap.appendChild(cap);
    var strip = el("div", { class: "audit-strip" });
    function addCell(f) {
      var src = API + "/media" + query({ path: f.path });
      var boxes = (f.bbox_w != null) ? [{
        bbox_x: f.bbox_x, bbox_y: f.bbox_y, bbox_w: f.bbox_w, bbox_h: f.bbox_h,
        confidence: f.confidence, common_name: f.class_name
      }] : [];
      var cap = caption + " · frame " + f.index;
      var cell = el("div", { class: "audit-cell" });
      var fw = el("div", { class: "detection-frame-wrap audit-thumb-wrap" });
      var img = el("img", { class: "detection-frame", src: src, alt: cap, loading: "lazy" });
      img.addEventListener("click", function () { openLightbox(src, cap, boxes); });
      fw.appendChild(img);
      withBoxes(fw, img, boxes);
      cell.appendChild(fw);
      cell.appendChild(el("div", { class: "audit-cell-meta", text: "#" + f.index +
        (f.confidence != null ? "  ·  " + Math.round(Number(f.confidence) * 100) + "%" : "") +
        (f.class_name ? "  ·  " + f.class_name : "") }));
      if (obsId != null && f.index != null) {
        cell.appendChild(frameReviewButtons(f, obsId, cell, onReviewed, painters));
      }
      strip.appendChild(cell);
    }
    // Every frame is placed at once and each holds its space before its image
    // arrives, so the browser fetches only the frames scrolled into view.
    frames.forEach(addCell);
    wrap.appendChild(strip);
    return wrap;
  }

  // ----------------------------------------------------------------------
  // 4. Application state
  // ----------------------------------------------------------------------

  var state = {
    stations: [],
    stationId: store(STORE.station) || "",
    serverTimezone: null,
    activePanel: null,
    pollTimer: null
  };

  // Per-list-panel state. Detections and Audio share the same machinery (a
  // species filter, a paged window, and a multi-select delete mode) but each
  // keeps its own slice so switching tabs never carries one panel's filter,
  // page, or selection into the other. Each context also names the endpoints it
  // reads and the loader that redraws it, so the shared helpers stay generic.
  //   speciesFilter : the chosen species (server-side filter)
  //   ids           : the ids currently shown, so Select all knows its scope
  //   selecting     : whether the delete selection mode is on
  //   selection     : the set of ids ticked for deletion
  //   pageSize      : page size (PAGE_ALL = every match)
  //   pageOffset    : current offset
  //   sig           : a signature so changing filters resets to page one while a
  //                   plain page turn does not
  //   stationId     : this panel's own station choice, so Detections and Audio
  //                   can sit on different stations at the same time. It starts
  //                   at every station and is remembered per panel.
  function makeListCtx(opts) {
    return {
      stationId: store(opts.stationStoreKey) || "",
      stationStoreKey: opts.stationStoreKey,
      speciesFilter: "", modelFilter: "", ids: [], selecting: false, selection: {},
      pageSize: 100, pageOffset: 0, sig: null,
      listEndpoint: opts.listEndpoint,
      speciesEndpoint: opts.speciesEndpoint,
      modelsEndpoint: opts.modelsEndpoint,
      deleteEndpoint: opts.deleteEndpoint,
      unit: opts.unit,
      reload: opts.reload
    };
  }
  state.det = makeListCtx({
    listEndpoint: "/detections", speciesEndpoint: "/detections/species", modelsEndpoint: "/detections/models",
    deleteEndpoint: "/detections/delete", unit: "detection",
    stationStoreKey: STORE.stationDetections,
    reload: function () { loaders.detections(); }
  });
  state.aud = makeListCtx({
    listEndpoint: "/audio", speciesEndpoint: "/audio/species", modelsEndpoint: "/audio/models",
    deleteEndpoint: "/detections/delete", unit: "acoustic detection",
    stationStoreKey: STORE.stationAudio,
    reload: function () { loaders.audio(); }
  });

  // ----------------------------------------------------------------------
  // 5. Theme control
  // ----------------------------------------------------------------------

  function currentTheme() {
    return document.documentElement.getAttribute("data-theme") || DEFAULT_THEME;
  }

  // Apply a theme to the page and remember it. By default the choice is also
  // saved on the hub so it survives a restart; pass { persist: false } for a
  // programmatic apply (startup, or echoing a value just read from the hub) that
  // should not write back.
  function applyTheme(name, opts) {
    if (!THEMES[name]) { name = DEFAULT_THEME; }
    document.documentElement.setAttribute("data-theme", name);
    store(STORE.theme, name);
    if (THEMES[name].mode === "dark") { store(STORE.lastDark, name); }
    else { store(STORE.lastLight, name); }
    var picker = $("#appearance-theme");
    if (picker) { picker.value = name; }
    if (!opts || opts.persist !== false) { persistTheme(); }
  }

  // Remember the theme on the hub, not just in this browser, so the choice is the
  // same the next time Audtheia is opened and on any device that opens it. A hub
  // that is a field node, or one that cannot be reached, keeps only the browser
  // copy and simply does not persist, so the choice is never lost either way.
  function persistTheme() {
    var changes = [
      { scope: "global", field: "ui_theme", value: currentTheme() },
      { scope: "global", field: "ui_last_dark", value: store(STORE.lastDark) || null },
      { scope: "global", field: "ui_last_light", value: store(STORE.lastLight) || null }
    ];
    apiSend("/settings/update", "POST", { changes: changes }).catch(function () { /* the browser copy still holds the choice */ });
  }

  function toggleMode() {
    var mode = THEMES[currentTheme()].mode;
    if (mode === "dark") { applyTheme(store(STORE.lastLight) || "forest"); }
    else { applyTheme(store(STORE.lastDark) || "ocean"); }
  }

  function initTheme() {
    // Apply the browser's remembered choice at once and without saving, so the
    // interface never flashes a default before a preference loads.
    applyTheme(store(STORE.theme) || currentTheme() || DEFAULT_THEME, { persist: false });
    var toggle = $("[data-theme-toggle]");
    if (toggle) { toggle.addEventListener("click", toggleMode); }
    loadServerTheme();
  }

  // Prefer the theme saved on the hub when there is one, so a fresh browser or a
  // second device opens with the same look. The server value, when present, is
  // applied without saving it straight back.
  function loadServerTheme() {
    apiGet("/settings").then(function (s) {
      var ui = (s.config && s.config.ui) || {};
      if (ui.last_dark && THEMES[ui.last_dark]) { store(STORE.lastDark, ui.last_dark); }
      if (ui.last_light && THEMES[ui.last_light]) { store(STORE.lastLight, ui.last_light); }
      if (ui.theme && THEMES[ui.theme] && ui.theme !== currentTheme()) {
        applyTheme(ui.theme, { persist: false });
      }
    }).catch(function () { /* offline or no saved theme: the browser copy stands */ });
  }

  // ----------------------------------------------------------------------
  // 6. Connection status
  // ----------------------------------------------------------------------

  function refreshHealth() {
    var pill = $("[data-connection-status]");
    apiGet("/health").then(function (h) {
      state.serverTimezone = h.timezone_display || state.serverTimezone;
      if (pill) {
        pill.setAttribute("data-connection-status", "online");
        $(".status-text", pill).textContent = "Online";
      }
    }).catch(function () {
      if (pill) {
        pill.setAttribute("data-connection-status", "offline");
        $(".status-text", pill).textContent = "Offline";
      }
    });
  }

  // ----------------------------------------------------------------------
  // 7. Router
  // ----------------------------------------------------------------------

  var loaders = {};

  function stopPolling() {
    if (state.pollTimer) { window.clearInterval(state.pollTimer); state.pollTimer = null; }
    // The longitudinal pass keeps its own small timer; leaving the panel stops it.
    if (state.dreamTimer) { window.clearTimeout(state.dreamTimer); state.dreamTimer = null; }
  }

  // The live views (detections, the longitudinal status) re-read on the poll;
  // the reference views load once when opened.
  // Brain is deliberately not a live panel. It is reference and status, and
  // rebuilding all of it every few seconds threw the reader back to the top of
  // the page and flickered. The one part that genuinely changes while you watch,
  // the longitudinal pass, refreshes itself in place while a pass is running.
  var LIVE_PANELS = { detections: true, audio: true, analytics: true, sensors: true };

  function activatePanel(name) {
    if (!loaders[name]) { name = "detections"; }
    state.activePanel = name;
    store(STORE.panel, name);

    $all(".panel").forEach(function (p) { p.hidden = p.getAttribute("data-panel") !== name; });
    $all(".nav-item").forEach(function (b) {
      if (b.getAttribute("data-panel") === name) { b.setAttribute("aria-current", "page"); }
      else { b.removeAttribute("aria-current"); }
    });
    var titleEl = $("[data-view-title]");
    var btn = $('.nav-item[data-panel="' + name + '"]');
    if (titleEl && btn) { titleEl.textContent = $(".nav-label", btn).textContent; }

    stopPolling();
    loaders[name]();
    if (LIVE_PANELS[name]) {
      state.pollTimer = window.setInterval(function () {
        // Rebuilding the list while a clip is playing would tear out the <audio>
        // element and stop it, so a live refresh waits until nothing is playing.
        var playing = Array.prototype.some.call(
          document.querySelectorAll("audio"),
          function (a) { return !a.paused && !a.ended; }
        );
        if (playing) { return; }
        // A slow read is not stacked with another, and nothing is re-read while
        // a delete is being carried out.
        var listCtx = name === "detections" ? state.det : (name === "audio" ? state.aud : null);
        if (listCtx && (listCtx.inflight > 0 || listCtx.deleting)) { return; }
        loaders[name]();
      }, POLL_INTERVAL_MS);
    }
  }

  // Brain is a reference panel and deliberately does not poll, so its sub-panels
  // are re-read whenever their pill is selected. That way an expert correction
  // made on Detections or Audio is reflected in the audit the moment the reader
  // returns to it, without a separate refresh control that would be ambiguous
  // among three pills. The reload is skipped unless Brain is the active panel, so
  // restoring a stored pill at startup does not fetch a hidden panel's data.
  var SUBPANEL_LOADERS = {
    "brain-models": function () { loadBrainModels(); },
    "brain-learning": function () { loadBrainLearning(); },
    "brain-skills": function () { loadBrainSkills(); },
    "train-dataset": function () { loadTrainDataset(); },
    "train-train": function () { loadTrainSetup(); },
    "train-runs": function () { loadTrainRuns(); },
    "train-results": function () { loadTrainResults(); },
    "train-models": function () { loadTrainModels(); }
  };

  // Each panel with sub-panels keeps its own choice. Brain keeps the original
  // storage key, so a choice remembered before the Train tab existed still works.
  function subpanelStoreKey(owner) {
    return owner === "brain" ? STORE.subpanel : STORE.subpanel + "." + owner;
  }

  // A sub-panel belongs to the panel that contains it, and choosing one only
  // touches that panel's own sub-panels, so opening a sub-panel in one panel
  // can never hide another panel's content.
  function activateSubpanel(name) {
    var target = $('.subpanel[data-subpanel="' + name + '"]');
    if (!target) { return; }
    var panel = target.closest(".panel");
    var owner = panel.getAttribute("data-panel");
    $all(".subpanel", panel).forEach(function (p) { p.hidden = p.getAttribute("data-subpanel") !== name; });
    $all(".subnav-item", panel).forEach(function (b) {
      if (b.getAttribute("data-subpanel") === name) { b.setAttribute("aria-current", "page"); }
      else { b.removeAttribute("aria-current"); }
    });
    store(subpanelStoreKey(owner), name);
    var reload = SUBPANEL_LOADERS[name];
    if (reload && state.activePanel === owner) { reload(); }
  }

  function initRouter() {
    $all(".nav-item").forEach(function (b) {
      b.addEventListener("click", function () { activatePanel(b.getAttribute("data-panel")); });
    });
    $all(".subnav-item").forEach(function (b) {
      b.addEventListener("click", function () { activateSubpanel(b.getAttribute("data-subpanel")); });
    });
  }

  // ----------------------------------------------------------------------
  // 8. Panel loaders
  // ----------------------------------------------------------------------

  // Detections: live event cards, each showing provenance, quality state, and
  // the desktop verification verdict when present.
  loaders.detections = function () {
    var ctx = state.det;
    var host = region("detections-list");
    var filters = region("detections-filters");
    if (filters && !filters.hasChildNodes()) {
      var dock = toolbarDock(filters);
      filters.appendChild(filterBar(loaders.detections, { species: true, ctx: ctx }));
      filters.appendChild(captureSourceControl("video", loaders.detections, dock));
      filters.appendChild(captureRunControl("video", loaders.detections, dock));
      filters.appendChild(deleteControl(ctx, dock));
    }
    // Reset to the first page whenever the station, species, or page size
    // changes; a plain page turn (prev/next) keeps the same signature.
    var sig = ctx.stationId + "|" + ctx.speciesFilter + "|" + ctx.modelFilter + "|" + ctx.pageSize;
    if (sig !== ctx.sig) { ctx.pageOffset = 0; ctx.sig = sig; }
    apiGet(ctx.modelsEndpoint + query({ station_id: ctx.stationId }))
      .then(function (list) { populateModels(ctx, list || []); })
      .catch(function () {});

    // Fill the species dropdown from the full server-side list (every recorded
    // species), not just the current page.
    apiGet(ctx.speciesEndpoint + query({ station_id: ctx.stationId }))
      .then(function (list) { populateSpecies(ctx, list || []); })
      .catch(function () {});

    fetchListPage(ctx, host, {
      station_id: ctx.stationId,
      species: ctx.speciesFilter,
      model: ctx.modelFilter,
      limit: ctx.pageSize,
      offset: ctx.pageOffset
    }, function (resp) {
      clear(host);
      var rows = (resp && resp.items) || [];
      var total = (resp && resp.total) || 0;
      ctx.ids = rows.map(function (obs) { return obs.id; });

      if (!rows.length) {
        setState(host, "empty-state", (ctx.speciesFilter || ctx.stationId)
          ? "No detections match these filters."
          : "No detections yet. Use Set capture source to run desktop detection, or connect a Pi under Settings, Stations.");
        updateDeleteUI(ctx);
        return;
      }

      var grid = el("div", { class: "card-grid" + (ctx.selecting ? " selecting" : "") });
      rows.forEach(function (obs) {
        var v = obs.verification;
        var view = obs.verification_view;
        var species = (obs.vision_detections || []).map(identityName).join(", ") || "no resolved taxon";
        var badges = provenanceBadges(obs.data_source, obs.qc_state);
        badges.push(verificationBadge(view, v));
        if (hasUnresolved(obs.vision_detections)) { badges.push(badge("unresolved label", "muted")); }
        correctionBadges(obs).forEach(function (b) { badges.push(b); });
        var meta = [
          obs.event_name || obs.id,
          fmtTime(obs.first_seen),
          "trigger: " + (obs.trigger_source || "unknown")
        ].join(" · ");
        var card = el("article", { class: "card" });

        if (ctx.selecting) { attachSelectCheckbox(ctx, obs, card); }

        if (obs.representative_frame) {
          card.appendChild(detectionFrame(obs.representative_frame, species, obs.vision_detections,
            (function (o) { return function () { openFrameAudit(o, ctx.reload); }; })(obs)));
          card.appendChild(el("div", { class: "frame-note", text: "highest-confidence frame of this event" }));
        }
        card.appendChild(el("div", { class: "card-meta", text: meta }));
        card.appendChild(el("div", { class: "card-title", text: displaySpecies(obs, species) }));
        var ran = view && (view.state === "verified" || view.state === "not_verified") && v && v.rfdetr_version;
        card.appendChild(modelLine([["Screened by", obs.screening_model_version]].concat(ran
          ? [["Desktop verification by", v.rfdetr_version]] : [])));
        card.appendChild(el("div", { class: "card-stats", text:
          "tracked across " + fmtNum(obs.frame_count) + " frames" +
          "  ·  " + fmtNum(obs.duration, 1) + "s" +
          "  ·  " + displayConfidence(obs, obs.screening_confidence) +
          "  ·  salience " + fmtNum(obs.salience_provisional, 2) }));
        var trustChip = eventTrustChip(obs.event_trust);
        if (trustChip) { card.appendChild(el("div", { class: "card-trust" }, [trustChip])); }
        card.appendChild(el("div", { class: "badge-row" }, badges));
        grid.appendChild(card);
      });
      host.appendChild(grid);
      host.appendChild(pager(ctx, total));
      updateDeleteUI(ctx);
    }, "Could not load detections: ");
  };

  // Fetch one page of a list and redraw it only when it changed. Detections and
  // Audio re-read every few seconds; redrawing unchanged cards rebuilt every
  // image, box label and audio player, so labels flickered, players reset to
  // 0:00, and the page lost its height for a moment and threw the scroll. A
  // response that a newer request or a delete has overtaken is dropped, so it
  // cannot paint an event that no longer exists, and the list keeps its height
  // while it is redrawn.
  function fetchListPage(ctx, host, params, render, failText) {
    var seq = (ctx.seq = (ctx.seq || 0) + 1);
    ctx.inflight = (ctx.inflight || 0) + 1;
    apiGet(ctx.listEndpoint + query(params)).then(function (resp) {
      if (seq !== ctx.seq) { return; }
      var key = JSON.stringify([params, resp, !!ctx.selecting, ctx.selection]);
      if (key === ctx.lastKey && host.hasChildNodes()) { return; }
      ctx.lastKey = key;
      var held = host.offsetHeight;
      if (held) { host.style.minHeight = held + "px"; }
      try { render(resp); } finally { host.style.minHeight = ""; }
    }).catch(function (e) {
      if (seq !== ctx.seq) { return; }
      ctx.lastKey = null;
      setState(host, "empty-state", failText + e.message);
    }).then(function () { ctx.inflight -= 1; });
  }

  // Make the next list read count as new, and drop any read already on its way.
  function invalidateList(ctx) {
    ctx.seq = (ctx.seq || 0) + 1;
    ctx.lastKey = null;
  }

  // The bottom-of-list pager: a page-size selector (20/40/80/100/200/All), a
  // "start–end of total" readout, and Prev/Next. Changing the size or turning a
  // page re-runs the panel's loader, which fetches just that page from the
  // server. Shared by Detections and Audio through the panel context.
  function pager(ctx, total) {
    var wrap = el("div", { class: "pager" });
    var isAll = ctx.pageSize >= PAGE_ALL;
    var size = ctx.pageSize;
    var start = total === 0 ? 0 : ctx.pageOffset + 1;
    var end = isAll ? total : Math.min(ctx.pageOffset + size, total);

    var sizeSel = el("select", { class: "pager-size", "aria-label": "Items per page" });
    [20, 40, 80, 100, 200].forEach(function (n) {
      var o = el("option", { value: String(n), text: String(n) });
      if (!isAll && n === size) { o.selected = true; }
      sizeSel.appendChild(o);
    });
    var allOpt = el("option", { value: "all", text: "All" });
    if (isAll) { allOpt.selected = true; }
    sizeSel.appendChild(allOpt);
    sizeSel.addEventListener("change", function () {
      ctx.pageSize = sizeSel.value === "all" ? PAGE_ALL : parseInt(sizeSel.value, 10);
      ctx.reload();
    });
    wrap.appendChild(el("label", { class: "filter-field" }, [el("span", { text: "Per page" }), sizeSel]));

    wrap.appendChild(el("span", { class: "pager-info", text: total ? (start + "–" + end + " of " + total) : "0 of 0" }));

    var prev = el("button", { type: "button", class: "btn btn-small", text: "Prev" });
    prev.disabled = isAll || ctx.pageOffset <= 0;
    prev.addEventListener("click", function () {
      ctx.pageOffset = Math.max(0, ctx.pageOffset - size);
      ctx.reload();
    });
    var next = el("button", { type: "button", class: "btn btn-small", text: "Next" });
    next.disabled = isAll || end >= total;
    next.addEventListener("click", function () {
      ctx.pageOffset = ctx.pageOffset + size;
      ctx.reload();
    });
    wrap.appendChild(prev);
    wrap.appendChild(next);
    return wrap;
  }

  // Audio: acoustic detections tied to events, with the true clip duration.
  // Mirrors Detections (a station + species filter, a paged window, multi-select
  // delete, and an audit view) over its own panel context so the two never mix.
  loaders.audio = function () {
    var ctx = state.aud;
    var host = region("audio-list");
    var filters = region("audio-filters");
    if (filters && !filters.hasChildNodes()) {
      var dock = toolbarDock(filters);
      filters.appendChild(filterBar(loaders.audio, { species: true, ctx: ctx }));
      filters.appendChild(captureSourceControl("audio", loaders.audio, dock));
      filters.appendChild(captureRunControl("audio", loaders.audio, dock));
      filters.appendChild(deleteControl(ctx, dock));
    }
    var sig = ctx.stationId + "|" + ctx.speciesFilter + "|" + ctx.modelFilter + "|" + ctx.pageSize;
    if (sig !== ctx.sig) { ctx.pageOffset = 0; ctx.sig = sig; }
    apiGet(ctx.modelsEndpoint + query({ station_id: ctx.stationId }))
      .then(function (list) { populateModels(ctx, list || []); })
      .catch(function () {});

    apiGet(ctx.speciesEndpoint + query({ station_id: ctx.stationId }))
      .then(function (list) { populateSpecies(ctx, list || []); })
      .catch(function () {});

    fetchListPage(ctx, host, {
      station_id: ctx.stationId,
      species: ctx.speciesFilter,
      model: ctx.modelFilter,
      limit: ctx.pageSize,
      offset: ctx.pageOffset
    }, function (resp) {
      clear(host);
      var rows = (resp && resp.items) || [];
      var total = (resp && resp.total) || 0;
      ctx.ids = rows.map(function (obs) { return obs.id; });

      if (!rows.length) {
        setState(host, "empty-state", (ctx.speciesFilter || ctx.stationId)
          ? "No acoustic detections match these filters."
          : "No acoustic detections yet. Set an audio source, or connect a Pi with a microphone or hydrophone.");
        updateDeleteUI(ctx);
        return;
      }

      var grid = el("div", { class: "card-grid" + (ctx.selecting ? " selecting" : "") });
      rows.forEach(function (a) {
        var species = (a.audio_detections || []).map(identityName).join(", ") || "unclassified sound";
        var badges = provenanceBadges(a.data_source, a.qc_state);
        var av = a.verification;
        badges.push(verificationBadge(a.verification_view, av));
        if (hasUnresolved(a.audio_detections)) { badges.push(badge("unresolved label", "muted")); }
        correctionBadges(a).forEach(function (b) { badges.push(b); });
        var aConfs = (a.audio_detections || [])
          .map(function (d) { return Number(d.confidence); })
          .filter(function (x) { return !isNaN(x); });
        var aPeak = aConfs.length ? Math.max.apply(null, aConfs) : null;
        var card = el("article", { class: "card audio-card" });

        if (ctx.selecting) { attachSelectCheckbox(ctx, a, card); }

        // The head (meta, species, stats, badges) opens the audio audit; the
        // player below stays outside it so pressing play never opens the modal.
        var head = el("div", { class: "audio-open", role: "button", tabindex: "0",
          "aria-label": "Open audit for this acoustic detection" });
        head.appendChild(el("div", { class: "card-meta", text: (a.event_name || a.id) + " · " + fmtTime(a.first_seen) }));
        head.appendChild(el("div", { class: "card-title", text: displaySpecies(a, species) }));
        head.appendChild(modelLine([["Heard by", a.acoustic_model_version]]));
        head.appendChild(el("div", { class: "card-stats", text:
          "true duration: " + fmtNum(a.audio_true_duration_seconds, 1) + "s" +
          (a.audio_capped ? " (stored clip capped)" : "") +
          "  ·  " + displayConfidence(a, aPeak) +
          "  ·  salience " + fmtNum(a.salience_provisional, 2) }));
        var audioTrustChip = eventTrustChip(a.event_trust);
        if (audioTrustChip) { head.appendChild(el("div", { class: "card-trust" }, [audioTrustChip])); }
        head.appendChild(el("div", { class: "badge-row" }, badges));
        (function (obs) {
          head.addEventListener("click", function () { openAudioAudit(obs, ctx.reload); });
          head.addEventListener("keydown", function (e) {
            if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openAudioAudit(obs, ctx.reload); }
          });
        })(a);
        card.appendChild(head);

        if (a.audio_clip_path) {
          card.appendChild(el("audio", { class: "audio-clip", controls: true, preload: "none", src: API + "/media" + query({ path: a.audio_clip_path }) }));
        } else {
          card.appendChild(el("div", { class: "card-note", text: "No stored clip for this event." }));
        }
        grid.appendChild(card);
      });
      host.appendChild(grid);
      host.appendChild(pager(ctx, total));
      updateDeleteUI(ctx);
    }, "Could not load audio: ");
  };

  // The audio-audit modal: the acoustic analogue of the frame audit. It replays
  // the stored clip and lists every acoustic detection with its own confidence,
  // then derives the card's numbers (call count, true duration, peak confidence,
  // salience) from those detections so a scientist can verify rather than trust.
  function openAudioAudit(obs, onCorrected) {
    var overlay = el("div", { class: "audit-modal" });
    function close() {
      if (overlay.parentNode) { overlay.parentNode.removeChild(overlay); }
      document.removeEventListener("keydown", onKey);
    }
    function onKey(e) { if (e.key === "Escape") { close(); } }
    overlay.addEventListener("click", function (e) { if (e.target === overlay) { close(); } });
    document.addEventListener("keydown", onKey);

    var panel = el("div", { class: "audit-panel" });
    var closeBtn = el("button", { type: "button", class: "audit-close", "aria-label": "Close", text: "×" });
    closeBtn.addEventListener("click", close);
    panel.appendChild(closeBtn);

    var dets = obs.audio_detections || [];
    var species = dets.map(identityName).join(", ") || "unclassified sound";
    var title = el("div", { class: "audit-title", text: displaySpecies(obs, species) });
    panel.appendChild(title);
    panel.appendChild(el("div", { class: "card-meta", text: obs.event_name || obs.id }));

    var body = el("div", { class: "audit-body" });
    // The same three verdicts as the visual path, tagged audio so a call heard
    // and an organism seen stay distinguishable in the review record.
    body.appendChild(correctionPanel(obs, "audio", function () {
      title.textContent = displaySpecies(obs, species);
      if (onCorrected) { onCorrected(obs); }
    }));
    body.appendChild(audioAuditDerivation(obs, dets));
    if (obs.audio_clip_path) {
      body.appendChild(el("div", { class: "card-note", text: "Stored clip · the exact audio these calls were recognized from" }));
      body.appendChild(el("audio", { class: "audio-clip audit-clip", controls: true, preload: "none",
        src: API + "/media" + query({ path: obs.audio_clip_path }) }));
    } else {
      body.appendChild(el("p", { class: "empty-state", text: "No stored clip was kept for this event." }));
    }
    body.appendChild(audioDetectionList(dets));
    panel.appendChild(body);
    overlay.appendChild(panel);
    document.body.appendChild(overlay);
  }

  function audioAuditDerivation(obs, dets) {
    var wrap = el("div", { class: "audit-derivation" });
    var n = dets.length;
    var confs = dets.map(function (d) { return Number(d.confidence) || 0; });
    var maxConf = confs.length ? Math.max.apply(null, confs) : null;
    function row(label, value, ok) {
      var v = el("span", { class: "audit-v", text: value });
      if (ok === true) { v.appendChild(el("span", { class: "audit-ok", text: "  matches" })); }
      return el("div", { class: "audit-row" }, [el("span", { class: "audit-k", text: label }), v]);
    }
    wrap.appendChild(el("div", { class: "card-title", text: "How these numbers were derived" }));
    wrap.appendChild(row("Acoustic detections", n + " call" + (n === 1 ? "" : "s") + " recognized  (= " + n + " listed below)"));
    wrap.appendChild(row("True duration", fmtNum(obs.audio_true_duration_seconds, 1) + " s" +
      (obs.audio_capped ? "  (the stored clip is capped; this is the full recognized length)" : "")));
    if (maxConf != null) {
      wrap.appendChild(row("Confidence", Math.round(maxConf * 100) + "%  (highest of the " + n + " per-call values below)"));
    }
    wrap.appendChild(row("Model", obs.acoustic_model_version || "unstated"));
    var v = obs.verification;
    wrap.appendChild(row("Verification", (obs.verification_view && obs.verification_view.reading)
      ? obs.verification_view.reading
      : ((v && v.verified)
        ? "cleared by the acoustic confidence gate; not cross-checked by a second model"
        : "not cleared by the acoustic confidence gate")));
    wrap.appendChild(row("Salience", fmtNum(obs.salience_provisional, 2) +
      "  = D · (0.5·N + 0.5·R), Shannon-surprisal novelty & rarity (docs/salience.md)"));
    var etRow = eventTrustAuditRow(obs.event_trust);
    if (etRow) { wrap.appendChild(etRow); }
    wrap.appendChild(el("p", { class: "form-hint", text:
      "Each call below is a stored acoustic detection with its own confidence, so the count and the peak confidence are directly verifiable against the clip. Salience is computed from the whole record at capture. Model trust is inferred, not measured: it multiplies the detection evidence by this model's expert-judged accuracy for the species, and it never changes a stored value. It is a different quantity from the per-frame Frame precision in the curation section." }));
    return wrap;
  }

  function audioDetectionList(dets) {
    var wrap = el("div", { class: "audit-strip-wrap" });
    if (!dets.length) {
      wrap.appendChild(el("p", { class: "empty-state", text: "No individual acoustic detections were stored for this event." }));
      return wrap;
    }
    wrap.appendChild(el("div", { class: "card-note", text: dets.length + " recognized call" + (dets.length === 1 ? "" : "s") }));
    var list = el("div", { class: "audio-det-list" });
    dets.forEach(function (d) {
      var conf = (d.confidence == null) ? null : Math.round(Number(d.confidence) * 100);
      var col = speciesColor(taxonName(d));
      var swatch = el("span", { class: "audio-det-swatch" });
      swatch.style.backgroundColor = col.bg;
      var barWrap = el("div", { class: "audio-det-bar" });
      var bar = el("div", { class: "audio-det-bar-fill" });
      bar.style.width = (conf == null ? 0 : conf) + "%";
      bar.style.backgroundColor = col.bg;
      barWrap.appendChild(bar);
      list.appendChild(el("div", { class: "audio-det-row" }, [
        swatch,
        el("span", { class: "audio-det-name", text: taxonName(d) }),
        barWrap,
        el("span", { class: "audio-det-conf", text: conf == null ? "n/a" : conf + "%" })
      ]));
    });
    wrap.appendChild(list);
    return wrap;
  }

  // GPS: a self-contained coordinate plot, no external map tiles. It overlays two
  // real things: located detections (each a measured fix or, for a fixed station,
  // an entered position) and each station's own configured coordinates.
  loaders.gps = function () {
    var host = region("gps-map");
    var filters = region("gps-filters");
    if (filters && !filters.hasChildNodes()) { filters.appendChild(filterBar(loaders.gps)); }
    Promise.all([
      apiGet("/gps" + query({ station_id: state.stationId, limit: 1000 })),
      apiGet("/settings"),
      ensureWorldLand()
    ]).then(function (res) {
      var rows = res[0] || [];
      var cfg = (res[1] && res[1].config) || {};
      var world = res[2];

      var detections = rows.filter(function (r) {
        return r.gps_latitude !== null && r.gps_longitude !== null;
      }).map(function (r) {
        return {
          lat: Number(r.gps_latitude), lon: Number(r.gps_longitude),
          label: r.event_name || r.observation_id, kind: "detection", status: r.gps_status
        };
      });

      // Station markers come from each station's own configured coordinates,
      // used only when both a latitude and a longitude are set, and narrowed to
      // the chosen station when one is selected in the filter.
      var stations = (cfg.stations || []).filter(function (st) {
        if (state.stationId && st.station_id !== state.stationId) { return false; }
        var loc = st.location || {};
        return loc.latitude !== null && loc.latitude !== undefined &&
          loc.longitude !== null && loc.longitude !== undefined;
      }).map(function (st) {
        var loc = st.location || {};
        return {
          lat: Number(loc.latitude), lon: Number(loc.longitude),
          label: st.station_name || st.station_id, kind: "station", status: "station_configured"
        };
      });

      var points = stations.concat(detections);
      var measured = detections.filter(function (d) { return d.status !== "station_configured"; }).length;
      var entered = detections.length - measured;

      // Draw for the chosen view mode, and let the toggle redraw from the same
      // data without re-reading the record.
      function render(mode) {
        clear(host);
        host.appendChild(gpsViewToggle(mode, function (next) { store(STORE.gpsView, next); render(next); }));
        host.appendChild(coordinatePlot(points, { view: gpsViewWindow(points, mode), world: world }));
        var parts = [];
        if (measured) { parts.push(fmtNum(measured) + " measured " + (measured === 1 ? "fix" : "fixes")); }
        if (entered) { parts.push(fmtNum(entered) + " entered " + (entered === 1 ? "position" : "positions")); }
        if (stations.length) { parts.push(fmtNum(stations.length) + " station " + (stations.length === 1 ? "marker" : "markers")); }
        var lead = parts.length ? parts.join(", ") + ". " : "No located detections yet, and no station coordinates entered. Add a station's position under Settings, Stations. ";
        host.appendChild(el("p", { class: "card-note", text: lead +
          "Markers are real values only (measured satellite fixes and coordinates entered for a station); the land outline behind them is a generic offline world map for orientation, not per-site imagery." }));
      }

      render(store(STORE.gpsView) || "fit");
    }).catch(function (e) { setState(host, "empty-state", "Could not load spatial data: " + e.message); });
  };

  // Load the bundled, generic world land outline once. It is a static asset
  // served from the same origin as the page, so it needs no internet; if it is
  // ever absent the plot simply draws its grid and markers without the land.
  function ensureWorldLand() {
    if (state.worldLand !== undefined) { return Promise.resolve(state.worldLand); }
    return fetch("world-land.json").then(function (r) { return r.ok ? r.json() : null; })
      .then(function (w) { state.worldLand = w; return w; })
      .catch(function () { state.worldLand = null; return null; });
  }

  // A small segmented control to switch the GPS map between framing the data and
  // showing the whole globe.
  function gpsViewToggle(current, onPick) {
    var wrap = el("div", { class: "map-view-toggle" });
    [["fit", "Fit to data"], ["world", "Whole world"]].forEach(function (o) {
      var b = el("button", { type: "button", class: "btn btn-small" + (current === o[0] ? " btn-primary" : ""), text: o[1] });
      b.addEventListener("click", function () { onPick(o[0]); });
      wrap.appendChild(b);
    });
    return wrap;
  }

  // Analytics: biodiversity summaries computed from the record, drawn as SVG.
  loaders.analytics = function () {
    var host = region("analytics-charts");
    var filters = region("analytics-filters");
    if (filters && !filters.hasChildNodes()) { filters.appendChild(filterBar(loaders.analytics)); }
    apiGet("/analytics" + query({ station_id: state.stationId })).then(function (a) {
      clear(host);
      var gates = a.verification_by_gate || {};
      var vis = gates.visual || {};
      var aud = gates.audio || {};
      host.appendChild(metricRow([
        metricCard("Events", fmtNum(a.total_events)),
        metricCard("Species richness", fmtNum(a.species_richness)),
        metricCard("Visual verified (two-model check)", vis.total ? fmtNum(vis.verified || 0) + " of " + fmtNum(vis.total) : "none"),
        ((aud.verified || 0) + (aud.not_verified || 0))
          ? metricCard("Audio verified (two-model check)", fmtNum(aud.verified || 0) + " of " + fmtNum((aud.verified || 0) + (aud.not_verified || 0)))
          : metricCard("Audio cleared (confidence gate)", aud.total ? fmtNum(aud.cleared || 0) + " of " + fmtNum(aud.total) : "none")
      ]));
      var notChecked = (vis.not_run || 0) + (vis.pending || 0);
      if (notChecked) {
        host.appendChild(el("p", { class: "card-note", text: fmtNum(notChecked) + " visual " +
          (notChecked === 1 ? "event was" : "events were") + " not checked by a second model. A sound event can only pass a confidence floor, a weaker check, so the two are counted apart." }));
      }

      var names = a.taxa || {};
      var taxa = Object.keys(a.taxon_event_counts || {}).map(function (k) {
        var d = names[k] || {};
        return { label: (d.display || k) + (d.unresolved ? " (unresolved label)" : ""), value: a.taxon_event_counts[k] };
      }).sort(function (x, y) { return y.value - x.value; }).slice(0, 12);
      if (taxa.length) {
        host.appendChild(el("h3", { text: "Events per taxon" }));
        host.appendChild(el("p", { class: "card-note", text:
          "One identity per species: labels from different models that name the same species are counted together. A label that could not be matched to the taxonomic backbone is its own entry, marked unresolved; map it in Brain, Species profiles." }));
        host.appendChild(barChart(taxa, { title: "events per taxon" }));
      }

      var qc = Object.keys(a.events_by_qc_state || {}).map(function (k) {
        return { label: k, value: a.events_by_qc_state[k] };
      });
      if (qc.length) {
        host.appendChild(el("h3", { text: "Events by quality state" }));
        host.appendChild(barChart(qc, { title: "events by quality state" }));
      }
      host.appendChild(el("p", { class: "card-note", text: a.note || "" }));
    }).catch(function (e) { setState(host, "empty-state", "Could not load analytics: " + e.message); });
  };

  // ----------------------------------------------------------------------
  // Sensors: a live per-station overview, and the environmental-channel manager
  // in Settings. Environmental sensors are the station channels; they are
  // physical hardware on the Pi's I2C bus, so they are configured by driver and
  // address rather than a URL, and their readings are captured at detection
  // events and shown here once a station is capturing.
  // ----------------------------------------------------------------------

  // The reference environmental sensors from the hardware guide, each with its
  // interface, address, unit, and typical quality-control ranges, so adding a
  // standard channel is a single choice. Custom leaves every field open.
  var CHANNEL_PRESETS = [
    { group: "Marine", label: "Water temperature", id: "water_temp_c", unit: "degC", marine: true, driver: { interface: "i2c", address: "0x66", type: "atlas_ezo_rtd" }, gross: [-2, 40], sensor: [-5, 50] },
    { group: "Marine", label: "pH", id: "ph", unit: "pH", marine: true, driver: { interface: "i2c", address: "0x63", type: "atlas_ezo_ph" }, gross: [6, 9], sensor: [0, 14] },
    { group: "Marine", label: "Dissolved oxygen", id: "dissolved_oxygen_mg_l", unit: "mg/L", marine: true, driver: { interface: "i2c", address: "0x61", type: "atlas_ezo_do" }, gross: [0, 20], sensor: [0, 50] },
    { group: "Marine", label: "Salinity", id: "salinity_psu", unit: "PSU", marine: true, driver: { interface: "i2c", address: "0x64", type: "atlas_ezo_ec" }, gross: [0, 42], sensor: [0, 80] },
    { group: "Terrestrial", label: "Air temperature", id: "air_temp_c", unit: "degC", marine: false, driver: { interface: "i2c", address: "0x44", type: "sht4x" }, gross: [-20, 55], sensor: [-40, 85] },
    { group: "Terrestrial", label: "Relative humidity", id: "relative_humidity_pct", unit: "%", marine: false, driver: { interface: "i2c", address: "0x44", type: "sht4x" }, gross: [0, 100], sensor: [0, 100] },
    { group: "Terrestrial", label: "Soil moisture", id: "soil_moisture_pct", unit: "%", marine: false, driver: { interface: "i2c", address: "0x36", type: "capacitive_soil" }, gross: [0, 100], sensor: [0, 100] },
    { group: "Terrestrial", label: "Illuminance", id: "illuminance_lux", unit: "lux", marine: false, driver: { interface: "i2c", address: "0x23", type: "bh1750" }, gross: [0, 100000], sensor: [0, 120000] },
    { group: "Other", label: "Custom channel", id: "", unit: "", marine: false, driver: { interface: "i2c", address: "", type: "" }, gross: [null, null], sensor: [null, null] }
  ];

  loaders.sensors = function () {
    var host = region("sensors-overview");
    var filters = region("sensors-filters");
    if (filters && !filters.hasChildNodes()) { filters.appendChild(filterBar(loaders.sensors)); }
    apiGet("/sensors" + query({ station_id: state.stationId })).then(function (data) {
      clear(host);
      var stations = data.stations || [];
      if (!stations.length) { setState(host, "empty-state", "No stations are configured."); return; }
      stations.forEach(function (st) { host.appendChild(sensorOverviewCard(st)); });
      host.appendChild(el("p", { class: "card-note", text: data.note || "" }));
    }).catch(function (e) { setState(host, "empty-state", "Could not load sensors: " + e.message); });
  };

  function sensorOverviewCard(st) {
    var card = el("section", { class: "sensor-station" });
    card.appendChild(el("div", { class: "sensor-station-head" }, [
      el("span", { class: "sensor-station-name", text: st.station_name || st.station_id }),
      badge(st.environment_type || "", "source")
    ]));
    var dev = st.sensors || {};
    card.appendChild(el("div", { class: "sensor-devices" }, [
      sensorChip("Camera", !!(dev.camera && dev.camera.enabled)),
      sensorChip("Audio", !!(dev.audio && dev.audio.enabled)),
      sensorChip("GPS", !!(dev.gps && dev.gps.enabled))
    ]));
    var channels = st.channels || [];
    if (!channels.length) {
      card.appendChild(el("p", { class: "card-note", text: "No environmental channels yet. Add them in Settings, Sensors." }));
      return card;
    }
    var list = el("div", { class: "sensor-channels" });
    channels.forEach(function (ch) { list.appendChild(sensorReadingRow(ch)); });
    card.appendChild(list);
    return card;
  }

  function sensorChip(label, on) {
    return el("span", { class: "sensor-chip" }, [
      el("span", { class: "sensor-chip-label", text: label }),
      statusPill(on, "Enabled", "Disabled")
    ]);
  }

  function sensorReadingRow(ch) {
    var r = ch.latest_reading;
    var hasValue = r && r.value !== null && r.value !== undefined;
    var valueText = hasValue ? (fmtNum(r.value, 2) + " " + (r.unit || ch.unit || "")) : "no readings yet";
    return el("div", { class: "sensor-channel" + (ch.enabled ? "" : " is-off") }, [
      el("div", { class: "sensor-channel-main" }, [
        el("span", { class: "sensor-channel-id", text: ch.id }),
        ch.unit ? el("span", { class: "sensor-channel-unit", text: ch.unit }) : null
      ]),
      el("div", { class: "sensor-channel-reading" }, [
        el("span", { class: "sensor-value" + (hasValue ? "" : " muted"), text: valueText }),
        r ? qcBadge(r) : null,
        (r && r.created_at) ? el("span", { class: "card-meta", text: fmtTime(r.created_at) }) : null
      ]),
      statusPill(!!ch.enabled, "Enabled", "Disabled")
    ]);
  }

  function qcBadge(r) {
    if (r.qartod_flag !== null && r.qartod_flag !== undefined) {
      var map = { 1: ["QARTOD good", "ok"], 2: ["QARTOD not evaluated", "muted"], 3: ["QARTOD suspect", "status"], 4: ["QARTOD fail", "muted"], 9: ["QARTOD missing", "muted"] };
      var m = map[r.qartod_flag] || ["QARTOD " + r.qartod_flag, "muted"];
      return badge(m[0], m[1]);
    }
    if (r.status) { return badge(String(r.status).replace(/_/g, " "), r.status === "measured" ? "ok" : "muted"); }
    return null;
  }

  // Settings, Sensors: manage the device inputs and the environmental channels
  // per station. Device toggles and channel enable write immediately; adding,
  // editing, or removing a channel goes through the guarded channel endpoints.
  function renderSensorsSettings(stations) {
    var host = region("settings-sensors");
    if (!host) { return; }
    clear(host);
    host.appendChild(el("p", { class: "settings-desc", text: "Camera, audio, and GPS inputs, and the environmental channels (pH, temperature, salinity, and so on) each station records. Environmental sensors are wired to the Pi over I2C, so they are set by driver and address, not a URL." }));
    if (!stations.length) { host.appendChild(el("p", { class: "card-note", text: "No stations are configured." })); return; }
    var list = el("div", { class: "sensor-config-list" });
    stations.forEach(function (st) { list.appendChild(sensorConfigCard(st)); });
    host.appendChild(list);
    if (!state.settingsCanEdit) { host.appendChild(el("p", { class: "card-note", text: "Editing sensors is available on the desktop hub." })); }
  }

  function sensorConfigCard(st) {
    var channels = st.channels || [];
    var card = el("details", { class: "config-card sensor-config-card" }, [
      el("summary", { text: (st.station_name || st.station_id) + " (" + channels.length + " channel" + (channels.length === 1 ? "" : "s") + ")" })
    ]);
    var body = el("div", { class: "config-card-body" });
    card.appendChild(body);
    renderSensorConfig(body, st);
    return card;
  }

  function renderSensorConfig(body, st) {
    clear(body);
    var sid = st.station_id;
    var canEdit = state.settingsCanEdit;

    body.appendChild(el("h4", { text: "Device inputs" }));
    var sensors = st.sensors || {};
    [["camera", "sensor_camera_enabled", "Camera"], ["audio", "sensor_audio_enabled", "Audio"], ["gps", "sensor_gps_enabled", "GPS"]].forEach(function (t) {
      var on = !!(sensors[t[0]] && sensors[t[0]].enabled);
      var control = canEdit
        ? liveSwitch(on, function (next, done) {
            saveSettings([{ scope: "station", station_id: sid, field: t[1], value: next }])
              .then(function () { done(true); })
              .catch(function (e) { window.alert("Could not update: " + e.message); done(false); });
          })
        : statusPill(on, "Enabled", "Disabled");
      body.appendChild(el("div", { class: "switch-field" }, [el("span", { class: "form-label", text: t[2] }), control]));
    });

    body.appendChild(el("h4", { text: "Environmental channels" }));
    var channels = st.channels || [];
    if (!channels.length) {
      body.appendChild(el("p", { class: "card-note", text: "No environmental channels yet." }));
    } else {
      channels.forEach(function (ch) {
        var on = !!ch.enabled;
        var control = canEdit
          ? liveSwitch(on, function (next, done) {
              saveSettings([{ scope: "channel", station_id: sid, channel_id: ch.id, field: "enabled", value: next }])
                .then(function () { done(true); })
                .catch(function (e) { window.alert("Could not update: " + e.message); done(false); });
            })
          : statusPill(on, "Enabled", "Disabled");
        var actions = canEdit ? el("div", { class: "channel-row-actions" }, [
          el("button", { type: "button", class: "btn btn-small", text: "Edit", onclick: function () { renderChannelForm(body, st, ch); } }),
          el("button", { type: "button", class: "btn btn-small", text: "Delete", onclick: function () { deleteChannel(sid, ch.id); } })
        ]) : null;
        body.appendChild(el("div", { class: "channel-row" }, [
          el("div", { class: "channel-row-main" }, [
            el("span", { class: "sensor-channel-id", text: ch.id }),
            el("span", { class: "sensor-channel-unit", text: (ch.unit || "no unit") + (ch.marine ? " . marine" : "") })
          ]),
          control,
          actions
        ]));
      });
    }

    if (canEdit) {
      var add = el("button", { type: "button", class: "btn btn-primary btn-small", text: "Add channel" });
      add.addEventListener("click", function () { renderChannelForm(body, st, null); });
      body.appendChild(el("div", { class: "form-actions" }, [add]));
    }
  }

  function deleteChannel(sid, cid) {
    if (!window.confirm('Remove the channel "' + cid + '"? Past readings stay in the record.')) { return; }
    apiSend("/settings/stations/" + encodeURIComponent(sid) + "/channels/" + encodeURIComponent(cid), "DELETE")
      .then(function () { loaders.settings(); })
      .catch(function (e) { window.alert("Could not remove the channel: " + e.message); });
  }

  function renderChannelForm(body, st, existing) {
    clear(body);
    var sid = st.station_id;
    var isEdit = !!existing;
    var msg = el("p", { class: "form-message" });

    body.appendChild(el("h4", { text: isEdit ? "Edit channel" : "Add channel" }));

    var presetSelect = null;
    if (!isEdit) {
      presetSelect = el("select", { class: "form-input" });
      CHANNEL_PRESETS.forEach(function (p, i) {
        presetSelect.appendChild(el("option", { value: String(i), text: p.group + ": " + p.label }));
      });
      body.appendChild(editField("Sensor preset", presetSelect, "Pick a reference sensor to fill the fields, then adjust as needed."));
    }

    var idIn = el("input", { type: "text", class: "form-input", value: existing ? existing.id : "" });
    body.appendChild(isEdit
      ? lockedRow("Channel id", existing.id)
      : editField("Channel id", idIn, "A short identifier, for example water_temp_c."));

    var unitIn = el("input", { type: "text", class: "form-input", value: existing ? (existing.unit || "") : "" });
    body.appendChild(editField("Unit", unitIn, "For example degC, pH, PSU, mg/L."));

    var marineSw = editSwitch(existing ? !!existing.marine : false);
    body.appendChild(el("div", { class: "switch-field" }, [el("span", { class: "form-label", text: "Marine channel (carries a QARTOD quality flag)" }), marineSw.node]));

    var driver = (existing && existing.driver) || {};
    var ifaceIn = el("input", { type: "text", class: "form-input", value: driver.interface || "i2c" });
    body.appendChild(editField("Driver interface", ifaceIn, "How it connects, for example i2c."));
    var addrIn = el("input", { type: "text", class: "form-input", value: driver.address || "" });
    body.appendChild(editField("Driver address", addrIn, "The bus address, for example 0x63. A physical sensor has no URL."));
    var typeIn = el("input", { type: "text", class: "form-input", value: driver.type || "" });
    body.appendChild(editField("Driver type", typeIn, "The sensor model, for example atlas_ezo_ph."));

    var qc = (existing && existing.qc) || {};
    var gr = qc.gross_range || {}, sr = qc.sensor_range || {};
    function num(val) { return (val === null || val === undefined) ? "" : String(val); }
    var grMin = el("input", { type: "number", step: "any", class: "form-input", value: num(gr.min) });
    var grMax = el("input", { type: "number", step: "any", class: "form-input", value: num(gr.max) });
    var srMin = el("input", { type: "number", step: "any", class: "form-input", value: num(sr.min) });
    var srMax = el("input", { type: "number", step: "any", class: "form-input", value: num(sr.max) });
    body.appendChild(editField("QC gross range min", grMin));
    body.appendChild(editField("QC gross range max", grMax));
    body.appendChild(editField("QC sensor range min", srMin));
    body.appendChild(editField("QC sensor range max", srMax));

    if (presetSelect) {
      presetSelect.addEventListener("change", function () {
        var p = CHANNEL_PRESETS[Number(presetSelect.value)];
        if (!p) { return; }
        idIn.value = p.id; unitIn.value = p.unit;
        marineSw.node.classList.toggle("on", !!p.marine);
        marineSw.node.setAttribute("aria-pressed", p.marine ? "true" : "false");
        ifaceIn.value = p.driver.interface; addrIn.value = p.driver.address; typeIn.value = p.driver.type;
        grMin.value = num(p.gross[0]); grMax.value = num(p.gross[1]);
        srMin.value = num(p.sensor[0]); srMax.value = num(p.sensor[1]);
      });
    }

    body.appendChild(msg);
    var save = el("button", { type: "button", class: "btn btn-primary", text: isEdit ? "Save channel" : "Add channel" });
    var cancel = el("button", { type: "button", class: "btn", text: "Cancel", onclick: function () { renderSensorConfig(body, st); } });

    save.addEventListener("click", function () {
      function optNum(input) { var s = input.value.trim(); return s === "" ? null : Number(s); }
      function badNum(input) { var s = input.value.trim(); return s !== "" && isNaN(Number(s)); }
      if (badNum(grMin) || badNum(grMax) || badNum(srMin) || badNum(srMax)) { msg.textContent = "A QC value is not a valid number."; return; }
      if (!unitIn.value.trim()) { msg.textContent = "A unit is required."; return; }

      if (isEdit) {
        var changes = [];
        function push(field, value) { changes.push({ scope: "channel", station_id: sid, channel_id: existing.id, field: field, value: value }); }
        if (unitIn.value.trim() !== (existing.unit || "")) { push("unit", unitIn.value.trim()); }
        if (marineSw.get() !== !!existing.marine) { push("marine", marineSw.get()); }
        if (ifaceIn.value.trim() && ifaceIn.value.trim() !== (driver.interface || "")) { push("driver_interface", ifaceIn.value.trim()); }
        if (addrIn.value.trim() !== (driver.address || "")) { push("driver_address", addrIn.value.trim() || null); }
        if (typeIn.value.trim() && typeIn.value.trim() !== (driver.type || "")) { push("driver_type", typeIn.value.trim()); }
        if (optNum(grMin) !== null && optNum(grMin) !== (gr.min === undefined ? null : gr.min)) { push("qc_gross_min", optNum(grMin)); }
        if (optNum(grMax) !== null && optNum(grMax) !== (gr.max === undefined ? null : gr.max)) { push("qc_gross_max", optNum(grMax)); }
        if (optNum(srMin) !== null && optNum(srMin) !== (sr.min === undefined ? null : sr.min)) { push("qc_sensor_min", optNum(srMin)); }
        if (optNum(srMax) !== null && optNum(srMax) !== (sr.max === undefined ? null : sr.max)) { push("qc_sensor_max", optNum(srMax)); }
        if (!changes.length) { renderSensorConfig(body, st); return; }
        save.disabled = true; msg.textContent = "Saving.";
        saveSettings(changes).then(function () { loaders.settings(); }).catch(function (e) { save.disabled = false; msg.textContent = "Could not save: " + e.message; });
      } else {
        if (!idIn.value.trim()) { msg.textContent = "A channel id is required."; return; }
        var qcOut = {};
        if (optNum(grMin) !== null || optNum(grMax) !== null) {
          qcOut.gross_range = {};
          if (optNum(grMin) !== null) { qcOut.gross_range.min = optNum(grMin); }
          if (optNum(grMax) !== null) { qcOut.gross_range.max = optNum(grMax); }
        }
        if (optNum(srMin) !== null || optNum(srMax) !== null) {
          qcOut.sensor_range = {};
          if (optNum(srMin) !== null) { qcOut.sensor_range.min = optNum(srMin); }
          if (optNum(srMax) !== null) { qcOut.sensor_range.max = optNum(srMax); }
        }
        var payload = {
          id: idIn.value.trim(), unit: unitIn.value.trim(), marine: marineSw.get(), enabled: true,
          driver: { interface: ifaceIn.value.trim(), address: addrIn.value.trim(), type: typeIn.value.trim() },
          qc: qcOut
        };
        save.disabled = true; msg.textContent = "Adding.";
        apiSend("/settings/stations/" + encodeURIComponent(sid) + "/channels", "POST", payload)
          .then(function () { loaders.settings(); })
          .catch(function (e) { save.disabled = false; msg.textContent = "Could not add the channel: " + e.message; });
      }
    });
    body.appendChild(el("div", { class: "form-actions" }, [save, cancel]));
  }

  // An on and off switch that writes its change immediately, reverting if the
  // write is refused, used where a single toggle is its own save.
  function liveSwitch(on, onToggle) {
    var node = el("button", { type: "button", class: "toggle" + (on ? " on" : ""), "aria-pressed": on ? "true" : "false", "aria-label": "Toggle" }, [el("span", { class: "toggle-knob" })]);
    node.addEventListener("click", function () {
      if (node.disabled) { return; }
      var next = !node.classList.contains("on");
      node.disabled = true;
      onToggle(next, function (ok) {
        node.disabled = false;
        if (ok) { node.classList.toggle("on", next); node.setAttribute("aria-pressed", next ? "true" : "false"); }
      });
    });
    return node;
  }

  // Brain, Models and Memory: the loaded models, the site baselines, and
  // species profiles derived from the detection record.
  loaders.brain = function () {
    loadBrainModels();
    loadBrainLearning();
    loadBrainSkills();
  };

  function loadBrainModels() {
    var host = region("brain-models");
    clear(host);
    host.appendChild(el("p", { class: "empty-state", text: "Loading models and memory." }));
    // Both modalities are read, so a species that was only ever heard still gets
    // a profile alongside the ones that were seen.
    Promise.all([
      apiGet("/brain/models"),
      apiGet("/brain/memory" + query({ station_id: state.stationId })),
      apiGet("/detections" + query({ station_id: state.stationId, limit: 500 })),
      apiGet("/audio" + query({ station_id: state.stationId, limit: 500 }))
    ]).then(function (res) {
      var models = res[0], memory = res[1];
      var detections = (res[2] && res[2].items) || [];
      var audioEvents = (res[3] && res[3].items) || [];
      clear(host);

      // The desktop hub. Its own stations come first, because they are what is
      // configured and what captures observations; the desktop's own models
      // (verification, the language model) come after, because they act on what
      // the stations produce. A station is placed by what it is configured to do,
      // never assumed to be out in a field.
      host.appendChild(el("h3", { text: "This computer" }));
      host.appendChild(el("p", { class: "settings-desc", text:
        "The desktop hub: the stations you run here, and the models that re-judge and interpret each observation after it has been captured. This computer keeps the authoritative record." }));

      var deskModels = models.desktop_models || {};
      var stations = models.stations || [];
      var desktopStations = stations.filter(function (st) {
        var d = stationDeployment(st);
        return d.desktop || !d.field;
      });
      var fieldStations = stations.filter(function (st) { return stationDeployment(st).field; });

      host.appendChild(el("h4", { text: "Stations run from this computer" }));
      host.appendChild(el("p", { class: "settings-desc", text:
        "Each station you run on the desktop, with its own models: the ones that decide what becomes an observation in the first place. A station with no Pi device stays here." }));
      if (!desktopStations.length) {
        host.appendChild(el("p", { class: "card-note", text: "No station is set up to run on this computer yet." }));
      } else {
        var deskGrid = el("div", { class: "card-grid station-model-grid" });
        desktopStations.forEach(function (st) { deskGrid.appendChild(stationModelCard(st, models.files)); });
        host.appendChild(deskGrid);
      }

      // The desktop's own models run after capture, on the observations the
      // stations above (and any Pi field station below) produce: verification
      // re-scores saved frames, and the language model interprets and drives the
      // longitudinal pass. They belong here, below the stations they act on.
      host.appendChild(el("h4", { text: "Vision verification" }));
      host.appendChild(el("p", { class: "settings-desc", text:
        "Runs on the desktop after capture. It re-scores the saved frames of each observation, for every station whether it runs here or on a Pi." }));
      host.appendChild(el("div", { class: "info-block" }, [modelEntry(
        "Verification model",
        "on this computer",
        "Re-scores the saved frames of an event for publication-grade accuracy. It can overrule a station's call, and it adds the interpretive points such as ecological role and rarity, which are always labelled as inference and never stored as measurement.",
        deskModels.visual_rfdetr, models.files)]));
      var bioclipBlock = el("div", { class: "info-block" }, [modelEntry(
        "BioCLIP 2",
        "on this computer",
        "Names the organism in each saved frame by comparing it with thousands of species names, so it can check stations that watch many species. Each station chooses which visual verifier checks its frames, in Settings, Models.",
        deskModels.visual_bioclip, models.files)]);
      var bioclipHost = el("div");
      bioclipBlock.appendChild(bioclipHost);
      host.appendChild(bioclipBlock);
      renderBioclipPrepare(bioclipHost);

      host.appendChild(el("h4", { text: "Sound verification" }));
      host.appendChild(el("p", { class: "settings-desc", text:
        "Runs on the desktop after capture. A pure sound event has no frame to re-score, so without a second sound model it can only pass a confidence floor. With one, its clip is checked independently, five seconds at a time." }));
      var soundBlock = el("div", { class: "info-block" }, [modelEntry(
        "Sound verification model",
        "on this computer",
        "Checks whether a second, independent sound model hears the species the field model reported. It never changes the field call; its verdict is recorded beside it.",
        deskModels.acoustic_perch, models.files)]);
      var downloadHost = el("div");
      soundBlock.appendChild(downloadHost);
      host.appendChild(soundBlock);
      renderModelDownloads(downloadHost, "acoustic_perch");

      // The heading and its description sit above the panel, exactly as the
      // "Vision verification" section does, so this block carries the same
      // comfortable spacing rather than crowding its title against the top edge.
      host.appendChild(el("h4", { text: "Language model" }));
      host.appendChild(el("p", { class: "settings-desc", text:
        "Runs here on your computer. It powers the longitudinal pass and the interpretation text. It does not write your reports: a report is assembled from the stored record, and anything this model produced is labelled in it as inference." }));
      var llmBlock = el("div", { class: "info-block" });
      var llmHost = el("div", { class: "llm-manager" });
      llmBlock.appendChild(llmHost);
      host.appendChild(llmBlock);
      renderLlmManager(llmHost);

      // Pi field stations: only stations configured with a Raspberry Pi device,
      // whose screening model is compiled for the Pi accelerator (a .hef). A
      // station appears here only when it carries that model.
      host.appendChild(el("h3", { text: "Pi Field Stations" }));
      host.appendChild(el("p", { class: "settings-desc", text:
        "Only stations configured with a Raspberry Pi field device appear here. Their screening model runs out on the Pi's accelerator, deciding what becomes an observation before anything reaches this computer." }));
      if (!fieldStations.length) {
        host.appendChild(el("p", { class: "card-note", text: "No station is configured with a Pi device yet." }));
      } else {
        var fieldGrid = el("div", { class: "card-grid station-model-grid" });
        fieldStations.forEach(function (st) { fieldGrid.appendChild(stationModelCard(st, models.files)); });
        host.appendChild(fieldGrid);
      }

      host.appendChild(el("h3", { text: "Site memory" }));
      host.appendChild(el("div", { class: "info-block" }, [siteMemoryView(memory)]));

      host.appendChild(el("h3", { text: "Species profiles" }));
      host.appendChild(speciesProfiles(detections, audioEvents));
    }).catch(function (e) { setState(host, "empty-state", "Could not load models and memory: " + e.message); });
  }

  // Where a station runs, read from how it is configured rather than assumed.
  // Mirrors the backend classifier: a field deployment has a screening model
  // compiled for its accelerator; a desktop station has a desktop screening
  // model or a desktop capture source; a station may be both, or neither.
  function stationDeployment(st) {
    if (st && st.deployment) { return st.deployment; }
    var m = (st && st.models) || {};
    var src = (st && st.capture && st.capture.source) || {};
    var field = !!((m.visual_pi || {}).path);
    var desktop = !!((m.visual_desktop || {}).path) || !!src.video || !!src.audio;
    return { field: field, desktop: desktop, configured: field || desktop };
  }

  function deploymentBadge(dep) {
    dep = dep || {};
    if (dep.field && dep.desktop) { return badge("Runs on this computer and a field station", "ok"); }
    if (dep.desktop) { return badge("Runs on this computer", "ok"); }
    if (dep.field) { return badge("Runs on a field station", "ok"); }
    return badge("Not yet configured to run anywhere", "muted");
  }

  // One station's own models, in the order they act on a moment: the camera's
  // screener first, then the microphone or hydrophone's listener.
  function stationModelCard(st, files) {
    var m = st.models || {};
    var card = el("article", { class: "card" }, [
      el("div", { class: "card-title", text: st.station_name || st.station_id }),
      el("div", { class: "badge-row card-deployment-row" }, [deploymentBadge(stationDeployment(st))])
    ]);
    card.appendChild(modelEntry(
      "Vision screening",
      "on the station's accelerator",
      "Checks every frame the camera produces. A frame with nothing in it is discarded straight away, so only real detections ever reach storage.",
      m.visual_pi, files));

    var acoustic = m.acoustic || {};
    card.appendChild(modelEntry(
      "Acoustic recognition",
      "on the station's processor",
      "Listens to the audio stream and recognises sounds. A recognised sound opens an observation of its own, so the station hears as well as sees.",
      acoustic, files));

    // The desktop screening row is always shown, set or not: a station run on
    // this computer screens with this model, so a missing one is a state to
    // report plainly rather than a row to hide.
    card.appendChild(modelEntry(
      "Desktop screening",
      "stands in when there is no field hardware",
      "Used only when you run this station's capture on your computer, from a video file or a webcam, instead of on a Raspberry Pi.",
      m.visual_desktop, files));
    return card;
  }

  // One model, described in plain language first and by its file second. A
  // citation is kept but folded away, so credit is preserved without burying the
  // rest of the panel under it.
  function modelEntry(title, where, description, entry, files) {
    var wrap = el("div", { class: "model-entry" });
    // The title sits on its own line, and the "where it runs" badge below it
    // rather than pushed out to the right, so the layout stays clean and reads
    // the same no matter how many stations are shown.
    wrap.appendChild(el("div", { class: "model-entry-head" }, [
      el("span", { class: "form-label", text: title })
    ]));
    if (where) { wrap.appendChild(el("div", { class: "badge-row model-entry-where" }, [badge(where, "muted")])); }
    wrap.appendChild(el("p", { class: "card-note", text: description }));

    // A version without a path is not a model, so presence of a path is the only
    // test. Stated as its own status rather than another line of prose, so it is
    // not mistaken for part of the description above it.
    if (!entry || !entry.path) {
      wrap.appendChild(el("p", { class: "model-status is-absent", text: "No model set" }));
      return wrap;
    }
    var kv = el("div", { class: "kv-list" });
    // A model path can be long, so it stacks under its label and wraps rather
    // than running past the edge of the card.
    if (entry.path) { kv.appendChild(modelKvRow("File", entry.path, "model-file")); }
    kv.appendChild(modelKvRow("Version", entry.version || "not stated"));
    wrap.appendChild(kv);

    // A configured path is intent, not proof the file arrived. Several models are
    // downloaded or exported by hand after setup, so a path pointing at nothing
    // must not look like a model that is ready to run.
    if (entry.path) {
      var info = (files || {})[entry.path];
      if (info && info.present) {
        wrap.appendChild(el("p", { class: "model-status is-present", text: "File present, " + fmtBytes(info.size_bytes) }));
      } else if (info) {
        wrap.appendChild(el("p", { class: "model-status is-absent", text: "No file at this path yet" }));
      }
    }

    if (entry.citation) {
      var cite = el("details", { class: "subgroup" }, [el("summary", { text: "Citation" })]);
      cite.appendChild(el("p", { class: "card-meta model-citation", text: entry.citation }));
      wrap.appendChild(cite);
    }
    return wrap;
  }

  function modelKvRow(k, v, extraClass) {
    return el("div", { class: "kv-row" + (extraClass ? " " + extraClass : "") }, [
      el("span", { class: "kv-key", text: k }),
      el("span", { class: "kv-val", text: v })
    ]);
  }

  // Site memory explained where it is shown, rather than assumed. This is the
  // yardstick the salience score is measured against, so it is worth stating
  // plainly what it holds and that it never touches the observation archive.
  function siteMemoryView(memory) {
    var wrap = el("div");
    var count = memory.baseline_count || (memory.site_baselines || []).length;
    wrap.appendChild(el("p", { class: "settings-desc", text:
      "Site memory is a site's long-term sense of what is normal. The longitudinal pass compresses the record into compact statistical cells, one for each station, recurring period (every June, for example), taxon group and measured signal. Each cell holds the middle value, how much it usually varies, its range, and how many readings went into it." }));
    wrap.appendChild(el("p", { class: "card-note", text:
      "That is the yardstick for \"is this unusual?\": a new observation is scored against its matching cell. It is permanent and is never pruned. A pass only ever trims its own working notes, never your observation archive." }));
    wrap.appendChild(metricRow([metricCard("Baseline cells", fmtNum(count))]));
    if (!count) {
      wrap.appendChild(el("p", { class: "card-note", text:
        "There are none yet because no longitudinal pass has run. They fill in after the first pass." }));
    }
    wrap.appendChild(deferredNote("Editing or annotating memory writes desktop-owned records, which arrives with the memory write path."));
    return wrap;
  }

  // The desktop language model that powers the dream pass and interpretation:
  // what is installed, which one is active, and controls to select a model or
  // learn how to drop a new one in. A model change applies on the next start.
  function renderLlmManager(host) {
    clear(host);
    host.appendChild(el("p", { class: "card-note", text: "Loading language model." }));
    apiGet("/brain/llm").then(function (info) {
      clear(host);
      // The honest readiness line, and the exact remedy when something is wrong,
      // so the manager states the fix rather than only that the model is absent.
      var statusOk = info.status === "model_present";
      host.appendChild(el("p", { class: statusOk ? "card-note" : "form-message", text:
        (info.status_message || (info.runtime_available ? "The model runtime is installed." : "The model runtime is not installed.")) }));
      if (info.remedy && !statusOk) {
        host.appendChild(el("p", { class: "form-hint", text: info.remedy }));
      }

      var available = info.available || [];
      if (!available.length) {
        host.appendChild(el("p", { class: "card-note", text:
          "No GGUF model is installed. Drop a .gguf file into " + info.directory + " and reload." }));
        return;
      }

      var list = el("div", { class: "kv-list" });
      available.forEach(function (m) {
        var isActive = m.name === info.active;
        list.appendChild(el("div", { class: "kv-row" }, [
          el("span", { class: "kv-key" }, [
            el("span", { text: m.name }),
            isActive ? badge("active", "source") : null
          ]),
          el("span", { class: "kv-val" }, [
            el("span", { class: "card-meta", text: fmtBytes(m.size_bytes) }),
            isActive ? null : el("button", {
              type: "button", class: "btn btn-small", text: "Use this model",
              onclick: function () { selectLlm(host, m.name); }
            })
          ])
        ]));
      });
      host.appendChild(list);
      host.appendChild(el("p", { class: "form-hint", text:
        "To add a model, drop a .gguf file into " + info.directory +
        " and reload. Changing the model applies the next time the station starts." }));
    }).catch(function (e) { setState(host, "card-note", "Could not load the language model: " + e.message); });
  }

  function selectLlm(host, name) {
    apiSend("/brain/llm/select", "POST", { name: name }).then(function () {
      renderLlmManager(host);
    }).catch(function (e) { window.alert("Could not select the model: " + e.message); });
  }

  function fmtBytes(n) {
    if (n === null || n === undefined) { return "size unknown"; }
    var units = ["B", "KB", "MB", "GB"];
    var v = Number(n), i = 0;
    while (v >= 1024 && i < units.length - 1) { v /= 1024; i += 1; }
    return v.toFixed(i ? 1 : 0) + " " + units[i];
  }

  // One profile card per taxon, built from BOTH modalities, so a species that
  // was only ever heard appears beside the ones that were seen. Sightings and
  // calls are counted separately, because a photograph and a recorded call are
  // different kinds of evidence and should not be silently added together.
  // The download control for a model the manifest offers. It shows where the
  // model comes from, its licence and size, and, while downloading, how far it
  // has got. A file already in place whose checksum matches is used without
  // downloading. The model is set up on this computer only.
  // Finished download jobs that have already refreshed the page. The server keeps
  // a finished job so its outcome stays readable, so the page refreshes once per
  // job, not every time it sees the job finished.
  var downloadJobsRefreshed = {};

  function renderModelDownloads(host, slotKey) {
    clear(host);
    var status = el("p", { class: "form-hint", role: "status" });
    function fmtMb(n) { return n ? (n / 1048576).toFixed(0) + " MB" : "unknown size"; }
    function paint() {
      apiGet("/models/downloads").then(function (r) {
        clear(host);
        (r.items || []).filter(function (it) { return it.slot === slotKey; }).forEach(function (it) {
          var job = it.job || null;
          var box = el("div", { class: "species-step" });
          box.appendChild(el("div", { class: "kv-list" }, [
            modelKvRow("Model", it.version || it.key),
            modelKvRow("Licence", it.license || "not stated"),
            modelKvRow("Size", fmtMb(it.size_bytes)),
            modelKvRow("Source", it.url || "not stated", "model-file"),
            modelKvRow("Citation", it.citation || "not stated")
          ]));
          var running = job && job.state === "running";
          var label = it.configured ? "Check the file again" : (it.file_present ? "Use the file already here" : "Download");
          var btn = el("button", { type: "button", class: "btn", text: label });
          btn.disabled = !!running;
          btn.addEventListener("click", function () {
            btn.disabled = true;
            status.textContent = "Starting.";
            apiSend("/models/downloads/" + encodeURIComponent(it.key), "POST", {}).then(function () { paint(); })
              .catch(function (e) { status.textContent = "Could not start: " + e.message; btn.disabled = false; });
          });
          box.appendChild(btn);
          if (running) {
            status.textContent = "Downloading " + fmtMb(job.received_bytes) + " of " + fmtMb(job.total_bytes) + ".";
            setTimeout(function () { if (document.body.contains(host)) { paint(); } }, 1500);
          } else if (job) {
            status.textContent = job.message || "";
            var jobId = it.key + ":" + job.started_at;
            if (job.state === "done" && !downloadJobsRefreshed[jobId]) {
              downloadJobsRefreshed[jobId] = true;
              setTimeout(function () { loadBrainModels(); }, 800);
            }
          } else if (it.configured) {
            status.textContent = "Set up on this computer. Sound events are checked by this model.";
          } else {
            status.textContent = "Not set up. Sound events can only pass the confidence floor until it is.";
          }
          box.appendChild(status);
          host.appendChild(box);
        });
      }).catch(function (e) { clear(host); host.appendChild(el("p", { class: "form-hint", text: "Could not read the downloads: " + e.message })); });
    }
    paint();
  }

  // The Prepare control for BioCLIP 2. Prepare runs once in the Train tab's
  // image environment and sets the verifier up on this computer; while it runs
  // the current step is shown, and the page refreshes once when it finishes.
  var bioclipJobsRefreshed = {};

  function renderBioclipPrepare(host) {
    clear(host);
    var status = el("p", { class: "form-hint", role: "status" });
    function paint() {
      apiGet("/models/bioclip").then(function (st) {
        clear(host);
        var box = el("div", { class: "species-step" });
        var kv = el("div", { class: "kv-list" }, [
          modelKvRow("Licence", st.licence || "not stated"),
          modelKvRow("Citation", st.citation || "not stated")
        ]);
        if (st.sidecar) {
          kv.appendChild(modelKvRow("Prepared", fmtTime(st.sidecar.created_at) + ", choosing among " +
            fmtNum(st.sidecar.names) + " species"));
          kv.appendChild(modelKvRow("Export check", "matches PyTorch to within " +
            Number(st.sidecar.parity_max_abs_diff).toExponential(1)));
        }
        box.appendChild(kv);
        var job = st.job;
        var running = job && job.state === "running";
        var envReady = st.vision_environment === "ready";
        var btn = el("button", { type: "button", class: "btn", text: st.prepared ? "Prepare again" : "Prepare" });
        btn.disabled = !!running || !envReady;
        btn.addEventListener("click", function () {
          btn.disabled = true;
          status.textContent = "Starting.";
          apiSend("/models/bioclip/prepare", "POST", {}).then(function () { paint(); })
            .catch(function (e) { status.textContent = "Could not start: " + e.message; btn.disabled = false; });
        });
        box.appendChild(btn);
        if (running) {
          status.textContent = job.step || "Working.";
          setTimeout(function () { if (document.body.contains(host)) { paint(); } }, 2000);
        } else if (job) {
          status.textContent = (job.state === "done" ? "" : "Prepare stopped: ") + (job.message || "") +
            (job.state === "error" ? " The full log is at " + st.log_path + "." : "");
          var jobId = "bioclip:" + job.started_at;
          if (job.state === "done" && !bioclipJobsRefreshed[jobId]) {
            bioclipJobsRefreshed[jobId] = true;
            setTimeout(function () { loadBrainModels(); }, 800);
          }
        } else if (!envReady) {
          status.textContent = "Prepare needs the Train tab's image environment. Install the image training components in the Train tab first.";
        } else if (st.prepared) {
          status.textContent = "Set up on this computer. Prepare again after adding target species or new species to the record.";
        } else {
          status.textContent = "Not set up. Prepare downloads BioCLIP 2 once (about 1.7 GB) and takes several minutes on the processor.";
        }
        box.appendChild(status);
        host.appendChild(box);
      }).catch(function (e) { clear(host); host.appendChild(el("p", { class: "form-hint", text: "Could not read BioCLIP 2's status: " + e.message })); });
    }
    paint();
  }

  // Species profiles, one identity per species. Labels the server resolved to
  // the same taxon are one profile, with every label as written listed as
  // provenance. A label no rule could match stays its own profile, marked
  // unresolved, with the same Map to a species and Keep as its own taxon choices
  // the Train tab offers. The decision is one entry in one file, shared with the
  // Train tab, so it applies there, here and in every report from then on,
  // without changing the record or any model.
  function speciesProfiles(visionEvents, audioEvents) {
    var byTaxon = {};
    var stationNames = {};
    (state.stations || []).forEach(function (s) { stationNames[s.id] = s.station_name || s.id; });

    function add(obs, det, modality) {
      var id = det.identity || null;
      var key = id ? id.key : taxonName(det);
      if (!key) { return; }
      if (!byTaxon[key]) {
        byTaxon[key] = {
          name: id ? id.display : taxonName(det), identity: id, labels: {},
          vision: 0, audio: 0, sum: 0, scored: 0, best: 0, last: null, sites: {}
        };
      }
      var t = byTaxon[key];
      t.labels[taxonName(det)] = (det.identity && det.identity.method) || "unresolved";
      t[modality] += 1;
      if (det.confidence !== null && det.confidence !== undefined) {
        t.sum += Number(det.confidence);
        t.scored += 1;
        t.best = Math.max(t.best, Number(det.confidence));
      }
      if (!t.last || (obs.first_seen && obs.first_seen > t.last)) { t.last = obs.first_seen; }
      if (obs.station_id) { t.sites[obs.station_id] = true; }
    }

    (visionEvents || []).forEach(function (obs) {
      (obs.vision_detections || []).forEach(function (d) { add(obs, d, "vision"); });
    });
    (audioEvents || []).forEach(function (obs) {
      (obs.audio_detections || []).forEach(function (d) { add(obs, d, "audio"); });
    });

    var taxa = Object.keys(byTaxon).map(function (k) { return byTaxon[k]; })
      .sort(function (a, b) { return (b.vision + b.audio) - (a.vision + a.audio); });
    if (!taxa.length) { return el("p", { class: "card-note", text: "No resolved taxa in the record yet." }); }

    var wrap = el("div");
    wrap.appendChild(el("p", { class: "card-note", text:
      "One profile per species. Labels from different models that name the same species are counted together, and every label as written is listed. A label marked unresolved could not be matched to the taxonomic backbone: map it to its species once, here or in the Train tab, and it is counted with that species everywhere, in datasets and reports alike. Your record and your models are not changed." }));
    var grid = el("div", { class: "card-grid" });
    taxa.forEach(function (t) {
      var sites = Object.keys(t.sites).map(function (id) { return stationNames[id] || id; });
      var modes = el("div", { class: "badge-row" });
      if (t.vision) { modes.appendChild(badge(fmtNum(t.vision) + (t.vision === 1 ? " sighting" : " sightings"), "source")); }
      if (t.audio) { modes.appendChild(badge(fmtNum(t.audio) + (t.audio === 1 ? " call" : " calls"), "source")); }
      var id = t.identity || {};
      var methods = Object.keys(t.labels).map(function (l) { return t.labels[l]; });
      if (id.unresolved) { modes.appendChild(badge("unresolved label", "muted")); }
      else if (id.kept) { modes.appendChild(badge("kept as its own taxon", "muted")); }
      if (methods.indexOf("label_map") >= 0) { modes.appendChild(badge("named by your decision", "ok")); }
      var labels = Object.keys(t.labels).sort();
      var card = el("article", { class: "card" }, [
        el("div", { class: "card-title", text: t.name }),
        modes,
        el("div", { class: "card-meta", text: (labels.length === 1 ? "label: " : "labels: ") + labels.join(", ") }),
        el("div", { class: "card-stats", text:
          "mean confidence: " + fmtConfidence(t.scored ? t.sum / t.scored : null) +
          "  best: " + fmtConfidence(t.best) }),
        sites.length ? el("div", { class: "card-meta", text: "recorded at: " + sites.join(", ") }) : null,
        el("div", { class: "card-meta", text: "last recorded: " + fmtTime(t.last) })
      ]);
      card.appendChild(speciesNaming(t));
      grid.appendChild(card);
    });
    wrap.appendChild(grid);
    return wrap;
  }

  // The naming controls on a species profile. An unresolved label can be mapped
  // to a backbone taxon chosen from the search, or kept as its own taxon; a
  // decision already made can be undone. Each label is one entry in the shared
  // label map.
  function speciesNaming(t) {
    var box = el("div", { class: "species-naming" });
    var status = el("p", { class: "form-hint", role: "status" });
    var saved = "Saved. Updating the profiles.";
    function reload() { loadBrainModels(); }
    Object.keys(t.labels).sort().forEach(function (label) {
      var method = t.labels[label];
      var actions = el("div", { class: "correction-actions" });
      if (method === "unresolved") {
        var mapBtn = el("button", { type: "button", class: "btn btn-small", text: "Map " + label + " to a species" });
        var keepBtn = el("button", { type: "button", class: "btn btn-small", text: "Keep as its own taxon" });
        mapBtn.addEventListener("click", function () {
          mapBtn.disabled = true;
          box.insertBefore(trainIdentityPicker(label, status, reload, saved), status);
        });
        keepBtn.addEventListener("click", function () {
          keepBtn.disabled = true;
          trainIdentitySend({ label: label, action: "keep" }, status, reload, saved);
        });
        actions.appendChild(mapBtn);
        actions.appendChild(keepBtn);
      } else if (method === "label_map" || method === "kept_as_label") {
        var undo = el("button", { type: "button", class: "btn btn-small",
          text: "Undo the naming of " + label });
        undo.addEventListener("click", function () {
          undo.disabled = true;
          trainIdentitySend({ label: label, action: "clear" }, status, reload, saved);
        });
        actions.appendChild(undo);
      }
      if (actions.hasChildNodes()) { box.appendChild(actions); }
    });
    box.appendChild(status);
    return box;
  }

  // Brain, Learning: the live longitudinal status with pause and resume, the
  // candidate patterns it has produced, and an audit summary.
  // Paint the candidate-pattern grid into its own region, so a run-now refresh
  // can repaint just this without rebuilding the whole panel.
  function paintPatterns(host, learning) {
    clear(host);
    var all = (learning && learning.patterns) || [];
    // A withdrawn pattern rested on an event that was later deleted. It is kept
    // for the record but no longer offered, so it is listed apart, with why.
    var patterns = all.filter(function (p) { return p.status !== "withdrawn"; });
    var withdrawn = all.filter(function (p) { return p.status === "withdrawn"; });
    if (!patterns.length) {
      host.appendChild(el("p", { class: "card-note", text: "No candidate patterns yet." }));
    } else {
      var grid = el("div", { class: "card-grid" });
      patterns.forEach(function (p) {
        grid.appendChild(el("article", { class: "card" }, [
          el("div", { class: "badge-row" }, [badge("candidate hypothesis", "muted"), badge(p.dream_phase || "", "source"), badge(p.status || "candidate", "status")]),
          el("div", { class: "card-title", text: p.description || p.pattern_type || "pattern" }),
          el("div", { class: "card-stats", text:
            "effect: " + fmtNum(p.effect_size, 2) + " " + (p.effect_size_type || "") +
            "  n: " + fmtNum(p.n) +
            "  span: " + fmtTime(p.data_span_start) + " to " + fmtTime(p.data_span_end) }),
          (p.supporting_observation_ids && p.supporting_observation_ids.length)
            ? el("div", { class: "card-meta", text: fmtNum(p.supporting_observation_ids.length) + " supporting observations" })
            : null
        ]));
      });
      host.appendChild(grid);
    }
    if (withdrawn.length) {
      host.appendChild(el("p", { class: "card-note", text: fmtNum(withdrawn.length) +
        (withdrawn.length === 1 ? " pattern was" : " patterns were") +
        " withdrawn because an event it rested on was deleted. Kept for the record, no longer offered as a hypothesis." }));
      var list = el("div", { class: "kv-list" });
      withdrawn.forEach(function (p) {
        list.appendChild(modelKvRow(p.description || p.pattern_type || "pattern",
          "withdrawn " + fmtTime(p.withdrawn_at) + ": " + (p.withdrawn_reason || "no reason recorded")));
      });
      host.appendChild(list);
    }
  }

  function loadBrainLearning() {
    var host = region("brain-learning");
    clear(host);
    host.appendChild(el("p", { class: "empty-state", text: "Loading learning and audit history." }));

    function auditDesc() {
      return el("p", { class: "settings-desc", text:
        "Evidence of how the system behaved, counted from the stored record. Every figure here is a count or an average over rows already written, never a new measurement and never an interpretation." });
    }

    Promise.all([
      apiGet("/dream/status"),
      apiGet("/brain/learning"),
      apiGet("/analytics" + query({ station_id: state.stationId })),
      apiGet("/brain/audit" + query({ station_id: state.stationId }))
    ]).then(function (res) {
      var status = res[0], learning = res[1], analytics = res[2], audit = res[3];
      clear(host);

      host.appendChild(el("h3", { text: "Longitudinal pass" }));
      host.appendChild(el("p", { class: "card-note", text:
        "It reads the whole verified record for patterns, each offered as a candidate hypothesis. The trend and correlation detectors work on environmental sensor readings, so a station with sensors gives the pass its fullest picture; species co-occurrence and the site baseline still build without them." }));
      var dreamHost = el("div");
      host.appendChild(dreamHost);
      paintDreamStatus(dreamHost, status);

      // Candidate patterns sit directly under the pass that produces them, so the
      // run and its results read as one thing.
      host.appendChild(el("h3", { text: "Candidate patterns" }));
      var patternsHost = el("div");
      host.appendChild(patternsHost);
      paintPatterns(patternsHost, learning);

      host.appendChild(el("h3", { text: "Run now" }));
      var runHost = el("div");
      host.appendChild(runHost);

      host.appendChild(el("h3", { text: "Species data" }));
      var speciesHost = el("div");
      host.appendChild(speciesHost);
      renderSpeciesData(speciesHost);

      host.appendChild(el("h3", { text: "Audit" }));
      host.appendChild(auditDesc());
      var auditHost = el("div");
      host.appendChild(auditHost);
      auditHost.appendChild(auditView(audit, analytics));

      // Per-species model accuracy sits directly above the retraining export it
      // informs: the weakest species are the ones worth exporting and retraining.
      host.appendChild(el("h3", { text: "Model accuracy by species" }));
      var trustHost = el("div");
      host.appendChild(trustHost);
      renderModelTrust(trustHost, audit.model_trust);

      host.appendChild(el("h3", { text: "Export hard cases for outside labelling" }));
      host.appendChild(el("p", { class: "card-note", text:
        "To train a model inside Audtheia from the events experts have reviewed, use the Train tab. This export writes the weakest and most disputed cases to a folder for an outside labelling tool." }));
      var retrainHost = el("div");
      host.appendChild(retrainHost);
      renderRetraining(retrainHost);

      // A run-now action refreshes only the regions its run can change: the
      // pass status, the audit, and the candidate patterns. It never rebuilds
      // the run-now controls, so the outcome message a button just wrote stays
      // on screen. A refresh failure is swallowed rather than allowed to wipe
      // that outcome.
      function refreshData() {
        return Promise.all([
          apiGet("/dream/status"),
          apiGet("/brain/learning"),
          apiGet("/analytics" + query({ station_id: state.stationId })),
          apiGet("/brain/audit" + query({ station_id: state.stationId }))
        ]).then(function (r2) {
          clear(dreamHost); paintDreamStatus(dreamHost, r2[0]);
          clear(auditHost); auditHost.appendChild(auditView(r2[3], r2[2]));
          renderModelTrust(trustHost, r2[3].model_trust);
          paintPatterns(patternsHost, r2[1]);
        }).catch(function () { /* keep the run-now outcome visible on a refresh error */ });
      }

      renderRunNowControls(runHost, refreshData);
    }).catch(function (e) { setState(host, "empty-state", "Could not load learning: " + e.message); });
  }

  // Retraining exports: gather the weakest and most disputed detections into a
  // folder a person can correct and train from. The counts are previewed first,
  // from the same selection the export itself uses, so nothing is written until
  // someone has seen what they are about to get.
  function renderRetraining(host) {
    clear(host);
    var block = el("div", { class: "info-block" });
    block.appendChild(el("p", { class: "settings-desc", text:
      "A monitoring system earns its accuracy back by learning from the cases it handled worst. This gathers the weakest detections, the ones the desktop verifier disputed, and anything the station could not classify, and writes them out with their labels and boxes already in place, ready to be corrected and trained on." }));
    block.appendChild(el("p", { class: "card-note", text:
      "The labels in an export are the models' own guesses, chosen precisely because they are doubtful. Treat every one as a question to answer, not as truth. A detection that turns out to be an organism the model has never been trained on is the most valuable item in the folder." }));

    var thresholdInput = el("input", { type: "number", class: "form-input", step: "0.05", min: "0", max: "1", value: "0.45" });
    var counts = el("div", { class: "kv-list" });
    var message = el("p", { class: "form-message" });

    function refresh() {
      clear(counts);
      counts.appendChild(el("p", { class: "card-note", text: "Counting candidates." }));
      apiGet("/brain/retraining/candidates" + query({
        station_id: state.stationId, confidence_below: thresholdInput.value || 0.45
      })).then(function (c) {
        clear(counts);
        [["vision", "Visual frames to review", visionBtn], ["acoustic", "Audio clips to review", audioBtn]].forEach(function (row) {
          var group = c[row[0]] || {};
          var total = group.detections || 0;
          var reasons = Object.keys(group.by_reason || {}).map(function (k) {
            return humanize(k) + " " + fmtNum(group.by_reason[k]);
          }).join(", ");
          counts.appendChild(modelKvRow(row[1], total
            ? fmtNum(total) + " from " + fmtNum(group.events || 0) + " events" + (reasons ? " (" + reasons + ")" : "")
            : "nothing to write"));
          // Nothing to export means the button is not offered, rather than
          // offering it and answering with a refusal.
          row[2].disabled = !total;
        });
      }).catch(function (e) { setState(counts, "card-note", "Could not count candidates: " + e.message); });
    }

    function runExport(kind, force) {
      message.textContent = "Writing the " + kind + " package.";
      apiSend("/brain/retraining/export", "POST", {
        kind: kind,
        station_id: state.stationId || null,
        confidence_below: Number(thresholdInput.value) || 0.45,
        force: !!force
      }).then(function (r) {
        if (r.already_exists) {
          // The same detections were exported before, so nothing was rewritten.
          clear(message);
          message.appendChild(el("span", { text:
            "These exact " + fmtNum(r.detections) + " detections were already exported to " + r.path +
            ". Nothing was written again. " }));
          message.appendChild(el("button", {
            type: "button", class: "btn btn-small", text: "Export a fresh copy anyway",
            onclick: function () { runExport(kind, true); }
          }));
          return;
        }
        var made = kind === "vision"
          ? fmtNum(r.images) + " images with " + fmtNum(r.annotations) + " boxes"
          : fmtNum(r.clips) + " clips across " + fmtNum(r.labels) + " labels";
        message.textContent = "Wrote " + made + " to " + r.path +
          (r.missing_media ? " (" + fmtNum(r.missing_media) + " files were missing from storage)" : "");
      }).catch(function (e) { message.textContent = "Could not export: " + e.message; });
    }

    var refreshBtn = el("button", { type: "button", class: "btn", text: "Count candidates" });
    refreshBtn.addEventListener("click", refresh);
    var visionBtn = el("button", { type: "button", class: "btn btn-primary", text: "Export visual package" });
    visionBtn.addEventListener("click", function () { runExport("vision"); });
    var audioBtn = el("button", { type: "button", class: "btn btn-primary", text: "Export audio package" });
    audioBtn.addEventListener("click", function () { runExport("acoustic"); });

    block.appendChild(el("label", { class: "form-field" }, [
      el("span", { class: "form-label", text: "Treat a detection as weak below this confidence" }),
      thresholdInput,
      el("span", { class: "form-hint", text: "Detections the desktop verifier disputed, and records the station could not classify, are always included whatever this is set to." })
    ]));
    block.appendChild(counts);
    block.appendChild(el("div", { class: "form-actions" }, [refreshBtn, visionBtn, audioBtn]));
    block.appendChild(message);
    block.appendChild(el("p", { class: "form-hint", text:
      "Each package holds a README with the steps to follow. A retrained desktop model is pointed at from the settings; a retrained field model must first be compiled to the accelerator's own format, which is a one-time build step on an x86 Linux machine and never something a deployed station does." }));

    host.appendChild(block);
    refresh();
  }

  // The audit view: evidence of how the system behaved, all of it counted from
  // rows already stored. Where a stage has not run yet it says so plainly,
  // rather than showing a zero that could be misread as a result.
  function auditView(audit, analytics) {
    var wrap = el("div");
    var verdicts = audit.verification || {};
    var confidence = audit.confidence || {};
    var byModality = confidence.by_modality || {};

    // "Verified share" is the automated desktop verifier only. When it has not run
    // the card says so rather than showing 0.0%, because an absence and a zero are
    // different claims; expert identifications are counted on their own line below.
    var expertSummary = audit.expert || {};
    wrap.appendChild(metricRow([
      metricCard("Events", fmtNum(audit.events)),
      metricCard("Species", fmtNum(analytics && analytics.species_richness)),
      metricCard("Visual verified (two-model check)", verdicts.with_verdict
        ? fmtNum(verdicts.verified || 0) + " of " + fmtNum(verdicts.with_verdict)
        : "none run"),
      metricCard("Audio cleared (confidence gate)", (audit.acoustic_gate || {}).events
        ? fmtNum(audit.acoustic_gate.cleared || 0) + " of " + fmtNum(audit.acoustic_gate.events)
        : "none"),
      metricCard("Expert IDs", fmtNum(expertSummary.targets || 0))
    ]));

    // Expert identifications are human verdicts. They are shown on their own line
    // and never folded into the automated "Verified share" above, because a
    // person's judgement and a model's re-score are different kinds of claim. This
    // is what keeps a 0.0% automated share from reading as "nothing is trusted"
    // when a reviewer has already confirmed detections by hand.
    var expert = audit.expert || {};
    var expBlock = el("div", { class: "info-block" });
    expBlock.appendChild(el("div", { class: "card-title", text: "Expert identifications" }));
    expBlock.appendChild(el("p", { class: "settings-desc", text:
      "What a human reviewer has confirmed, relabelled, or rejected. These are counted here as their own producer and are never merged into the automated verifier's share above, because a person's identification and a model's re-score are different claims with different provenance." }));
    if (expert.available === false) {
      expBlock.appendChild(el("p", { class: "card-note", text:
        "This record predates the corrections store, so no expert identification can be counted here yet." }));
    } else if (!expert.targets) {
      expBlock.appendChild(el("p", { class: "card-note", text:
        "No expert identification has been recorded yet. Confirm, relabel, or reject a detection on Detections or Audio and it is counted here." }));
    } else {
      var ekv = el("div", { class: "kv-list" });
      ekv.appendChild(modelKvRow("Events with an expert identification", fmtNum(expert.observations_with_correction)));
      ekv.appendChild(modelKvRow("Confirmed", fmtNum(expert.confirm)));
      ekv.appendChild(modelKvRow("Relabelled", fmtNum(expert.relabel)));
      ekv.appendChild(modelKvRow("Rejected", fmtNum(expert.reject)));
      expBlock.appendChild(ekv);
      expBlock.appendChild(el("p", { class: "card-note", text:
        "The first line counts events; Confirmed, Relabelled, and Rejected count individual corrected targets, so they can differ when one event carries more than one verdict." }));
    }
    wrap.appendChild(expBlock);

    // How often the desktop verifier reached the same conclusion as the field.
    var verBlock = el("div", { class: "info-block" });
    verBlock.appendChild(el("div", { class: "card-title", text: "Desktop verification" }));
    verBlock.appendChild(el("p", { class: "settings-desc", text:
      "How often the desktop verifier, re-scoring an event's saved frames, reached the same conclusion as the field station's screening model. This is the automated verifier only; a human reviewer's identifications are counted separately under Expert identifications above. A disagreement is not an error: it is the desktop correcting a fast field call, and it is recorded rather than hidden." }));
    if (verdicts.not_run) {
      verBlock.appendChild(el("p", { class: "card-note", text:
        fmtNum(verdicts.not_run) + (verdicts.not_run === 1 ? " event was" : " events were") +
        " processed while no desktop verification model was configured, so no second model checked them. They are left out of the figures below. Configure a verification model, then use Re-verify in Run now." }));
    }
    var acoustic = audit.acoustic_gate || {};
    if (acoustic.events) {
      verBlock.appendChild(el("p", { class: "card-note", text:
        "Sound events that took only the confidence floor are not part of these figures, because no second model checked them; sound events checked by a second sound model are. " +
        fmtNum(acoustic.cleared || 0) + " of " + fmtNum(acoustic.events) + " cleared it." }));
    }
    if (!verdicts.with_verdict) {
      verBlock.appendChild(el("p", { class: "card-note", text:
        "No desktop verification model has checked an event yet, so there is nothing to compare. These figures fill in once a verification model is configured and runs over the record." }));
    } else {
      var vkv = el("div", { class: "kv-list" });
      vkv.appendChild(modelKvRow("Events with a verdict", fmtNum(verdicts.with_verdict)));
      vkv.appendChild(modelKvRow("Cleared for the longitudinal pass", fmtNum(verdicts.verified)));
      vkv.appendChild(modelKvRow("Agreed with the field call", fmtNum(verdicts.agree)));
      vkv.appendChild(modelKvRow("Overruled the field call", fmtNum(verdicts.disagree)));
      vkv.appendChild(modelKvRow("No field label to compare", fmtNum(verdicts.not_comparable)));
      vkv.appendChild(modelKvRow("Frames scored", fmtNum(verdicts.frames_scored)));
      vkv.appendChild(modelKvRow("Frame agreement", verdicts.frame_agreement_fraction === null ||
        verdicts.frame_agreement_fraction === undefined ? "not applicable" : fmtPct(verdicts.frame_agreement_fraction)));
      vkv.appendChild(modelKvRow("Mean verifier confidence", fmtConfidence(verdicts.mean_verifier_confidence)));
      verBlock.appendChild(vkv);
    }
    wrap.appendChild(verBlock);

    // What the field station's deterministic checks did with each record.
    var qc = audit.qc || {};
    var qcBlock = el("div", { class: "info-block" });
    qcBlock.appendChild(el("div", { class: "card-title", text: "Quality control" }));
    qcBlock.appendChild(el("p", { class: "settings-desc", text:
      "What the field station's deterministic checks did with each record. A deferred record is one the station could not classify on its own and passed to the desktop, with its reason recorded." }));
    qcBlock.appendChild(el("p", { class: "card-note", text:
      "\"Passed\" means the checks finalized the record; \"pending\" means capture saved it but quality control has not run on it yet. Use \"Finalize quality control\" in the Run now controls above to clear pending records now." }));
    var states = countsToBars(qc.by_state);
    if (states.length) { qcBlock.appendChild(barChart(states, { title: "events by quality state" })); }
    var reasons = countsToBars(qc.by_reason);
    if (reasons.length) {
      qcBlock.appendChild(el("p", { class: "card-note", text: "Why records were deferred:" }));
      qcBlock.appendChild(barChart(reasons, { title: "deferral reasons" }));
    } else {
      qcBlock.appendChild(el("p", { class: "card-note", text: "No record has been deferred." }));
    }
    wrap.appendChild(qcBlock);

    // How sure the models were, kept separate by modality.
    var confBlock = el("div", { class: "info-block" });
    confBlock.appendChild(el("div", { class: "card-title", text: "Detection confidence" }));
    confBlock.appendChild(el("p", { class: "settings-desc", text:
      "How sure the models were about each recognised detection, kept separate by modality because a camera's score and an acoustic score are not the same measurement." }));
    var ckv = el("div", { class: "kv-list" });
    ["vision", "audio"].forEach(function (modality) {
      var s = byModality[modality] || { n: 0 };
      ckv.appendChild(modelKvRow(humanize(modality) + " detections", s.n
        ? fmtNum(s.n) + " scored, mean " + fmtConfidence(s.mean) +
          ", range " + fmtConfidence(s.min) + " to " + fmtConfidence(s.max)
        : "none recorded"));
    });
    confBlock.appendChild(ckv);
    var buckets = countsToBars(confidence.buckets, true);
    if (buckets.length) { confBlock.appendChild(barChart(buckets, { title: "confidence distribution" })); }
    wrap.appendChild(confBlock);

    // Events per month with that month's mean confidence, so drift is visible.
    var trend = audit.trend || [];
    if (trend.length) {
      var tBlock = el("div", { class: "info-block" });
      tBlock.appendChild(el("div", { class: "card-title", text: "Over time" }));
      tBlock.appendChild(el("p", { class: "settings-desc", text:
        "Events per month with that month's mean detection confidence, so a drift in how certain the models are over a deployment is visible rather than hidden inside one overall average." }));
      var tkv = el("div", { class: "kv-list" });
      trend.forEach(function (row) {
        tkv.appendChild(modelKvRow(row.period, fmtNum(row.events) + " events, mean confidence " +
          fmtConfidence(row.mean_confidence) + ", " + fmtNum(row.verified) + " verified by the two-model check, " +
          fmtNum(row.acoustic_cleared || 0) + " cleared by the acoustic gate"));
      });
      tBlock.appendChild(tkv);
      wrap.appendChild(tBlock);
    }

    // What produced each row, which is what makes a result reproducible later.
    // Two different kinds of provenance are shown apart, because they are set in
    // different ways: model VERSIONS a person types in Settings, and reference
    // DATES that the fetch stamps automatically. Mixing them read as if a date
    // were a version, which was confusing.
    var versions = audit.versions || {};
    function versionRows(host, rows) {
      var kv = el("div", { class: "kv-list" });
      rows.forEach(function (pair) {
        var counts = versions[pair[0]] || {};
        var parts = Object.keys(counts).map(function (k) { return k + " (" + fmtNum(counts[k]) + ")"; });
        kv.appendChild(modelKvRow(pair[1], parts.length ? parts.join(", ") : "none recorded"));
      });
      host.appendChild(kv);
    }

    var verBlock2 = el("div", { class: "info-block" });
    verBlock2.appendChild(el("div", { class: "card-title", text: "Provenance of the stored rows" }));
    verBlock2.appendChild(el("p", { class: "settings-desc", text:
      "What produced each stored row, so a result can be reproduced later. Two different kinds are shown separately: the model versions you set, and the dates the offline reference data was fetched." }));

    verBlock2.appendChild(el("div", { class: "card-meta", text: "Model versions" }));
    verBlock2.appendChild(el("p", { class: "form-hint", text:
      "The version of each model that produced the row. You set these per model in Settings; \"not stated\" means the version was blank when the row was produced. Worth filling in before a deployment you intend to publish." }));
    versionRows(verBlock2, [
      ["screening_model_version", "Field screening model"],
      ["acoustic_model_version", "Acoustic model"],
      ["rfdetr_version", "Desktop verifier"]
    ]);

    verBlock2.appendChild(el("div", { class: "card-meta", text: "Reference-data fetch dates" }));
    verBlock2.appendChild(el("p", { class: "form-hint", text:
      "These are not versions you type. Each is the date the GBIF or IUCN reference data was current when it was fetched, stamped so a result stays reproducible against that data vintage. \"not stated\" means the record was captured before that data was fetched, or its species name did not match GBIF. Run Species data, Fetch reference data (and correct any misspelled names) to fill them; they update on their own." }));
    versionRows(verBlock2, [
      ["gbif_snapshot_date", "GBIF backbone snapshot date"],
      ["iucn_fetch_date", "IUCN status fetch date"]
    ]);
    wrap.appendChild(verBlock2);

    if (audit.note) { wrap.appendChild(el("p", { class: "card-note", text: audit.note })); }
    return wrap;
  }

  // Per-species model accuracy: the inferred model-quality layer. Every value is
  // derived from expert reviews and is tagged inference, keyed to a model
  // version, and never written into the measured record. A low accuracy for a
  // species is a fine-tuning target, so the table is sorted with the weakest
  // species first, right beside the retraining export that acts on them.
  function renderModelTrust(host, mt) {
    clear(host);
    var block = el("div", { class: "info-block" });
    var head = el("div", { class: "card-title" }, [
      el("span", { text: "Model accuracy by species" }),
      badge("inferred", "source")
    ]);
    block.appendChild(head);
    block.appendChild(el("p", { class: "settings-desc", text:
      "How often each model was right about a species, judged by your own expert reviews. This is inferred, not measured: it is computed from confirmed, relabelled, and rejected detections and is never written back onto the record, and it changes no salience value or pass result. A low accuracy means the model is weak on that species, so the weakest species are listed first as fine-tuning targets. Every figure is tied to the model version that produced the call." }));

    if (!mt || mt.empty) {
      block.appendChild(el("p", { class: "card-note", text: (mt && mt.reason) ||
        "No expert reviews yet, so no model accuracy can be computed. Confirm, relabel, or reject detections on Detections or Audio and this fills in." }));
      host.appendChild(block);
      return;
    }

    if (mt.scope) {
      block.appendChild(el("p", { class: "form-hint", text: "Scope: " + mt.scope + "." }));
    }

    // Group the species rows by the model that produced them, so each model's
    // rollups sit above only its own species. The rows arrive already sorted with
    // the lowest accuracy first, and grouping preserves that order within a model.
    var groups = {};
    var order = [];
    (mt.species || []).forEach(function (r) {
      var key = r.model_version || "";
      if (!groups[key]) { groups[key] = []; order.push(key); }
      groups[key].push(r);
    });

    order.forEach(function (key) {
      var rollup = (mt.models || {})[key] || {};
      var modelLabel = rollup.model_version || key || "version not recorded";
      var modelBlock = el("div", { class: "trust-model" });
      modelBlock.appendChild(el("div", { class: "card-meta", text: "Model: " + modelLabel }));
      modelBlock.appendChild(metricRow([
        metricCard("Overall (micro)", rollup.micro == null ? "-" : fmtPct(rollup.micro)),
        metricCard("Per-species (macro)", rollup.macro == null ? "-" : fmtPct(rollup.macro)),
        metricCard("Species reviewed", fmtNum(rollup.species)),
        metricCard("Reviews", fmtNum(rollup.reviewed))
      ]));
      modelBlock.appendChild(el("p", { class: "form-hint", text:
        "Overall weights every reviewed detection equally; per-species averages the species so a weakness on a rarely-seen one is not hidden by a common one. A gap between them points to an uneven model." }));

      var table = el("table", { class: "trust-table" });
      var thead = el("thead");
      thead.appendChild(el("tr", {}, [
        el("th", { text: "Species" }),
        el("th", { class: "num", text: "Reviews" }),
        el("th", { class: "num", text: "Confirmed" }),
        el("th", { class: "num", text: "Relabelled" }),
        el("th", { class: "num", text: "Rejected" }),
        el("th", { class: "num", text: "Accuracy" }),
        el("th", { class: "num", text: "Cautious low" }),
        el("th", { text: "Confused with" })
      ]));
      table.appendChild(thead);
      var tbody = el("tbody");
      groups[key].forEach(function (r) {
        // Small-n rows are shown but de-emphasized: the prior tempers them, yet a
        // handful of reviews is weaker evidence than many, and the eye should know.
        var smallN = (r.reviewed || 0) < 5;
        var confused = Object.keys(r.confused_with || {})
          .map(function (name) { return name + " (" + r.confused_with[name] + ")"; })
          .join(", ") || "-";
        tbody.appendChild(el("tr", { class: smallN ? "muted-row" : "" }, [
          el("td", { text: r.species_label || r.species_key }),
          el("td", { class: "num", text: fmtNum(r.reviewed) }),
          el("td", { class: "num", text: fmtNum(r.confirms) }),
          el("td", { class: "num", text: fmtNum(r.relabels) }),
          el("td", { class: "num", text: fmtNum(r.rejects) }),
          el("td", { class: "num", text: r.accuracy == null ? "-" : fmtPct(r.accuracy) }),
          el("td", { class: "num", text: r.wilson_lower == null ? "-" : fmtPct(r.wilson_lower) }),
          el("td", { text: confused })
        ]));
      });
      table.appendChild(tbody);
      modelBlock.appendChild(table);
      block.appendChild(modelBlock);
    });

    block.appendChild(el("p", { class: "form-hint", text:
      "\"Accuracy\" is a Laplace-smoothed precision, so a single review reads as neither 0 nor 100 percent; \"Cautious low\" is a conservative lower bound for the same species. The species at the top are the fine-tuning targets: export the weak and disputed cases below and retrain to raise them, keyed to a model version so the improvement is provable." }));
    host.appendChild(block);
  }

  // Turn a {label: count} map into sorted bar-chart rows. Fixed-order maps such
  // as a confidence histogram keep their natural order instead of being sorted
  // by size, because the order is the meaning.
  function countsToBars(counts, keepOrder) {
    var rows = Object.keys(counts || {}).map(function (k) {
      return { label: keepOrder ? k : humanize(k), value: counts[k] };
    });
    return keepOrder ? rows : rows.sort(function (a, b) { return b.value - a.value; });
  }

  function meanAcrossModalities(byModality) {
    var sum = 0, n = 0;
    Object.keys(byModality || {}).forEach(function (m) {
      var s = byModality[m];
      if (s && s.n) { sum += s.mean * s.n; n += s.n; }
    });
    return n ? sum / n : null;
  }

  // On-demand controls for the stages the capture-time scheduler would otherwise
  // run: the longitudinal pass, quality control, verification, and reports. The
  // scheduler only advances while capture is running and counts elapsed
  // capture-thread time, so a desktop that captures in short bursts never reaches
  // a weekly cadence; these run each stage now and report what it did. The scope
  // follows the station filter, so a control run while viewing one station acts on
  // that station, and one run while viewing all stations acts on all of them.
  function renderRunNowControls(host, onAfterRun) {
    clear(host);
    var block = el("div", { class: "info-block" });
    block.appendChild(el("p", { class: "settings-desc", text:
      "Run a processing stage now instead of waiting for the capture-time schedule. Each reports what it did, or that nothing was eligible. The longitudinal pass reads the whole verified record; the others follow the station filter above." }));
    var row = el("div", { class: "control-row" });
    var result = el("p", { class: "card-note", text: "" });

    function scopeQuery() {
      return state.stationId ? query({ station_id: state.stationId }) : "";
    }

    function runControl(label, path, describe, body) {
      var btn = el("button", { type: "button", class: "btn", text: label });
      btn.addEventListener("click", function () {
        var buttons = row.querySelectorAll("button");
        Array.prototype.forEach.call(buttons, function (b) { b.disabled = true; });
        result.textContent = label + ": working...";
        function reenable() { Array.prototype.forEach.call(buttons, function (b) { b.disabled = false; }); }
        apiSend(path + scopeQuery(), "POST", body || {}).then(function (r) {
          // Write the outcome first, then refresh only the data regions. The
          // refresh no longer rebuilds this control block, so the message stays
          // on screen instead of being wiped by a full panel rebuild.
          result.textContent = describe(r) || (r && r.note) || (label + ": done.");
          if (typeof onAfterRun === "function") {
            var done = onAfterRun();
            if (done && typeof done.then === "function") { done.then(reenable, reenable); }
            else { reenable(); }
          } else {
            reenable();
          }
        }).catch(function (e) {
          reenable();
          result.textContent = label + " could not run: " + e.message;
        });
      });
      return btn;
    }

    row.appendChild(runControl("Run longitudinal pass", "/dream/run", function (r) {
      var msg = "Longitudinal pass " + (r.status || "ran") + ": " +
        fmtNum(r.observations_consolidated) + " consolidated, " +
        fmtNum(r.salience_scored) + " scored, " +
        fmtNum(r.patterns_emitted) + " candidate pattern(s). " +
        (r.narration_available ? "" : "Language model unavailable, so no narration. ") +
        "Candidate patterns are hypotheses, never findings.";
      // When the pass found nothing, say plainly why, from the counted record.
      if (r.patterns_emitted === 0 && r.diagnostics && r.diagnostics.reason) {
        msg += " " + r.diagnostics.reason;
      }
      return msg;
    }));
    row.appendChild(runControl("Finalize quality control", "/qc/run", function (r) {
      return r.finalized ? "Finalized quality control on " + fmtNum(r.finalized) + " record(s)."
        : "No record was awaiting quality control.";
    }));
    row.appendChild(runControl("Run verification", "/verify/run", function (r) {
      return r.verified ? "Checked " + fmtNum(r.verified) + " new observation(s)."
        : "No observation was waiting for verification, or no desktop verification model is configured.";
    }));
    row.appendChild(runControl("Generate report (PDF)", "/reports/run", function (r) {
      var made = (r.formats || []).join(", ");
      return made ? "Wrote a " + made + " report to the reports folder (bundle " + (r.bundle || "") + "). See the Reports tab."
        : "No report output was produced.";
    }, { formats: ["pdf"] }));

    block.appendChild(row);
    block.appendChild(result);
    block.appendChild(renderReverify(onAfterRun));
    host.appendChild(block);
  }

  // Re-verify the visual events no second model checked. It replaces only the
  // desktop's own verdict for each event; the observation the station wrote is
  // never changed. It is offered only when a verification model is configured,
  // because a second model is the whole point of verifying.
  function renderReverify(onAfterRun) {
    var box = el("div", { class: "species-step" });
    var note = el("p", { class: "card-note", text: "Checking which events no second model has checked." });
    var btn = el("button", { type: "button", class: "btn", text: "Re-verify events no model checked" });
    // A second action for events judged to disagree only because the field label
    // was not yet matched to a species. It appears only when there are some.
    var matchNote = el("p", { class: "card-note", text: "" });
    var matchBtn = el("button", { type: "button", class: "btn", text: "Re-verify events whose labels now match" });
    var out = el("p", { class: "card-note", role: "status", text: "" });
    btn.disabled = true;
    matchNote.hidden = true;
    matchBtn.hidden = true;
    box.appendChild(note);
    box.appendChild(btn);
    box.appendChild(matchNote);
    box.appendChild(matchBtn);
    box.appendChild(out);

    function paint() {
      apiGet("/verify/status" + query({ station_id: state.stationId })).then(function (st) {
        var c = st.visual || {};
        var a = st.audio || {};
        var unchecked = (c.not_run || 0);
        var sounds = (a.gate_only || 0);
        var lines = [];
        var ready = 0;
        if (st.verifier_configured) {
          lines.push(fmtNum(unchecked) + (unchecked === 1 ? " visual event was" : " visual events were") +
            " processed before a verification model was configured; re-verifying checks them with " +
            (st.verifier_version || "the configured model") + ".");
          ready += unchecked;
        } else if (unchecked) {
          lines.push(fmtNum(unchecked) + (unchecked === 1 ? " visual event has" : " visual events have") +
            " not been checked by a second model, and no visual verification model is configured yet.");
        }
        if (st.acoustic_verifier_configured) {
          lines.push(fmtNum(sounds) + (sounds === 1 ? " sound event" : " sound events") +
            " passed only the confidence floor; re-verifying checks them with " +
            (st.acoustic_verifier_version || "the sound verification model") + ".");
          ready += sounds;
          if (a.no_clip) {
            lines.push(fmtNum(a.no_clip) + (a.no_clip === 1 ? " sound event has" : " sound events have") +
              " no stored clip, so no second model can listen to it; only the confidence floor applies.");
          }
        }
        if (!st.verifier_configured && !st.acoustic_verifier_configured) {
          lines.push("No desktop verification model is configured, so there is nothing to re-verify with yet. Set one in Brain, Models and Memory.");
        } else {
          lines.push("Re-verifying replaces only the desktop verdict; the station's own record is not changed.");
        }
        note.textContent = lines.join(" ");
        btn.disabled = !ready;
        var resolved = st.now_resolved || 0;
        matchNote.hidden = matchBtn.hidden = !resolved;
        matchBtn.disabled = !resolved;
        if (resolved) {
          matchNote.textContent = fmtNum(resolved) + (resolved === 1 ? " event was" : " events were") +
            " recorded as disagreeing with the second model, but the field call and the second model's call now" +
            " name the same species, usually because a model label was matched to a species after the event was" +
            " verified. Re-verifying compares them again.";
        }
      }).catch(function (e) { note.textContent = "Could not read the verification status: " + e.message; });
    }

    function rerun(scope, button) {
      btn.disabled = matchBtn.disabled = true;
      out.textContent = "Re-verifying.";
      apiSend("/verify/rerun", "POST", { scope: scope, station_id: state.stationId || null }).then(function (r) {
        out.textContent = (r && r.note) || "Done.";
        paint();
        if (typeof onAfterRun === "function") { onAfterRun(); }
      }).catch(function (e) { out.textContent = "Could not re-verify: " + e.message; paint(); });
    }
    btn.addEventListener("click", function () { rerun("not_run"); });
    matchBtn.addEventListener("click", function () { rerun("now_resolved"); });
    paint();
    return box;
  }

  // The two guided species-data setup steps: building the taxonomic index that
  // relabelling searches, and fetching per-species GBIF and IUCN reference data.
  // Each runs in the background on the desktop; this reads its status and, while a
  // job runs, repolls so progress updates without a manual reload. The steps
  // replace the command-line scripts so a non-programmer never needs a terminal.
  function renderSpeciesData(host) {
    clear(host);
    var block = el("div", { class: "info-block" });
    block.appendChild(el("p", { class: "settings-desc", text:
      "Prepare the species data Audtheia uses offline at run time. Each step runs in the background and reports progress here; you can leave this page while one runs." }));
    var indexHost = el("div");
    var targetHost = el("div", { class: "species-step" });
    var refHost = el("div", { class: "species-step" });
    block.appendChild(indexHost);
    block.appendChild(targetHost);
    block.appendChild(refHost);
    host.appendChild(block);

    function stillHere(node) { return state.activePanel === "brain" && document.body.contains(node); }

    // Poll a config push to the Pi until it finishes, then report the outcome.
    // A push reuses the provisioning status endpoint, so the states are the same
    // ones the connect flow reports.
    function pollPush(sid, btn, msg) {
      apiGet("/stations/" + encodeURIComponent(sid) + "/provision/status").then(function (s) {
        if (s.state === "running") {
          if (stillHere(msg)) { window.setTimeout(function () { pollPush(sid, btn, msg); }, 2000); }
          return;
        }
        btn.disabled = false;
        if (s.state === "succeeded") {
          msg.textContent = "Configuration pushed to the Pi; it applies on the station's next start.";
        } else {
          msg.textContent = "The push did not finish (" + (s.state || "unknown") + "). It is safe to try again.";
        }
      }).catch(function (e) { btn.disabled = false; msg.textContent = "Could not read push status: " + e.message; });
    }

    // Poll a station sync until it finishes, then report what was pulled. The
    // background job stores its result, so this reads the same status the
    // automatic loop and any other caller would see.
    function pollSync(sid, btn, msg) {
      apiGet("/stations/" + encodeURIComponent(sid) + "/sync").then(function (s) {
        if (s.status === "running") {
          if (stillHere(msg)) {
            msg.textContent = s.message || "Pulling the station's records.";
            window.setTimeout(function () { pollSync(sid, btn, msg); }, 1500);
          }
          return;
        }
        btn.disabled = false;
        if (s.status === "error") {
          msg.textContent = "Sync did not finish: " + (s.error || "unknown") + ". It is safe to try again.";
          return;
        }
        var r = s.result || {};
        if (r.skipped) { msg.textContent = r.reason || "Nothing to sync."; return; }
        var conf = r.confirmed || {};
        var obs = conf.observations || 0;
        var media = r.media || {};
        var line = "Synced " + obs + " event" + (obs === 1 ? "" : "s");
        if (media.fetched) { line += ", " + media.fetched + " media file" + (media.fetched === 1 ? "" : "s"); }
        if (media.failed) { line += " (" + media.failed + " media not fetched)"; }
        msg.textContent = line + ".";
      }).catch(function (e) { btn.disabled = false; msg.textContent = "Could not read sync status: " + e.message; });
    }

    // The target-species editor: add or remove the species each station is
    // looking for. The reference fetch covers these and the field model is
    // trained on them, so this is where a person declares them without editing a
    // configuration file by hand.
    function paintTargets() {
      apiGet("/settings").then(function (r) {
        clear(targetHost);
        var stations = ((r.config || {}).stations) || [];
        targetHost.appendChild(el("div", { class: "card-title", text: "Target species (what each station is looking for)" }));
        targetHost.appendChild(el("p", { class: "form-hint", text:
          "The species a station targets. The reference fetch covers these, and a field model is trained on them. Use the correct scientific name so it matches GBIF." }));
        if (!stations.length) { targetHost.appendChild(el("p", { class: "card-note", text: "No stations configured yet." })); return; }
        stations.forEach(function (st) {
          var sid = st.station_id;
          var targets = st.target_species || [];
          // Each station is a foldable, softly shadowed card, so a long list of
          // stations stays compact and scannable. It opens by default when it
          // has no targets yet, so a first-time setup is not hidden.
          var summaryText = (st.station_name || sid) + "  (" +
            (targets.length ? fmtNum(targets.length) + (targets.length === 1 ? " target species" : " target species") : "no targets yet") + ")";
          var body = el("div", { class: "fold-body" });

          var chips = el("div", { class: "badge-row" });
          if (!targets.length) { chips.appendChild(el("span", { class: "card-note", text: "none yet" })); }
          targets.forEach(function (name) {
            var chip = el("button", { type: "button", class: "btn btn-small", text: name + "  ×", title: "Remove " + name });
            chip.addEventListener("click", function () {
              chip.disabled = true;
              apiSend("/settings/stations/" + encodeURIComponent(sid) + "/target-species/" + encodeURIComponent(name), "DELETE")
                .then(function () { paintTargets(); paintRef(); })
                .catch(function (e) { chip.disabled = false; window.alert("Could not remove: " + e.message); });
            });
            chips.appendChild(chip);
          });
          body.appendChild(chips);

          var input = el("input", { type: "text", class: "form-input", placeholder: "scientific name, for example Aplysina fistularis" });
          var add = el("button", { type: "button", class: "btn btn-small", text: "Add species" });
          function doAdd() {
            var name = input.value.trim();
            if (!name) { return; }
            add.disabled = true;
            apiSend("/settings/stations/" + encodeURIComponent(sid) + "/target-species", "POST", { name: name })
              .then(function () { input.value = ""; add.disabled = false; paintTargets(); paintRef(); })
              .catch(function (e) { add.disabled = false; window.alert("Could not add: " + e.message); });
          }
          add.addEventListener("click", doAdd);
          input.addEventListener("keydown", function (e) { if (e.key === "Enter") { e.preventDefault(); doAdd(); } });
          body.appendChild(el("div", { class: "control-row" }, [input, add]));

          // Push the current configuration down to this station's Pi. A config
          // edit reaches a field station only when it is pushed, so this sends
          // the updated settings over the station's already-authorized key.
          var pushMsg = el("p", { class: "form-hint", text:
            "Editing here updates the desktop. For a Pi field station, push the change down so the Pi applies it on its next start. A station whose Pi has not been connected yet will say so." });
          var push = el("button", { type: "button", class: "btn btn-small", text: "Push changes to Pi" });
          push.addEventListener("click", function () {
            push.disabled = true;
            pushMsg.textContent = "Pushing the configuration to the Pi.";
            apiSend("/stations/" + encodeURIComponent(sid) + "/push-config", "POST", {})
              .then(function () { pollPush(sid, push, pushMsg); })
              .catch(function (e) { push.disabled = false; pushMsg.textContent = e.message; });
          });
          body.appendChild(el("div", { class: "control-row" }, [push]));
          body.appendChild(pushMsg);

          // Pull this field station's captured records and media to the desktop
          // now. A connected station is also pulled automatically whenever it is
          // reachable; this is the manual trigger and a place to watch progress.
          var syncMsg = el("p", { class: "form-hint", text:
            "Pull this station's captured records and media to the desktop. A connected station is pulled automatically when reachable; use this to pull now. A station whose Pi has not been connected yet will say so." });
          var syncBtn = el("button", { type: "button", class: "btn btn-small", text: "Sync now" });
          syncBtn.addEventListener("click", function () {
            syncBtn.disabled = true;
            syncMsg.textContent = "Pulling the station's records and media.";
            apiSend("/stations/" + encodeURIComponent(sid) + "/sync", "POST", {})
              .then(function () { pollSync(sid, syncBtn, syncMsg); })
              .catch(function (e) { syncBtn.disabled = false; syncMsg.textContent = e.message; });
          });
          body.appendChild(el("div", { class: "control-row" }, [syncBtn]));
          body.appendChild(syncMsg);

          // Cards start folded, so a long station list opens as a compact,
          // scannable set of one-line summaries; a person opens the one they
          // want. The open state is not stored, so nothing is persisted.
          var card = el("details", { class: "fold-card" }, [
            el("summary", { text: summaryText }),
            body
          ]);
          targetHost.appendChild(card);
        });
      }).catch(function (e) { clear(targetHost); targetHost.appendChild(el("p", { class: "card-note", text: "Could not read target species: " + e.message })); });
    }

    function paintIndex() {
      apiGet("/species/index/status").then(function (s) {
        clear(indexHost);
        var job = s.job || {};
        indexHost.appendChild(el("div", { class: "card-title", text: "Taxonomic index (species search for relabelling)" }));
        var line;
        if (s.index_present) {
          line = "Built: " + (s.index_names != null ? fmtNum(s.index_names) + " names" : "present") +
            ". Relabelling a detection can search species.";
        } else if (!s.backbone_present) {
          line = "Not built, and the backbone file is missing. Fetch the backbone during setup, then build the index.";
        } else {
          line = "Not built. Relabelling to a corrected species needs this; confirm, reject and per-frame review already work without it.";
        }
        indexHost.appendChild(el("p", { class: "card-note", text: line }));
        if (job.status === "running") {
          var pct = job.progress != null ? Math.round(job.progress * 100) + "%  " : "";
          indexHost.appendChild(el("p", { class: "card-note", text: "Building: " + pct + (job.message || "working") }));
        } else {
          if (job.status === "done" && job.result) {
            indexHost.appendChild(el("p", { class: "card-note", text: "Last build indexed " + fmtNum(job.result.names) + " names." }));
          } else if (job.status === "error") {
            indexHost.appendChild(el("p", { class: "card-note", text: "Last build did not finish: " + job.error }));
          }
          if (s.backbone_present) {
            var label = s.index_present ? "Rebuild index" : "Build index";
            var btn = el("button", { type: "button", class: "btn", text: label });
            btn.addEventListener("click", function () {
              btn.disabled = true;
              apiSend("/species/index/build" + (s.index_present ? query({ force: true }) : ""), "POST", {})
                .then(function () { paintIndex(); })
                .catch(function (e) { btn.disabled = false; indexHost.appendChild(el("p", { class: "card-note", text: e.message })); });
            });
            indexHost.appendChild(btn);
            indexHost.appendChild(el("p", { class: "form-hint", text:
              "Building reads the whole backbone once and takes several minutes." }));
          }
        }
        if (job.status === "running" && stillHere(indexHost)) { window.setTimeout(paintIndex, 3000); }
      }).catch(function (e) {
        clear(indexHost);
        indexHost.appendChild(el("p", { class: "card-note", text: "Could not read index status: " + e.message }));
      });
    }

    function paintRef() {
      apiGet("/species/reference/status").then(function (s) {
        clear(refHost);
        var job = s.job || {};
        var targets = s.target_species || [];
        var detected = s.detected_species || [];
        var toFetch = targets.length + detected.length;
        refHost.appendChild(el("div", { class: "card-title", text: "Reference data (names, occurrence, conservation status)" }));
        refHost.appendChild(el("p", { class: "card-note", text:
          fmtNum(s.references_stored) + " species on file. " + targets.length + " target species configured, and " +
          detected.length + " species already detected in your record. The fetch covers both." }));
        refHost.appendChild(el("p", { class: "form-hint", text:
          "GBIF naming and the global occurrence count need no account. The IUCN token only adds the Red List conservation status: " +
          (s.iucn_token_present
            ? "a token is set, so status will be fetched."
            : "no token is set, so status stays blank until you add one in Settings.") }));
        if (job.status === "running") {
          refHost.appendChild(el("p", { class: "card-note", text: "Fetching: " + (job.message || "working") }));
        } else {
          if (job.status === "done" && job.result) {
            var r = job.result;
            refHost.appendChild(el("p", { class: "card-note", text:
              "Last fetch: " + fmtNum(r.fetched) + " stored, " + fmtNum(r.cached) + " already on file, " +
              fmtNum(r.unmatched) + " not matched by GBIF, " + fmtNum(r.failed) + " failed." +
              (r.stamped_existing ? "  " + fmtNum(r.stamped_existing) + " existing record(s) stamped with snapshot dates." : "") }));
          } else if (job.status === "error") {
            refHost.appendChild(el("p", { class: "card-note", text: "Last fetch did not finish: " + job.error }));
          }
          var btn = el("button", { type: "button", class: "btn", text: "Fetch reference data" });
          if (!toFetch) { btn.disabled = true; }
          btn.addEventListener("click", function () {
            btn.disabled = true;
            apiSend("/species/reference/fetch", "POST", {})
              .then(function () { paintRef(); })
              .catch(function (e) { btn.disabled = false; refHost.appendChild(el("p", { class: "card-note", text: e.message })); });
          });
          refHost.appendChild(btn);
          refHost.appendChild(el("p", { class: "form-hint", text: toFetch
            ? "This reaches out to GBIF and IUCN once per species and needs an internet connection; it is the one online step. It covers your configured target species and the species already in your record, and stamps snapshot dates on matching records. A misspelled name will not match GBIF, so correct labels first for those to fill."
            : "Nothing to fetch yet: add target species to a station in Settings, or capture some detections, then the fetch covers them." }));
        }
        if (job.status === "running" && stillHere(refHost)) { window.setTimeout(paintRef, 3000); }
      }).catch(function (e) {
        clear(refHost);
        refHost.appendChild(el("p", { class: "card-note", text: "Could not read reference status: " + e.message }));
      });
    }

    paintIndex();
    paintTargets();
    paintRef();
  }

  // Keep the longitudinal pass current without rebuilding the whole panel: only
  // this block is redrawn, and only while a pass is actually running, so the page
  // never jumps or flickers under someone who is reading it.
  function paintDreamStatus(hostEl, status) {
    clear(hostEl);
    hostEl.appendChild(dreamStatusView(status));
    if (state.dreamTimer) { window.clearTimeout(state.dreamTimer); state.dreamTimer = null; }
    var active = status && status.active;
    if (!active || active.status !== "running") { return; }
    state.dreamTimer = window.setTimeout(function () {
      if (state.activePanel !== "brain" || !document.body.contains(hostEl)) { return; }
      apiGet("/dream/status")
        .then(function (next) { paintDreamStatus(hostEl, next); })
        .catch(function () { /* a missed poll simply leaves the last status shown */ });
    }, POLL_INTERVAL_MS);
  }

  function dreamStatusView(status) {
    var active = status.active;
    var wrap = el("div", { class: "dream-status" });
    if (!active) {
      var passes = status.passes || [];
      if (!passes.length) {
        wrap.appendChild(el("p", { class: "card-note", text: "No longitudinal pass has run yet." }));
        return wrap;
      }
      // Summarize the most recent pass with its real figures, so the box reports
      // what the last run did rather than only a phase word.
      var p = passes[0];
      wrap.appendChild(el("div", { class: "card-stats", text:
        "Last pass: " + (p.status || "unknown") +
        "   phase " + (p.phase_reached || "unknown") +
        "   " + fmtNum(p.cycles_completed) + " cycle(s)" +
        "   " + fmtNum(p.work_budget_consumed) + " record(s) consolidated" }));
      wrap.appendChild(el("p", { class: "card-meta", text: "ran " + fmtTime(p.ended_at || p.started_at) }));
      wrap.appendChild(el("p", { class: "form-hint", text:
        "This box reports the run itself. Any hypotheses the pass proposed appear below under Candidate patterns, and the site baselines it builds appear under Models and Memory, Site memory. With few events a pass consolidates the record and scores salience but proposes no statistical patterns yet; those need enough events to clear the evidence thresholds." }));
      return wrap;
    }
    wrap.appendChild(el("div", { class: "card-stats", text:
      "phase: " + (active.phase_reached || "unknown") +
      "  cycle: " + fmtNum(active.cycles_completed) +
      "  status: " + (active.status || "unknown") }));
    var controls = el("div", { class: "control-row" });
    var pause = el("button", { type: "button", class: "btn", text: "Pause after this cycle" });
    pause.addEventListener("click", function () {
      pause.disabled = true;
      apiSend("/dream/" + encodeURIComponent(active.id) + "/pause", "POST").then(loaders.brain).catch(function (e) {
        pause.disabled = false; window.alert("Could not pause: " + e.message);
      });
    });
    var resume = el("button", { type: "button", class: "btn", text: "Resume" });
    resume.addEventListener("click", function () {
      resume.disabled = true;
      apiSend("/dream/" + encodeURIComponent(active.id) + "/resume", "POST").then(loaders.brain).catch(function (e) {
        resume.disabled = false; window.alert("Could not resume: " + e.message);
      });
    });
    if (active.status === "paused") { controls.appendChild(resume); }
    else { controls.appendChild(pause); }
    wrap.appendChild(controls);
    return wrap;
  }

  // Brain, Skills: user-authored rules, filterable by tier, with create and edit.
  // Skills are always written by a person here; nothing on this panel generates
  // one. Each skill carries a type that decides which tier evaluates it, which is
  // what keeps a measured flag and an interpretive note on their proper sides.
  //
  // The Brain panel refreshes on a timer for its live parts. This flag tells that
  // refresh to leave an open create or edit form alone, so typing is never wiped
  // out by a background reload.
  var skillFormOpen = false;

  // Starter skills a person can insert and then edit. Each one is already on the
  // correct tier, so the collection teaches the field-versus-desktop rule by
  // example rather than by asking someone to read it first. Every field skill
  // below is a pure function of a value measured in the record it is looking at;
  // every desktop skill reasons about ecology or across records, and so is
  // recorded as labelled inference.
  var SKILL_TEMPLATES = [
    {
      title: "Low-confidence detection review",
      trigger_condition: "The screening model's confidence for a detection is below 0.45.",
      instruction: "Flag the observation as low confidence so it is reviewed before the record is relied on, and so its frames become candidates for retraining.",
      tier: "deterministic_flag",
      why: "Catches shaky calls, including organisms the model was never trained on."
    },
    {
      title: "Thermal stress watch",
      trigger_condition: "Water temperature is above 29 degrees Celsius.",
      instruction: "Flag the observation as a possible thermal stress event.",
      tier: "deterministic_flag",
      why: "A measured threshold on a sensor channel, so the station can decide it alone."
    },
    {
      title: "Unusually long event",
      trigger_condition: "The event lasted longer than 120 seconds.",
      instruction: "Flag the observation for behavioural review.",
      tier: "deterministic_flag",
      why: "Long events often hold behaviour worth watching rather than a simple pass-through."
    },
    {
      title: "Night-time activity",
      trigger_condition: "The event's timestamp falls between 20:00 and 04:00 UTC.",
      instruction: "Flag the observation as a night-time detection.",
      tier: "deterministic_flag",
      why: "Separates nocturnal activity without asserting anything about why."
    },
    {
      title: "Possible new arrival",
      trigger_condition: "A taxon is recorded that does not appear anywhere in this station's first 30 days of record.",
      instruction: "Note it as a possible new arrival at this site, and state what it would take to confirm that.",
      tier: "interpretive",
      why: "Needs memory of other records, so it belongs on the desktop."
    },
    {
      title: "Off-target taxon",
      trigger_condition: "A detection resolves to a taxon that is not in this station's target species list.",
      instruction: "Note that the identification falls outside what the model was trained for, and that it may be a misclassification worth checking.",
      tier: "interpretive",
      why: "The likeliest way a misclassified or unknown organism surfaces for a human."
    },
    {
      title: "Substrate competition",
      trigger_condition: "A sponge is detected in the same event as coral.",
      instruction: "Note the potential competition for substrate between them.",
      tier: "interpretive",
      why: "An ecological reading, so it is stored as inference and never as measurement."
    },
    {
      title: "Heard but never seen",
      trigger_condition: "A taxon has acoustic detections at a site but no visual detections there.",
      instruction: "Note the gap between the two modalities and suggest whether camera placement or timing could explain it.",
      tier: "interpretive",
      why: "Compares across records and modalities, which only the desktop can do."
    }
  ];

  // What a skill is, and what it honestly cannot do. Folded away so it is there
  // for a first-time reader without standing in the way afterwards.
  function skillsGuidance() {
    var box = el("details", { class: "info-block skills-guidance" }, [
      el("summary", { text: "What a skill is, and what it cannot do" })
    ]);
    box.appendChild(el("p", { class: "settings-desc", text:
      "A skill is a reusable rule you write once and Audtheia applies to every observation. It has a trigger (when to use it) and an instruction (what to do), and it runs in one of two places." }));

    var tiers = el("div", { class: "kv-list" });
    tiers.appendChild(modelKvRow("Field, deterministic flag",
      "Runs on the station. May use only values measured in the record in front of it: confidence, sensor readings, duration, timestamps, counts. Its output is a measured flag."));
    tiers.appendChild(modelKvRow("Desktop, interpretive",
      "Runs on your computer. May reason about ecology and across many records. Everything it writes is stored as labelled inference, never as measurement."));
    box.appendChild(tiers);

    box.appendChild(el("p", { class: "form-label", text: "Limits worth knowing before you write one" }));
    var limits = el("ul", { class: "skills-limits" });
    [
      "A skill cannot make a model recognise a species it was never trained on. To teach it something new, flag the examples with a skill and then retrain on them.",
      "A field skill has no memory of other observations and no ecological knowledge. If your rule needs either, it belongs on the desktop.",
      "Skills annotate and flag. They never change what is captured, and they never delete anything.",
      "No skill can reach the internet. Audtheia runs offline by design.",
      "Write triggers that are specific and testable. \"When something looks unusual\" cannot be evaluated; \"when confidence is below 0.45\" can."
    ].forEach(function (line) { limits.appendChild(el("li", { text: line })); });
    box.appendChild(limits);
    return box;
  }

  // The starter collection, offered as cards that open a prefilled form.
  function showSkillTemplates(host, tier) {
    skillFormOpen = true;
    clear(host);
    host.appendChild(el("p", { class: "settings-desc", text:
      "Pick a starting point, then edit it to match your site. Each one is already set to the tier it must run on." }));
    var grid = el("div", { class: "card-grid" });
    SKILL_TEMPLATES.forEach(function (t) {
      grid.appendChild(el("article", { class: "card" }, [
        el("div", { class: "badge-row" }, [
          badge(t.tier === "interpretive" ? "desktop" : "field", "source"),
          badge(t.tier === "interpretive" ? "interpretive" : "deterministic flag", "status")
        ]),
        el("div", { class: "card-title", text: t.title }),
        el("div", { class: "card-stats", text: "When: " + t.trigger_condition }),
        el("div", { class: "card-stats", text: "Do: " + t.instruction }),
        el("div", { class: "card-meta", text: t.why }),
        el("div", { class: "card-actions" }, [
          el("button", {
            type: "button", class: "btn btn-small btn-primary", text: "Use this",
            // No id, so the form opens as a new skill with these values filled in.
            onclick: function () { showSkillForm(host, tier, { title: t.title, trigger_condition: t.trigger_condition, instruction: t.instruction, tier: t.tier }); }
          })
        ])
      ]));
    });
    host.appendChild(grid);
    host.appendChild(el("div", { class: "form-actions" }, [
      el("button", { type: "button", class: "btn", text: "Back to skills", onclick: function () { renderSkills(host, tier); } })
    ]));
  }

  function loadBrainSkills() {
    var host = region("brain-skills");
    var filters = region("brain-skills-filters");
    if (filters && !filters.hasChildNodes()) {
      var sel = el("select", { class: "filter-station", "aria-label": "Skill tier" });
      [["", "All tiers"], ["deterministic_flag", "Field, deterministic flag"], ["interpretive", "Desktop, interpretive"]].forEach(function (o) {
        sel.appendChild(el("option", { value: o[0], text: o[1] }));
      });
      sel.addEventListener("change", function () { renderSkills(host, sel.value); });
      filters.appendChild(el("label", { class: "filter-field" }, [el("span", { text: "Tier" }), sel]));
      filters.appendChild(el("button", {
        type: "button", class: "btn btn-primary", text: "New skill",
        onclick: function () { showSkillForm(host, sel.value, null); }
      }));
      filters.appendChild(el("button", {
        type: "button", class: "btn", text: "Start from an example",
        onclick: function () { showSkillTemplates(host, sel.value); }
      }));
    }
    // A background refresh must not close a form the person is filling in.
    if (!skillFormOpen) { renderSkills(host, ""); }
  }

  // The narrow condition vocabulary the field engine compiles, mirrored here so
  // the builder can only offer choices the engine accepts. Keeping it in one
  // place means the interface and the engine never drift apart.
  var CONDITION_SOURCES = [
    ["observation", "An observation value"],
    ["detection", "A detection confidence"],
    ["channel", "A sensor channel reading"],
    ["time", "The time of day"]
  ];
  var CONDITION_FIELDS = {
    observation: [
      ["screening_confidence", "screening confidence"],
      ["duration", "event duration (seconds)"],
      ["frame_count", "number of frames"],
      ["audio_true_duration_seconds", "audio duration (seconds)"],
      ["salience_provisional", "provisional salience"]
    ],
    detection: [["confidence", "confidence"]],
    time: [["hour_utc", "hour of day (UTC, 0 to 23)"]]
  };
  var CONDITION_OPS = [
    ["lt", "is below"], ["lte", "is at most"], ["gt", "is above"],
    ["gte", "is at least"], ["between", "is between"], ["outside", "is outside"]
  ];
  var CONDITION_AGGREGATES = [["max", "the strongest"], ["min", "the weakest"]];

  function opLabel(op) {
    for (var i = 0; i < CONDITION_OPS.length; i += 1) { if (CONDITION_OPS[i][0] === op) { return CONDITION_OPS[i][1]; } }
    return op;
  }

  // A stored condition rendered in plain words, so a saved skill reads as a rule
  // rather than as raw JSON.
  function describeCondition(cond) {
    if (!cond) { return null; }
    var subject;
    if (cond.source === "observation") { subject = "the observation's " + labelFor(CONDITION_FIELDS.observation, cond.field); }
    else if (cond.source === "detection") { subject = "the " + labelFor(CONDITION_AGGREGATES, cond.aggregate || "max") + " detection " + labelFor(CONDITION_FIELDS.detection, cond.field); }
    else if (cond.source === "channel") { subject = "the " + cond.field + " channel reading"; }
    else if (cond.source === "time") { subject = "the hour of day (UTC)"; }
    else { subject = cond.field; }
    var value = Array.isArray(cond.value) ? cond.value.join(" and ") : cond.value;
    return subject + " " + opLabel(cond.op) + " " + value;
  }

  function labelFor(pairs, key) {
    for (var i = 0; i < pairs.length; i += 1) { if (pairs[i][0] === key) { return pairs[i][1]; } }
    return key;
  }

  function parseStoredCondition(raw) {
    if (!raw) { return null; }
    if (typeof raw === "object") { return raw; }
    try { return JSON.parse(raw); } catch (e) { return null; }
  }

  function renderSkills(host, tier) {
    // Showing the list means no form is open, so the background refresh may
    // repaint the panel again.
    skillFormOpen = false;
    clear(host);
    host.appendChild(el("p", { class: "empty-state", text: "Loading skills." }));
    apiGet("/brain/skills" + query({ tier: tier })).then(function (skills) {
      clear(host);
      host.appendChild(skillsGuidance());
      host.appendChild(el("p", { class: "settings-desc", text:
        "A field skill runs on the station during quality control: when its condition holds for an event, it records a flag that stands beside the measurement. New captures are flagged automatically; use Apply skills to existing records to run the current field skills over events already captured. An interpretive skill runs on the desktop and is applied when the language model is available; its output is recorded as labeled inference." }));
      host.appendChild(el("button", {
        type: "button", class: "btn", text: "Apply skills to existing records",
        onclick: function () { applySkills(host, tier); }
      }));

      if (!skills.length) {
        host.appendChild(el("p", { class: "empty-state", text:
          "No skills defined yet. Use Start from an example to insert one and edit it, or New skill to write your own." }));
        return;
      }
      var grid = el("div", { class: "card-grid" });
      skills.forEach(function (s) {
        var cond = parseStoredCondition(s.condition);
        var flagged = Number(s.flagged_events || 0);
        grid.appendChild(el("article", { class: "card" }, [
          el("div", { class: "badge-row" }, [
            badge(s.tier === "interpretive" ? "desktop" : "field", "source"),
            badge(s.tier, "status"),
            (s.tier === "deterministic_flag")
              ? badge(flagged === 1 ? "1 event flagged" : fmtNum(flagged) + " events flagged", flagged ? "source" : "muted")
              : null
          ]),
          el("div", { class: "card-title", text: s.title }),
          el("div", { class: "card-stats", text: "When: " + s.trigger_condition }),
          el("div", { class: "card-stats", text: "Do: " + s.instruction }),
          (s.tier === "deterministic_flag")
            ? el("div", { class: "card-meta", text: cond ? ("Runs when: " + describeCondition(cond)) : "No condition set yet, so this skill records nothing until one is added." })
            : null,
          el("div", { class: "card-actions" }, [
            el("button", { type: "button", class: "btn btn-small", text: "Edit", onclick: function () { showSkillForm(host, tier, s); } }),
            el("button", { type: "button", class: "btn btn-small", text: "Delete", onclick: function () { deleteSkill(host, tier, s); } })
          ])
        ]));
      });
      host.appendChild(grid);
    }).catch(function (e) { setState(host, "empty-state", "Could not load skills: " + e.message); });
  }

  function applySkills(host, tier) {
    var msg = el("p", { class: "form-message", text: "Applying field skills to existing records." });
    host.appendChild(msg);
    apiSend("/brain/skills/apply" + (state.stationId ? query({ station_id: state.stationId }) : ""), "POST", {})
      .then(function (r) {
        msg.textContent = "Scanned " + fmtNum(r.scanned) + " record(s); " + fmtNum(r.flags) +
          " skill flag(s) now stand on the record. Open a detection to see its flags.";
        // Refresh the counts on the cards, keeping the outcome message visible.
        window.setTimeout(function () { renderSkills(host, tier); }, 1200);
      })
      .catch(function (e) { msg.textContent = "Could not apply skills: " + e.message; });
  }

  // The create and edit form. With no existing skill it authors a new one;
  // given one it edits it in place, keeping the skill's identity.
  function showSkillForm(host, tier, existing) {
    // Mark a form as open so the background refresh does not repaint over it.
    skillFormOpen = true;
    clear(host);
    // An existing skill carries an id, so it is edited in place. A starter
    // template carries values but no id, so the same form opens prefilled and
    // creates a new skill instead of overwriting anything.
    var isEdit = !!(existing && existing.id);

    function field(labelText, control) {
      return el("label", { class: "form-field" }, [el("span", { class: "form-label", text: labelText }), control]);
    }

    var titleInput = el("input", { type: "text", class: "form-input", maxLength: 200, value: existing ? existing.title : "" });
    var triggerInput = el("textarea", { class: "form-input", rows: 2 });
    triggerInput.value = existing ? existing.trigger_condition : "";
    var instructionInput = el("textarea", { class: "form-input", rows: 3 });
    instructionInput.value = existing ? existing.instruction : "";

    var tierSelect = el("select", { class: "form-input", "aria-label": "Skill type" });
    [["deterministic_flag", "Field, deterministic flag (runs on the station)"],
     ["interpretive", "Desktop, interpretive (runs on the desktop)"]].forEach(function (o) {
      var opt = el("option", { value: o[0], text: o[1] });
      if (existing && existing.tier === o[0]) { opt.selected = true; }
      tierSelect.appendChild(opt);
    });

    // The condition builder: the same narrow vocabulary the field engine
    // compiles, offered as dropdowns so a non-programmer can author a runnable
    // rule without writing JSON or touching a config file.
    var existingCond = existing ? parseStoredCondition(existing.condition) : null;

    var sourceSel = el("select", { class: "form-input", "aria-label": "Condition source" });
    CONDITION_SOURCES.forEach(function (o) {
      var opt = el("option", { value: o[0], text: o[1] });
      if (existingCond && existingCond.source === o[0]) { opt.selected = true; }
      sourceSel.appendChild(opt);
    });

    var fieldSel = el("select", { class: "form-input", "aria-label": "Condition field" });
    var channelInput = el("input", { type: "text", class: "form-input", placeholder: "channel name, for example water_temperature" });
    if (existingCond && existingCond.source === "channel") { channelInput.value = existingCond.field || ""; }

    var aggSel = el("select", { class: "form-input", "aria-label": "Which detection" });
    CONDITION_AGGREGATES.forEach(function (o) {
      var opt = el("option", { value: o[0], text: o[1] });
      if (existingCond && (existingCond.aggregate || "max") === o[0]) { opt.selected = true; }
      aggSel.appendChild(opt);
    });

    var opSel = el("select", { class: "form-input", "aria-label": "Comparison" });
    CONDITION_OPS.forEach(function (o) {
      var opt = el("option", { value: o[0], text: o[1] });
      if (existingCond && existingCond.op === o[0]) { opt.selected = true; }
      opSel.appendChild(opt);
    });

    var v1 = el("input", { type: "number", step: "any", class: "form-input", "aria-label": "Value" });
    var v2 = el("input", { type: "number", step: "any", class: "form-input", "aria-label": "Second value" });
    if (existingCond) {
      if (Array.isArray(existingCond.value)) { v1.value = existingCond.value[0]; v2.value = existingCond.value[1]; }
      else if (existingCond.value !== undefined && existingCond.value !== null) { v1.value = existingCond.value; }
    }

    var aggField = field("Which detection", aggSel);
    var fieldField = field("Field", fieldSel);
    var channelField = field("Channel name", channelInput);
    var v2Field = field("and", v2);

    function populateFields() {
      var src = sourceSel.value;
      clear(fieldSel);
      var opts = CONDITION_FIELDS[src] || [];
      opts.forEach(function (o) {
        var opt = el("option", { value: o[0], text: o[1] });
        if (existingCond && existingCond.field === o[0]) { opt.selected = true; }
        fieldSel.appendChild(opt);
      });
      fieldField.style.display = (src === "observation" || src === "detection") ? "" : "none";
      channelField.style.display = (src === "channel") ? "" : "none";
      aggField.style.display = (src === "detection") ? "" : "none";
    }

    function syncOpValues() {
      var twoValued = (opSel.value === "between" || opSel.value === "outside");
      v2Field.style.display = twoValued ? "" : "none";
    }

    sourceSel.addEventListener("change", populateFields);
    opSel.addEventListener("change", syncOpValues);

    var builder = el("div", { class: "info-block" }, [
      el("p", { class: "form-hint", text:
        "A field skill runs only from this structured condition, never from the prose above, because a station that acted on a sentence would be interpreting. Leave the value empty to save the skill without a runnable condition yet." }),
      field("When (source)", sourceSel),
      fieldField, channelField, aggField,
      field("Comparison", opSel),
      field("Value", v1),
      v2Field
    ]);

    function syncTierVisibility() {
      builder.style.display = (tierSelect.value === "deterministic_flag") ? "" : "none";
    }
    tierSelect.addEventListener("change", syncTierVisibility);

    function buildCondition() {
      if (tierSelect.value !== "deterministic_flag") { return { ok: true, value: null }; }
      var src = sourceSel.value;
      var fld = (src === "channel") ? channelInput.value.trim() : (src === "time" ? "hour_utc" : fieldSel.value);
      var primary = v1.value.trim();
      // An empty value means no runnable condition yet, which is allowed.
      if (primary === "") { return { ok: true, value: null }; }
      if (!fld) { return { ok: false, error: "Choose a field for the condition, or clear the value to save without one." }; }
      var op = opSel.value;
      var value;
      if (op === "between" || op === "outside") {
        var a = parseFloat(v1.value), b = parseFloat(v2.value);
        if (isNaN(a) || isNaN(b)) { return { ok: false, error: "A between or outside comparison needs two numbers." }; }
        value = [a, b];
      } else {
        var n = parseFloat(v1.value);
        if (isNaN(n)) { return { ok: false, error: "The value must be a number." }; }
        value = n;
      }
      var cond = { source: src, field: fld, op: op, value: value };
      if (src === "detection") { cond.aggregate = aggSel.value; }
      return { ok: true, value: cond };
    }

    var message = el("p", { class: "form-message" });
    var save = el("button", { type: "button", class: "btn btn-primary", text: isEdit ? "Save changes" : "Create skill" });
    save.addEventListener("click", function () {
      var cond = buildCondition();
      if (!cond.ok) { message.textContent = cond.error; return; }
      var body = {
        title: titleInput.value.trim(),
        trigger_condition: triggerInput.value.trim(),
        instruction: instructionInput.value.trim(),
        tier: tierSelect.value,
        condition: cond.value
      };
      if (!body.title || !body.trigger_condition || !body.instruction) {
        message.textContent = "Title, trigger, and instruction are all required.";
        return;
      }
      save.disabled = true;
      message.textContent = "Saving.";
      var req = isEdit
        ? apiSend("/brain/skills/" + encodeURIComponent(existing.id), "PUT", body)
        : apiSend("/brain/skills", "POST", body);
      req.then(function () { renderSkills(host, tier); })
         .catch(function (e) { save.disabled = false; message.textContent = "Could not save: " + e.message; });
    });
    var cancel = el("button", { type: "button", class: "btn", text: "Cancel", onclick: function () { renderSkills(host, tier); } });

    host.appendChild(el("div", { class: "skill-form card" }, [
      el("div", { class: "card-title", text: isEdit ? "Edit skill" : "New skill" }),
      field("Title", titleInput),
      field("When to use (trigger)", triggerInput),
      field("How to apply (instruction)", instructionInput),
      field("Type", tierSelect),
      el("p", { class: "form-hint", text: "A deterministic flag is a pure function of a measured value and runs on the station. An interpretive skill reasons on the desktop, and its output is recorded as labeled inference." }),
      el("p", { class: "form-hint", text: "A skill flags and annotates; it cannot teach a model to recognise something it was never trained on, and it never alters or deletes what was captured." }),
      builder,
      message,
      el("div", { class: "form-actions" }, [save, cancel])
    ]));

    // Set the initial visibility and field lists to match the loaded values.
    populateFields();
    syncOpValues();
    syncTierVisibility();
  }

  function deleteSkill(host, tier, s) {
    if (!window.confirm('Delete the skill "' + s.title + '"?')) { return; }
    apiSend("/brain/skills/" + encodeURIComponent(s.id), "DELETE").then(function () {
      renderSkills(host, tier);
    }).catch(function (e) { setState(host, "empty-state", "Could not delete: " + e.message); });
  }

  // Reports: existing bundles, and a form that asks the backend to produce a
  // new one in the background.
  loaders.reports = function () {
    var actions = region("reports-actions");
    if (actions && !actions.hasChildNodes()) { actions.appendChild(reportForm()); }
    var host = region("reports-list");
    clear(host);
    host.appendChild(el("p", { class: "empty-state", text: "Loading reports." }));
    apiGet("/reports").then(function (r) {
      clear(host);
      var bundles = r.bundles || [];
      var dir = r.reports_dir || "";
      // The separator the machine uses, taken from its own path, so the on-disk
      // location reads naturally on Windows or on the Pi.
      var sep = dir.indexOf("\\") !== -1 ? "\\" : "/";
      if (dir) {
        host.appendChild(el("p", { class: "form-hint", text:
          "Reports are saved on this computer at: " + dir + ". You can open a file below, or open that folder directly." }));
      }
      if (!bundles.length) { host.appendChild(el("p", { class: "empty-state", text: "No reports generated yet." })); return; }
      bundles.forEach(function (b) {
        var files = el("div", { class: "file-row" });
        (b.files || []).forEach(function (f) {
          // Show a readable file name, but link through the full path so it opens.
          files.appendChild(el("a", { class: "file-link", href: API + "/reports/file" + query({ path: b.name + "/" + f }),
            text: (f === "report.pdf" ? "Open PDF report" : f), target: "_blank", rel: "noopener" }));
        });
        if (!(b.files || []).length) {
          files.appendChild(el("p", { class: "card-note", text:
            "This report has no downloadable files. If you asked for a PDF and it is missing, the model runtime or fpdf2 may have failed; check the language model status, or regenerate." }));
        }
        var del = el("button", { type: "button", class: "btn btn-small", text: "Delete report" });
        del.addEventListener("click", function () {
          if (!window.confirm('Delete the report "' + b.name + '"? This removes only this report bundle, not any captured data.')) { return; }
          del.disabled = true;
          apiSend("/reports/" + encodeURIComponent(b.name), "DELETE")
            .then(function () { loaders.reports(); })
            .catch(function (e) { del.disabled = false; window.alert("Could not delete the report: " + e.message); });
        });
        host.appendChild(el("article", { class: "card" }, [
          el("div", { class: "card-title", text: b.name }),
          el("div", { class: "card-meta", text: "generated: " + fmtTime(b.modified_utc) }),
          el("div", { class: "card-meta", text: "saved at: " + (dir ? dir + sep + b.name : b.name) }),
          files,
          el("div", { class: "card-actions" }, [del])
        ]));
      });
    }).catch(function (e) { setState(host, "empty-state", "Could not load reports: " + e.message); });
  };

  function reportForm() {
    var form = el("form", { class: "report-form" });
    // The station the report covers, chosen here and shown, so a report is never
    // scoped by a choice made on another tab.
    var stationSel = el("select", { "aria-label": "Station" });
    stationSel.appendChild(el("option", { value: "", text: "All stations" }));
    apiGet("/stations").then(function (list) {
      (list || []).forEach(function (st) {
        stationSel.appendChild(el("option", { value: st.id, text: st.station_name || st.id }));
      });
    }).catch(function () {});
    var start = el("input", { type: "date", "aria-label": "Start date" });
    var end = el("input", { type: "date", "aria-label": "End date" });
    // Format choice: pick the polished PDF, the raw CSV data bundle, or both.
    // PDF is on by default because it is the report a person reads and shares.
    var pdfBox = el("input", { type: "checkbox", checked: true, "aria-label": "PDF report" });
    pdfBox.checked = true;
    var csvBox = el("input", { type: "checkbox", "aria-label": "CSV data bundle" });
    var submit = el("button", { type: "submit", class: "btn btn-primary", text: "Generate report" });
    var note = el("span", { class: "form-note" });
    form.appendChild(el("label", { class: "filter-field" }, [el("span", { text: "Station" }), stationSel]));
    form.appendChild(el("label", { class: "filter-field" }, [el("span", { text: "From" }), start]));
    form.appendChild(el("label", { class: "filter-field" }, [el("span", { text: "To" }), end]));
    form.appendChild(el("label", { class: "filter-field" }, [pdfBox, el("span", { text: "PDF report" })]));
    form.appendChild(el("label", { class: "filter-field" }, [csvBox, el("span", { text: "CSV data" })]));
    form.appendChild(submit);
    form.appendChild(note);
    form.appendChild(el("span", { class: "form-hint", text: "The PDF is the readable report, with a summary and charts. CSV is the raw data for your own analysis. Choose either or both." }));
    form.addEventListener("submit", function (ev) {
      ev.preventDefault();
      var formats = [];
      if (pdfBox.checked) { formats.push("pdf"); }
      if (csvBox.checked) { formats.push("csv"); }
      if (!formats.length) { note.textContent = "Choose at least one format: PDF, CSV, or both."; return; }
      if (start.value && end.value && end.value < start.value) {
        note.textContent = "The end date is before the start date.";
        return;
      }
      submit.disabled = true;
      note.textContent = "Generating the report.";
      // The To date includes its whole day, so the window sent ends at the start
      // of the following day.
      var endExclusive = null;
      if (end.value) {
        var d = new Date(end.value + "T00:00:00Z");
        d.setUTCDate(d.getUTCDate() + 1);
        endExclusive = d.toISOString().slice(0, 10);
      }
      apiGet("/reports").then(function (before) {
        var known = {};
        ((before && before.bundles) || []).forEach(function (b) { known[b.name] = true; });
        return apiSend("/reports", "POST", {
          station_id: stationSel.value || null,
          start: start.value || null,
          end: endExclusive,
          formats: formats
        }).then(function () {
          // The report is built in the background; the list is read again until
          // the new one appears, for up to three minutes.
          var tries = 0;
          function check() {
            tries += 1;
            apiGet("/reports").then(function (r) {
              // Ready means the new report holds every file asked for, not only
              // that its folder exists: the folder appears before its files do.
              var fresh = ((r && r.bundles) || []).some(function (b) {
                if (known[b.name]) { return false; }
                var files = b.files || [];
                var hasPdf = files.indexOf("report.pdf") !== -1;
                var hasCsv = files.some(function (f) { return f.indexOf("csv/") === 0; });
                return (formats.indexOf("pdf") === -1 || hasPdf) && (formats.indexOf("csv") === -1 || hasCsv);
              });
              if (fresh) {
                note.textContent = "The report is ready below.";
                submit.disabled = false;
                loaders.reports();
              } else if (tries < 60) {
                window.setTimeout(check, 3000);
              } else {
                note.textContent = "The report is taking longer than usual. It will appear below when it is ready.";
                submit.disabled = false;
              }
            }).catch(function () { if (tries < 60) { window.setTimeout(check, 3000); } });
          }
          window.setTimeout(check, 2000);
        });
      }).catch(function (e) {
        note.textContent = "Could not start generation: " + e.message;
        submit.disabled = false;
      });
    });
    return form;
  }

  // A plain-language description shown at the top of each settings group, so a
  // reader who has never seen the configuration knows what the group is for.
  var GROUP_DESC = {
    "settings-stations": "The stations this computer manages, with their environment and sensors. A station may run on this computer, on field hardware, or both.",
    "settings-sensors": "Which inputs each station records.",
    "settings-capture": "How images and audio are captured and stored.",
    "settings-models": "The models this hub uses and where they are stored.",
    "settings-schedules": "When reports and the longitudinal pass run.",
    "settings-credentials": "Whether species-data credentials are in place.",
    "settings-analysis": "Where per-observation analysis runs.",
    "settings-storage": "Buffer limits and how the field buffer is kept."
  };

  // Settings subjects shown one at a time through a tab bar, so the page stays
  // short: the person picks a subject and sees only that subject. The tabs are
  // built from the subject sections already in the page, so adding or removing a
  // section needs no change here.
  var settingsTabs = [];

  function buildSettingsSubnav() {
    var nav = region("settings-subnav");
    if (!nav) { return; }
    clear(nav);
    settingsTabs = [];
    var groupsContainer = $(".settings-groups");
    if (groupsContainer) { groupsContainer.classList.add("tabbed"); }

    $all(".settings-group").forEach(function (group) {
      var heading = $("h3", group);
      var label = heading ? heading.textContent : "Settings";
      var key = group.getAttribute("aria-labelledby") || label;
      var btn = el("button", { type: "button", class: "subnav-item", text: label });
      btn.addEventListener("click", function () { showSettingsGroup(key); });
      nav.appendChild(btn);
      settingsTabs.push({ key: key, group: group, btn: btn });
    });

    var saved = store(STORE.settingsGroup);
    var hasSaved = settingsTabs.some(function (t) { return t.key === saved; });
    showSettingsGroup(hasSaved ? saved : (settingsTabs[0] && settingsTabs[0].key));
  }

  function showSettingsGroup(key) {
    settingsTabs.forEach(function (t) {
      var active = t.key === key;
      t.group.hidden = !active;
      if (active) { t.btn.setAttribute("aria-current", "page"); }
      else { t.btn.removeAttribute("aria-current"); }
    });
    if (key) { store(STORE.settingsGroup, key); }
  }

  // Settings: an appearance chooser and a display timezone that persist in the
  // browser, plus a friendly, labeled view of the current configuration.
  loaders.settings = function () {
    buildSettingsSubnav();
    renderAppearance();
    apiGet("/settings").then(function (s) {
      var cfg = s.config || {};
      state.settingsCanEdit = s.node_role === "desktop";
      state.allowedHabitats = s.allowed_habitats || [];
      var stations = cfg.stations || [];

      renderStationsEditor(stations);
      renderSensorsSettings(stations);
      renderCaptureEditor(cfg.media);
      renderModelsEditor(cfg);
      renderSchedulesEditor(cfg.schedules);
      renderCredentialsEditor(s.secrets_status || {});
      renderAnalysisEditor(cfg.analysis);
      renderStorageEditor(cfg.buffer);
      renderTimezone(cfg);

      renderSetupGuide(region("settings-guide"));
    }).catch(function () {
      ["settings-stations", "settings-sensors", "settings-capture", "settings-models", "settings-schedules", "settings-credentials", "settings-analysis", "settings-storage", "settings-time"].forEach(function (r) {
        var h = region(r); if (h) { setState(h, "card-note", "Configuration is unavailable."); }
      });
    });
  };

  // Render one settings group: a description, then the values as labeled rows
  // with switches for on and off fields, and a note that this view is read-only
  // for now.
  function renderGroup(regionName, value, readonly) {
    var host = region(regionName);
    if (!host) { return; }
    clear(host);
    if (GROUP_DESC[regionName]) { host.appendChild(el("p", { class: "settings-desc", text: GROUP_DESC[regionName] })); }
    var empty = value === undefined || value === null ||
      (Array.isArray(value) && !value.length) ||
      (typeof value === "object" && !Array.isArray(value) && !Object.keys(value).length);
    if (empty) { host.appendChild(el("p", { class: "card-note", text: "Not configured." })); return; }
    appendFields(host, value);
    if (readonly) { host.appendChild(el("p", { class: "card-note", text: "Shows your saved configuration. Changing it here arrives with the settings update step." })); }
  }

  function humanize(key) {
    return String(key).replace(/_/g, " ").replace(/^\w/, function (c) { return c.toUpperCase(); });
  }

  // A read-only status indicator for a boolean the person cannot change on this
  // view. It reads as a labeled state with a small dot, deliberately unlike a
  // switch, so a value that only reflects saved configuration never looks
  // operable. Where a boolean is user-owned and editable, the settings update
  // path renders a real switch instead.
  function statusPill(on, onLabel, offLabel) {
    var label = on ? (onLabel || "On") : (offLabel || "Off");
    return el("span", {
      class: "status-value " + (on ? "is-on" : "is-off"),
      role: "img", "aria-label": label
    }, [
      el("span", { class: "status-value-dot", "aria-hidden": "true" }),
      el("span", { text: label })
    ]);
  }

  function fieldRow(label, value) {
    var valNode;
    if (typeof value === "boolean") { valNode = statusPill(value); }
    else if (value === null || value === "") { valNode = el("span", { class: "field-value muted", text: "not set" }); }
    else { valNode = el("span", { class: "field-value", text: String(value) }); }
    return el("div", { class: "field-row" }, [el("span", { class: "field-label", text: label }), valNode]);
  }

  // A labeled boolean row that names its states, so a sensor reads "Enabled" or
  // "Disabled" rather than a bare on and off.
  function boolRow(label, on, onLabel, offLabel) {
    return el("div", { class: "field-row" }, [
      el("span", { class: "field-label", text: label }),
      statusPill(on, onLabel, offLabel)
    ]);
  }

  // Walk a configuration value and render it as labeled rows. Nested objects
  // become titled sub-groups; booleans become switches; empty values read
  // plainly, so nothing appears as raw code.
  function appendFields(container, value) {
    if (value === null || value === undefined) { container.appendChild(el("p", { class: "card-note", text: "Not set." })); return; }
    if (Array.isArray(value)) {
      if (!value.length) { container.appendChild(el("p", { class: "card-note", text: "None." })); return; }
      // Each entry (a station, a channel) becomes a uniform, rounded card that is
      // collapsed by default, and the cards tile several across, so a long list
      // of stations or channels reads as a short, scannable row rather than a
      // wall of nested fields. Native details elements handle open and close, so
      // nothing here can leave a card half-open.
      var grid = el("div", { class: "config-grid" });
      value.forEach(function (item, i) {
        var title = (item && (item.station_name || item.name || item.id)) || ("Item " + (i + 1));
        var card = el("details", { class: "config-card" }, [el("summary", { text: title })]);
        if (item !== null && typeof item === "object") { appendFields(card, item); }
        else { card.appendChild(fieldRow("Value", item)); }
        grid.appendChild(card);
      });
      container.appendChild(grid);
      return;
    }
    if (typeof value === "object") {
      Object.keys(value).forEach(function (k) {
        var v = value[k];
        if (v !== null && typeof v === "object") {
          var sub = el("div", { class: "subgroup" }, [el("h4", { text: humanize(k) })]);
          appendFields(sub, v);
          container.appendChild(sub);
        } else {
          container.appendChild(fieldRow(humanize(k), v));
        }
      });
      return;
    }
    container.appendChild(fieldRow("Value", value));
  }

  function renderAppearance() {
    var host = region("settings-appearance");
    if (!host) { return; }
    clear(host);
    var sel = el("select", { id: "appearance-theme", "aria-label": "Theme" });
    Object.keys(THEMES).forEach(function (name) {
      var o = el("option", { value: name, text: THEMES[name].label + " (" + THEMES[name].mode + ")" });
      if (name === currentTheme()) { o.selected = true; }
      sel.appendChild(o);
    });
    sel.addEventListener("change", function () { applyTheme(sel.value); });
    host.appendChild(el("label", { class: "filter-field" }, [el("span", { text: "Theme" }), sel]));
    host.appendChild(el("p", { class: "card-note", text: "Your theme is saved and used the next time you open Audtheia, on this and any other device that opens this hub." }));
  }

  function renderTimezone(cfg) {
    var host = region("settings-time");
    if (!host) { return; }
    clear(host);
    host.appendChild(el("p", { class: "settings-desc", text: "Times are stored in UTC and shown in the zone set here. Use \"auto\" to follow this computer's own zone." }));
    var saved = (cfg && cfg.localization && cfg.localization.local_timezone) || displayTimezone();
    var input = el("input", { type: "text", id: "appearance-tz", value: saved, "aria-label": "Display timezone" });
    var msg = el("p", { class: "form-message" });
    var save = el("button", { type: "button", class: "btn btn-primary", text: "Save timezone" });
    save.addEventListener("click", function () {
      var val = input.value.trim();
      if (!val) { msg.textContent = "Enter a zone name, or \"auto\"."; return; }
      if (!state.settingsCanEdit) {
        store(STORE.timezone, val === "auto" ? "" : val);
        if (state.activePanel) { loaders[state.activePanel](); }
        msg.textContent = "Applied on this computer.";
        return;
      }
      save.disabled = true; msg.textContent = "Saving.";
      saveSettings([{ scope: "global", field: "local_timezone", value: val }]).then(function () {
        store(STORE.timezone, val === "auto" ? "" : val);
        loaders.settings();
      }).catch(function (e) { save.disabled = false; msg.textContent = "Could not save: " + e.message; });
    });
    host.appendChild(el("div", { class: "tz-row" }, [
      el("label", { class: "filter-field" }, [el("span", { text: "Display timezone" }), input]),
      save
    ]));
    host.appendChild(msg);
    host.appendChild(el("p", { class: "card-note", text: "Stored data stays in UTC; this only changes how times are shown." }));
  }

  // ----------------------------------------------------------------------
  // Editable settings (guarded write path)
  //
  // Only fields the backend allowlist accepts are offered here; a system-owned
  // value such as a station's identifier is shown but locked. An edit gathers
  // only the fields a person actually changed into one batch, so a save is
  // small and a model path that is left alone never re-warns. The whole batch is
  // validated and written on the desktop, or refused with a clear reason.
  // ----------------------------------------------------------------------

  function saveSettings(changes) {
    return apiSend("/settings/update", "POST", { changes: changes });
  }

  // After a successful save, repaint the settings view from the stored state and
  // surface any non-fatal notes the backend returned (for example a model path
  // that names a file not present yet).
  function settingsSaved(res) {
    loaders.settings();
    if (res && res.warnings && res.warnings.length) {
      window.alert("Saved.\n\n" + res.warnings.join("\n"));
    }
  }

  // An operable on and off switch for a user-owned boolean inside an edit form.
  // It carries the same meaning as the read-only status pill but can be changed,
  // and reports its state through the returned getter.
  function editSwitch(on) {
    var node = el("button", {
      type: "button", class: "toggle" + (on ? " on" : ""),
      "aria-pressed": on ? "true" : "false", "aria-label": "Toggle"
    }, [el("span", { class: "toggle-knob" })]);
    node.addEventListener("click", function () {
      var next = node.classList.toggle("on");
      node.setAttribute("aria-pressed", next ? "true" : "false");
    });
    return { node: node, get: function () { return node.classList.contains("on"); } };
  }

  function editField(labelText, control, hint) {
    return el("label", { class: "form-field" }, [
      el("span", { class: "form-label", text: labelText }),
      control,
      hint ? el("span", { class: "form-hint", text: hint }) : null
    ]);
  }

  function switchField(labelText, on) {
    var sw = editSwitch(on);
    return {
      get: sw.get,
      row: el("div", { class: "switch-field" }, [el("span", { class: "form-label", text: labelText }), sw.node])
    };
  }

  // A value that is set by the system and cannot be changed from the interface,
  // shown plainly with a marker so a person is never left wondering why it will
  // not turn into an input.
  function lockedRow(label, value) {
    return el("div", { class: "field-row" }, [
      el("span", { class: "field-label", text: label }),
      el("span", { class: "field-value locked" }, [
        el("span", { text: (value === null || value === undefined || value === "") ? "not set" : String(value) }),
        el("span", { class: "lock-badge", text: "system" })
      ])
    ]);
  }

  // Turn an editor list into a change batch, coercing by kind and sending only
  // the fields whose value actually changed. Returns null after writing a
  // message when a required field is empty or a number is malformed.
  function collectChanges(editors, msg) {
    var changes = [];
    for (var i = 0; i < editors.length; i++) {
      var e = editors[i];
      var raw = e.get();
      var val;
      if (e.kind === "bool") {
        val = !!raw;
        if (val === !!e.original) { continue; }
      } else if (e.kind === "text") {
        val = String(raw).trim();
        if (!val) { msg.textContent = "A required field is empty."; return null; }
        if (val === (e.original == null ? "" : String(e.original))) { continue; }
      } else if (e.kind === "textOrNull") {
        val = String(raw).trim() || null;
        var orig = (e.original === "" || e.original == null) ? null : String(e.original);
        if (val === orig) { continue; }
      } else if (e.kind === "textSkipBlank") {
        val = String(raw).trim();
        if (!val) { continue; }
        if (val === (e.original == null ? "" : String(e.original))) { continue; }
      } else if (e.kind === "numberSkipBlank") {
        var s = String(raw).trim();
        if (s === "") { continue; }
        val = Number(s);
        if (isNaN(val)) { msg.textContent = "A number field has an invalid value."; return null; }
        if (e.original != null && Number(e.original) === val) { continue; }
      } else if (e.kind === "numberOrNull") {
        var ns = String(raw).trim();
        if (ns === "") {
          val = null;
          if (e.original === null || e.original === undefined || e.original === "") { continue; }
        } else {
          val = Number(ns);
          if (isNaN(val)) { msg.textContent = "A number field has an invalid value."; return null; }
          if (e.original != null && e.original !== "" && Number(e.original) === val) { continue; }
        }
      } else {
        continue;
      }
      var change = { scope: e.scope, field: e.field, value: val };
      if (e.station_id) { change.station_id = e.station_id; }
      if (e.channel_id) { change.channel_id = e.channel_id; }
      changes.push(change);
    }
    return changes;
  }

  function renderStationsEditor(stations) {
    var host = region("settings-stations");
    if (!host) { return; }
    clear(host);
    if (GROUP_DESC["settings-stations"]) { host.appendChild(el("p", { class: "settings-desc", text: GROUP_DESC["settings-stations"] })); }
    if (!stations.length) { host.appendChild(el("p", { class: "card-note", text: "No stations are configured yet." })); return; }
    var grid = el("div", { class: "config-grid" });
    stations.forEach(function (st) {
      var card = el("details", { class: "config-card" }, [
        el("summary", { class: "station-summary" }, [
          el("span", { class: "station-summary-name", text: st.station_name || st.station_id }),
          el("span", { class: "badge-row station-summary-badges" }, [deploymentBadge(stationDeployment(st))])
        ])
      ]);
      var body = el("div", { class: "config-card-body" });
      card.appendChild(body);
      renderStationRead(body, st, card);
      grid.appendChild(card);
    });
    host.appendChild(grid);
    if (state.settingsCanEdit) {
      var addWrap = el("div", { class: "add-station" });
      var addBtn = el("button", { type: "button", class: "btn btn-primary", text: "Add station" });
      addBtn.addEventListener("click", function () { renderAddStationForm(addWrap); });
      addWrap.appendChild(addBtn);
      host.appendChild(addWrap);
    } else {
      host.appendChild(el("p", { class: "card-note", text: "Editing a station is available on the desktop hub." }));
    }
  }

  function renderAddStationForm(wrap) {
    clear(wrap);
    var msg = el("p", { class: "form-message" });
    var nameIn = el("input", { type: "text", class: "form-input" });
    var envSel = el("select", { class: "form-input" });
    ["marine", "terrestrial", "estuarine", "freshwater", "mixed"].forEach(function (v) { envSel.appendChild(el("option", { value: v, text: humanize(v) })); });
    var habSel = el("select", { class: "form-input" });
    habSel.appendChild(el("option", { value: "", text: "(not specified)" }));
    (state.allowedHabitats || []).forEach(function (h) { habSel.appendChild(el("option", { value: h, text: h })); });
    var create = el("button", { type: "button", class: "btn btn-primary", text: "Create station" });
    create.addEventListener("click", function () {
      var name = nameIn.value.trim();
      if (!name) { msg.textContent = "A station name is required."; return; }
      create.disabled = true; msg.textContent = "Creating.";
      apiSend("/settings/stations", "POST", { station_name: name, environment_type: envSel.value, habitat: habSel.value || null })
        .then(function () { loaders.settings(); })
        .catch(function (e) { create.disabled = false; msg.textContent = "Could not create the station: " + e.message; });
    });
    var cancel = el("button", { type: "button", class: "btn", text: "Cancel", onclick: function () { loaders.settings(); } });
    wrap.appendChild(el("div", { class: "card" }, [
      el("div", { class: "card-title", text: "New station" }),
      editField("Station name", nameIn),
      editField("Environment", envSel),
      editField("Habitat (optional)", habSel, "A controlled list, so records stay consistent. Choose one, or leave it not specified."),
      msg,
      el("div", { class: "form-actions" }, [create, cancel])
    ]));
  }

  function renderStationRead(body, st, card) {
    clear(body);
    body.appendChild(lockedRow("Station id", st.station_id));
    body.appendChild(fieldRow("Environment", st.environment_type));
    if (st.habitat) { body.appendChild(fieldRow("Habitat", st.habitat)); }
    body.appendChild(fieldRow("Station name", st.station_name));
    var src = (st.capture && st.capture.source) || {};
    body.appendChild(fieldRow("Capture source (video)", src.video || null));
    body.appendChild(fieldRow("Capture source (audio)", src.audio || null));
    var sensors = st.sensors || {};
    body.appendChild(boolRow("Camera", !!(sensors.camera && sensors.camera.enabled), "Enabled", "Disabled"));
    body.appendChild(boolRow("Audio", !!(sensors.audio && sensors.audio.enabled), "Enabled", "Disabled"));
    body.appendChild(boolRow("GPS", !!(sensors.gps && sensors.gps.enabled), "Enabled", "Disabled"));
    var loc = st.location || {};
    if (loc.latitude !== null && loc.latitude !== undefined && loc.longitude !== null && loc.longitude !== undefined) {
      var posText = Number(loc.latitude).toFixed(4) + ", " + Number(loc.longitude).toFixed(4);
      if (loc.elevation !== null && loc.elevation !== undefined) { posText += " (" + loc.elevation + " m)"; }
      body.appendChild(fieldRow("Fixed position", posText));
    }
    var channels = st.channels || [];
    body.appendChild(el("p", { class: "card-note", text: channels.length + " environmental channel" + (channels.length === 1 ? "" : "s") + " on this station." }));
    if (state.settingsCanEdit) {
      var edit = el("button", { type: "button", class: "btn btn-small", text: "Edit station" });
      edit.addEventListener("click", function () { renderStationEdit(body, st, card); });
      var connect = el("button", { type: "button", class: "btn btn-small", text: "Connect to Pi" });
      connect.addEventListener("click", function () { renderConnectPi(body, st, card); });
      var remove = el("button", { type: "button", class: "btn btn-small", text: "Remove" });
      remove.addEventListener("click", function () { removeStation(st); });
      body.appendChild(el("div", { class: "card-actions" }, [edit, connect, remove]));
    }
  }

  function removeStation(st) {
    if (!window.confirm('Remove the station "' + (st.station_name || st.station_id) + '"? Its configuration is deleted; any captured data stays in the record.')) { return; }
    apiSend("/settings/stations/" + encodeURIComponent(st.station_id), "DELETE")
      .then(function () { loaders.settings(); })
      .catch(function (e) { window.alert("Could not remove the station: " + e.message); });
  }

  // The guided, key-first flow to connect a station's Raspberry Pi: authorize the
  // desktop's key on the Pi (once, at flash time), then connect and send
  // everything with no password.
  function renderConnectPi(body, st, card) {
    clear(body);
    var sid = st.station_id;
    body.appendChild(el("h4", { text: "Connect this station's Raspberry Pi" }));
    body.appendChild(el("p", { class: "card-note", text: "Audtheia connects with a key, so no password is needed. Step 1 authorizes the desktop on the Pi; step 2 connects and sends the station's code, configuration, and models." }));

    var keyStep = el("div", { class: "connect-step" }, [el("div", { class: "connect-step-title", text: "1. Authorize the desktop key on your Pi" })]);
    var keyArea = el("textarea", { class: "form-input", rows: 3, readOnly: true });
    keyArea.value = "Loading key.";
    var copyBtn = el("button", { type: "button", class: "btn btn-small", text: "Copy key" });
    copyBtn.addEventListener("click", function () {
      keyArea.select();
      try { document.execCommand("copy"); copyBtn.textContent = "Copied"; window.setTimeout(function () { copyBtn.textContent = "Copy key"; }, 1500); } catch (e) { /* selection is left for a manual copy */ }
    });
    keyStep.appendChild(keyArea);
    keyStep.appendChild(el("p", { class: "form-hint", text: "When flashing the Pi with Raspberry Pi Imager, open the advanced options, enable SSH with public-key authentication, and paste this key. You can also append it to ~/.ssh/authorized_keys on a Pi that is already running." }));
    keyStep.appendChild(copyBtn);
    body.appendChild(keyStep);
    apiGet("/stations/" + encodeURIComponent(sid) + "/provision/key")
      .then(function (r) { keyArea.value = r.public_key || ""; })
      .catch(function (e) { keyArea.value = "Could not load the key: " + e.message; });

    var connStep = el("div", { class: "connect-step" }, [el("div", { class: "connect-step-title", text: "2. Connect to the Pi" })]);
    var prov = st.provisioning || {};
    var hostIn = el("input", { type: "text", class: "form-input", value: prov.host || ("audtheia-" + String(st.station_name || "").toLowerCase() + ".local") });
    var userIn = el("input", { type: "text", class: "form-input", value: prov.user || "pi" });
    var portIn = el("input", { type: "number", class: "form-input", value: String(prov.port || 22) });
    connStep.appendChild(editField("Pi address (an IP, or a name ending in .local)", hostIn));
    connStep.appendChild(editField("Login user", userIn));
    connStep.appendChild(editField("SSH port", portIn));
    var msg = el("p", { class: "form-message" });
    var logArea = el("pre", { class: "connect-log" });
    var connectBtn = el("button", { type: "button", class: "btn btn-primary", text: "Connect" });
    connectBtn.addEventListener("click", function () {
      startConnect(sid, hostIn.value.trim(), userIn.value.trim(), Number(portIn.value) || 22, connectBtn, msg, logArea);
    });
    connStep.appendChild(el("div", { class: "form-actions" }, [connectBtn]));
    connStep.appendChild(msg);
    connStep.appendChild(logArea);
    body.appendChild(connStep);

    body.appendChild(el("div", { class: "form-actions" }, [
      el("button", { type: "button", class: "btn", text: "Back", onclick: function () { renderStationRead(body, st, card); } })
    ]));
  }

  function startConnect(sid, host, user, port, btn, msg, logArea) {
    if (!host) { msg.textContent = "Enter the Pi's address."; return; }
    if (!user) { msg.textContent = "Enter the login user."; return; }
    btn.disabled = true; msg.textContent = "Connecting.";
    apiSend("/stations/" + encodeURIComponent(sid) + "/provision", "POST", { host: host, user: user, port: port })
      .then(function () { pollConnect(sid, btn, msg, logArea); })
      .catch(function (e) { btn.disabled = false; msg.textContent = "Could not start: " + e.message; });
  }

  function pollConnect(sid, btn, msg, logArea) {
    apiGet("/stations/" + encodeURIComponent(sid) + "/provision/status").then(function (s) {
      logArea.textContent = s.log || "";
      if (s.state === "running") {
        msg.textContent = "Connecting.";
        window.setTimeout(function () { pollConnect(sid, btn, msg, logArea); }, 1500);
      } else if (s.state === "succeeded") {
        msg.textContent = "Connected. The station is set up on the Pi.";
        btn.disabled = false;
      } else if (s.state === "failed") {
        msg.textContent = "Connection did not complete. See the log below.";
        btn.disabled = false;
      } else {
        msg.textContent = "";
        btn.disabled = false;
      }
    }).catch(function (e) { msg.textContent = "Could not read status: " + e.message; btn.disabled = false; });
  }

  function renderStationEdit(body, st, card) {
    clear(body);
    var sid = st.station_id;
    var editors = [];
    var msg = el("p", { class: "form-message" });

    body.appendChild(lockedRow("Station id", st.station_id));
    body.appendChild(lockedRow("Environment", st.environment_type));

    var nameIn = el("input", { type: "text", class: "form-input", value: st.station_name || "" });
    editors.push({ scope: "station", field: "station_name", station_id: sid, original: st.station_name || "", get: function () { return nameIn.value; }, kind: "text" });
    body.appendChild(editField("Station name", nameIn));

    var src = (st.capture && st.capture.source) || {};
    var vidIn = el("input", { type: "text", class: "form-input", value: src.video || "",
      placeholder: "webcam:0" });
    editors.push({ scope: "station", field: "capture_source_video", station_id: sid, original: src.video || "", get: function () { return vidIn.value; }, kind: "textOrNull" });
    body.appendChild(editField("Capture source (video)", vidIn, "webcam:0, url:rtsp://..., stream:<page url>, or file:C:/clip.mp4. Leave blank for none (Optional)."));

    var audIn = el("input", { type: "text", class: "form-input", value: src.audio || "",
      placeholder: "file:C:/clip.wav" });
    editors.push({ scope: "station", field: "capture_source_audio", station_id: sid, original: src.audio || "", get: function () { return audIn.value; }, kind: "textOrNull" });
    body.appendChild(editField("Capture source (audio)", audIn, "file:C:/clip.wav, url:<direct stream>, stream:<page url>, or a plain path. Leave blank for none (Optional)."));

    var sensors = st.sensors || {};
    [["camera", "sensor_camera_enabled", "Camera"], ["audio", "sensor_audio_enabled", "Audio"], ["gps", "sensor_gps_enabled", "GPS"]].forEach(function (t) {
      var on = !!(sensors[t[0]] && sensors[t[0]].enabled);
      var f = switchField(t[2], on);
      editors.push({ scope: "station", field: t[1], station_id: sid, original: on, get: f.get, kind: "bool" });
      body.appendChild(f.row);
    });

    // Fixed station position. For a station at a known spot with no live
    // receiver, an entered position is recorded on each event, kept distinct
    // from a live satellite fix. Each field may be left blank to clear it.
    var loc = st.location || {};
    var locGroup = el("details", { class: "subgroup edit-advanced" }, [el("summary", { text: "Fixed station position (optional)" })]);
    locGroup.appendChild(el("p", { class: "form-hint", text: "For a station at a known, surveyed spot with no live receiver, enter its position. Decimal degrees, WGS84. Latitude -90 to 90 (north positive, south negative); longitude -180 to 180 (east positive, west negative). Example: 18.2100, -67.1500. Leave a field blank to clear it. A position entered here is recorded as an entered position, kept separate from a live satellite fix." }));
    function locEditor(field, labelText, val) {
      var input = el("input", { type: "number", class: "form-input", step: "any", value: (val === null || val === undefined) ? "" : String(val) });
      editors.push({ scope: "station", field: field, station_id: sid, original: (val === null || val === undefined) ? "" : val, get: function () { return input.value; }, kind: "numberOrNull" });
      locGroup.appendChild(editField(labelText, input));
    }
    locEditor("station_latitude", "Latitude", loc.latitude);
    locEditor("station_longitude", "Longitude", loc.longitude);
    locEditor("station_elevation", "Elevation (meters, optional)", loc.elevation);
    body.appendChild(locGroup);

    // This station's models are not edited here. They live under Settings, Model
    // paths, where every model a station uses is shown together with whether its
    // file is actually present, so a model is never set from a form that cannot
    // show that.
    body.appendChild(el("p", { class: "form-hint", text:
      "This station's models are set under Settings, Model paths, where each one is shown with its version, its citation, and whether the file is present." }));

    var cap = st.capture || {};
    var adv = el("details", { class: "subgroup edit-advanced" }, [el("summary", { text: "Advanced capture tuning" })]);
    function numEditor(parent, labelText, field, val, hint) {
      var input = el("input", { type: "number", class: "form-input", step: "any", value: (val === null || val === undefined) ? "" : String(val) });
      editors.push({ scope: "station", field: field, station_id: sid, original: val, get: function () { return input.value; }, kind: "numberSkipBlank" });
      parent.appendChild(editField(labelText, input, hint));
    }
    numEditor(adv, "Frames per second", "capture_fps", cap.fps);
    numEditor(adv, "Resolution width", "resolution_width", cap.resolution && cap.resolution.width);
    numEditor(adv, "Resolution height", "resolution_height", cap.resolution && cap.resolution.height);
    var bt = cap.bytetrack || {};
    numEditor(adv, "ByteTrack activation threshold", "bytetrack_track_activation_threshold", bt.track_activation_threshold);
    numEditor(adv, "ByteTrack matching threshold", "bytetrack_minimum_matching_threshold", bt.minimum_matching_threshold);
    numEditor(adv, "ByteTrack close frames", "bytetrack_track_close_frames", bt.track_close_frames);
    numEditor(adv, "ByteTrack frame rate", "bytetrack_frame_rate", bt.frame_rate);
    numEditor(adv, "Max event duration (seconds)", "max_event_duration_seconds", cap.max_event_duration_seconds);
    body.appendChild(adv);

    var channels = st.channels || [];
    if (channels.length) {
      var chWrap = el("details", { class: "subgroup edit-advanced" }, [el("summary", { text: "Environmental channels (" + channels.length + ")" })]);
      channels.forEach(function (ch) {
        var cCard = el("div", { class: "channel-edit" }, [el("div", { class: "channel-edit-title", text: ch.id + " (" + (ch.unit || "no unit") + ")" })]);
        var on = !!ch.enabled;
        var f = switchField("Enabled", on);
        editors.push({ scope: "channel", field: "enabled", station_id: sid, channel_id: ch.id, original: on, get: f.get, kind: "bool" });
        cCard.appendChild(f.row);
        var qc = ch.qc || {};
        var gr = qc.gross_range || {}, sr = qc.sensor_range || {};
        cChannelNum(editors, cCard, "QC gross min", "qc_gross_min", sid, ch.id, gr.min);
        cChannelNum(editors, cCard, "QC gross max", "qc_gross_max", sid, ch.id, gr.max);
        cChannelNum(editors, cCard, "QC sensor min", "qc_sensor_min", sid, ch.id, sr.min);
        cChannelNum(editors, cCard, "QC sensor max", "qc_sensor_max", sid, ch.id, sr.max);
        chWrap.appendChild(cCard);
      });
      body.appendChild(chWrap);
    }

    body.appendChild(msg);
    var save = el("button", { type: "button", class: "btn btn-primary", text: "Save changes" });
    var cancel = el("button", { type: "button", class: "btn", text: "Cancel", onclick: function () { renderStationRead(body, st, card); } });
    save.addEventListener("click", function () {
      var changes = collectChanges(editors, msg);
      if (changes === null) { return; }
      if (!changes.length) { renderStationRead(body, st, card); return; }
      save.disabled = true; msg.textContent = "Saving.";
      saveSettings(changes).then(settingsSaved).catch(function (e) { save.disabled = false; msg.textContent = "Could not save: " + e.message; });
    });
    body.appendChild(el("div", { class: "form-actions" }, [save, cancel]));
  }

  // A channel-scoped number editor, kept separate so the station and channel
  // scopes never get crossed in the change batch.
  function cChannelNum(editors, parent, labelText, field, sid, cid, val) {
    var input = el("input", { type: "number", class: "form-input", step: "any", value: (val === null || val === undefined) ? "" : String(val) });
    editors.push({ scope: "channel", field: field, station_id: sid, channel_id: cid, original: val, get: function () { return input.value; }, kind: "numberSkipBlank" });
    parent.appendChild(editField(labelText, input));
  }

  function renderSchedulesEditor(schedules) {
    schedules = schedules || {};
    var reports = schedules.reports || {}, dream = schedules.dream_pass || {};
    editableSection("settings-schedules",
      "When reports and the longitudinal pass run.",
      [
        { label: "Report schedule", field: "reports_schedule", value: reports.schedule, kind: "select", options: ["hourly", "daily", "weekly", "biweekly", "monthly"] },
        { label: "Report formats", field: "reports_formats", value: reports.formats, kind: "multiselect", options: ["pdf", "csv"], minOne: true },
        { label: "Dream pass schedule", field: "dream_schedule", value: dream.schedule, kind: "select", options: ["hourly", "daily", "weekly", "biweekly", "monthly"] }
      ],
      "Save schedules");
  }

  // ---- Settings, Model paths --------------------------------------------
  //
  // Every model the system can be pointed at, in one place, grouped by the
  // station that uses it. A station's models are per-station configuration, so
  // the panel is built from the configured stations rather than from a fixed
  // list of files. Each entry carries the same measured-versus-configured
  // distinction the Brain panel uses: a path that is set but whose file is not
  // on disk is never shown as ready, and a slot with no path says plainly that
  // no model is set rather than displaying a guess.
  function renderModelsEditor(cfg) {
    var host = region("settings-models");
    if (!host) { return; }
    cfg = cfg || {};
    clear(host);
    host.appendChild(el("p", { class: "settings-desc", text:
      "Every model this system uses, grouped by the station that uses it. Audtheia ships with no species models of its own: you supply models trained on the species each station was deployed to watch, and point each slot at the file. A slot with no file is reported as having no model set." }));
    var loading = el("p", { class: "empty-state", text: "Reading model files." });
    host.appendChild(loading);

    // The presence of each file is read from the backend rather than assumed,
    // so a path that points at nothing cannot be mistaken for a working model.
    apiGet("/brain/models").then(function (models) {
      if (loading.parentNode === host) { host.removeChild(loading); }
      var files = models.files || {};
      var desktop = cfg.desktop_models || {};
      var verifierPath = (desktop.visual_rfdetr || {}).path || null;
      var stations = cfg.stations || [];

      host.appendChild(el("h4", { text: "This computer" }));
      host.appendChild(modelBox({
        title: "Desktop hub",
        subtitle: "Runs after an observation has been captured, for every station",
        build: function (box) {
          box.appendChild(modelEntry(
            "Vision verification",
            "on this computer",
            "Re-scores the saved frames of an event to a publication standard. It can overrule a station's call.",
            desktop.visual_rfdetr, files));
          box.appendChild(modelEntry(
            "Sound verification",
            "on this computer",
            "Checks pure sound events with a second, independent sound model.",
            desktop.acoustic_perch, files));
          box.appendChild(el("p", { class: "card-note", text:
            "The language model is chosen in Brain, under Models and Memory." }));
        },
        edit: function (box, editors) {
          var rf = desktop.visual_rfdetr || {};
          modelPathFields(editors, box, "global", null, "Verification model (ONNX)",
            "visual_rfdetr_path", "visual_rfdetr_version", "visual_rfdetr_citation", rf,
            "The high-accuracy model that re-scores saved frames on this computer, for every station. This is not the model that runs during capture: each station's screening model is set on that station's card below. Leave empty to set no model.",
            "models/visual/my_verification_model.onnx");
          var sp = desktop.acoustic_perch || {};
          modelPathFields(editors, box, "global", null, "Sound verification model (ONNX)",
            "acoustic_perch_path", "acoustic_perch_version", "acoustic_perch_citation", sp,
            "The second sound model that checks pure sound events on this computer. Brain, Models and Memory can download it and fill this in. Leave empty to keep the confidence floor only.",
            "models/acoustic/perch2.0/perch_v2.onnx");
        }
      }));

      // Stations run from this computer belong with the Desktop hub, under This
      // computer: a station with a desktop model or source, and any not yet
      // configured to run anywhere, is managed here. Only a station with a model
      // compiled for a Pi accelerator is listed as a Pi field station below.
      // station-model-grid divides each row between the cards that exist, so two
      // stations read as two wide cards rather than a pair pushed into a corner.
      var desktopStations = stations.filter(function (st) {
        var d = stationDeployment(st);
        return d.desktop || !d.field;
      });
      var fieldStations = stations.filter(function (st) { return stationDeployment(st).field; });

      host.appendChild(el("h5", { class: "form-group-title", text: "Stations run from this computer" }));
      if (!desktopStations.length) {
        host.appendChild(el("p", { class: "card-note", text: "No station is set up to run on this computer yet." }));
      } else {
        var deskGrid = el("div", { class: "card-grid station-model-grid" });
        desktopStations.forEach(function (st) { deskGrid.appendChild(stationModelBox(st, files, verifierPath)); });
        host.appendChild(deskGrid);
      }

      host.appendChild(el("h4", { text: "Pi Field Stations" }));
      host.appendChild(el("p", { class: "settings-desc", text:
        "Only stations configured with a Raspberry Pi field device appear here, with the screening model compiled for the Pi accelerator." }));
      if (!fieldStations.length) {
        host.appendChild(el("p", { class: "card-note", text: "No station is configured with a Pi device yet." }));
      } else {
        var fieldGrid = el("div", { class: "card-grid station-model-grid" });
        fieldStations.forEach(function (st) { fieldGrid.appendChild(stationModelBox(st, files, verifierPath)); });
        host.appendChild(fieldGrid);
      }
    }).catch(function (e) {
      if (loading.parentNode === host) { host.removeChild(loading); }
      host.appendChild(el("p", { class: "card-note", text: "Could not read the model files: " + e.message }));
    });
  }

  // A model box in the same shape as the Brain panel's station cards: a read
  // view with an Edit affordance that swaps in a form, so every configuration
  // surface in the application is edited the same way.
  function modelBox(spec) {
    var card = el("article", { class: "card" }, [
      el("div", { class: "card-title", text: spec.title }),
      spec.subtitle ? el("p", { class: "card-meta", text: spec.subtitle }) : null
    ]);
    var body = el("div");
    card.appendChild(body);

    function read() {
      clear(body);
      spec.build(body);
      if (!state.settingsCanEdit) {
        body.appendChild(el("p", { class: "card-note", text:
          "Models are configured on the desktop. This node is not the desktop." }));
        return;
      }
      var edit = el("button", { type: "button", class: "btn", text: "Edit" });
      edit.addEventListener("click", form);
      body.appendChild(el("div", { class: "form-actions" }, [edit]));
    }

    function form() {
      clear(body);
      var editors = [];
      var msg = el("p", { class: "form-message" });
      spec.edit(body, editors);
      body.appendChild(msg);
      var save = el("button", { type: "button", class: "btn btn-primary", text: "Save models" });
      var cancel = el("button", { type: "button", class: "btn", text: "Cancel", onclick: read });
      save.addEventListener("click", function () {
        var changes = collectChanges(editors, msg);
        if (changes === null) { return; }
        if (!changes.length) { read(); return; }
        save.disabled = true; msg.textContent = "Saving.";
        saveSettings(changes).then(settingsSaved).catch(function (e) {
          save.disabled = false; msg.textContent = "Could not save: " + e.message;
        });
      });
      body.appendChild(el("div", { class: "form-actions" }, [save, cancel]));
    }

    read();
    return card;
  }

  // One station's models: what screens in the field, what screens on the desktop
  // when there is no field hardware, and what listens. The hub's verification
  // model is named here too, because whether it differs from this station's
  // desktop screening model decides whether verification means anything.
  function stationModelBox(st, files, verifierPath) {
    var sid = st.station_id;
    var m = st.models || {};
    var acoustic = m.acoustic || {};

    return modelBox({
      title: st.station_name || sid,
      subtitle: [st.environment_type, st.habitat].filter(Boolean).map(humanize).join(", "),
      build: function (box) {
        // Placed by what it is configured to do, not assumed to be in a field.
        // A station created and run on this computer reads as running here.
        box.appendChild(el("div", { class: "badge-row card-deployment-row" }, [deploymentBadge(stationDeployment(st))]));

        box.appendChild(modelEntry(
          "Field screening (.hef)",
          "on the station's accelerator",
          "Checks every frame the camera produces. A frame with nothing in it is discarded straight away, so only real detections reach storage.",
          m.visual_pi, files));

        box.appendChild(modelEntry(
          "Desktop screening (.onnx)",
          "stands in when there is no field hardware",
          "Used only when this station's capture is run on this computer, from a video file or a webcam, instead of on a field station. This one watches video; a model that listens goes in the acoustic slot below.",
          m.visual_desktop, files));

        // Screening and verification by the same weights is not verification.
        // Stated on the card rather than left to be noticed, because an audit
        // that compares a model against itself reports agreement that carries
        // no evidence.
        var dtPath = (m.visual_desktop || {}).path;
        if (dtPath && verifierPath && String(dtPath) === String(verifierPath)) {
          box.appendChild(el("p", { class: "model-status is-absent", text:
            "This is the same file as the desktop verification model. In desktop mode this station would be screened and then re-scored by identical weights, so its agreement figures are not independent evidence." }));
        }

        box.appendChild(modelEntry(
          "Acoustic model",
          "on the station's processor",
          "Listens to the audio stream. A recognised sound opens an observation of its own, so the station hears as well as sees. Whatever this station is deployed to hear, birds, bats, cetaceans or reef fish, its model goes here.",
          acoustic, files));

        // A classifier reports a class number and the labels file names it.
        // Without one every detection reads as a bare index, which looks like
        // an identifier and is not one, so the gap is stated on the card.
        if (acoustic.path && !acoustic.labels_path) {
          box.appendChild(el("p", { class: "model-status is-absent", text:
            "No labels file is set for this model, so detections are recorded by class number rather than by name. Set the labels file in Edit." }));
        }
      },
      edit: function (box, editors) {
        // Both screening models belong to the station, not to a machine: they
        // are the same job, done wherever this station's capture is running.
        // Saying so above each group answers the question the old layout
        // raised, which was why a desktop model is being set inside a station.
        box.appendChild(el("h5", { class: "form-group-title", text: "When this station runs on its own hardware" }));
        modelPathFields(editors, box, "station", sid, "Field screening model (.hef)",
          "visual_pi_path", "visual_pi_version", "visual_pi_citation", m.visual_pi,
          "Compiled for the station's accelerator. Leave empty to set no model.",
          "models/visual/pi/my_screening_model.hef");

        box.appendChild(el("h5", { class: "form-group-title", text: "When you run this station's capture on this computer" }));
        modelPathFields(editors, box, "station", sid, "Desktop screening model (.onnx)",
          "visual_desktop_path", "visual_desktop_version", "visual_desktop_citation", m.visual_desktop,
          "This station's screening model for desktop mode, which is why it is set here and not under This computer. It replaces the field screening model above when there is no field hardware. Point it at a different model from the verification model, otherwise verification re-scores with identical weights and proves nothing.",
          "models/visual/desktop/my_screening_model.onnx");

        box.appendChild(el("h5", { class: "form-group-title", text: "What this station listens with" }));
        acousticModelFields(editors, box, sid, acoustic);

        // Which desktop model checks this station's frames. Left at the default,
        // the desktop uses the RF-DETR verifier when one is set and BioCLIP 2
        // otherwise, so a station that relied on RF-DETR keeps it.
        box.appendChild(el("h5", { class: "form-group-title", text: "Which desktop model verifies this station's frames" }));
        var verifierSelect = el("select", { class: "form-input" });
        [["", "Default: RF-DETR when set, otherwise BioCLIP 2"],
         ["visual_rfdetr", "RF-DETR verification model"],
         ["visual_bioclip", "BioCLIP 2"]].forEach(function (o) {
          var opt = el("option", { value: o[0], text: o[1] });
          if ((m.desktop_verifier || "") === o[0]) { opt.selected = true; }
          verifierSelect.appendChild(opt);
        });
        box.appendChild(el("label", { class: "form-field" }, [el("span", { class: "form-label", text: "Desktop verifier" }), verifierSelect]));
        box.appendChild(el("p", { class: "form-hint", text:
          "RF-DETR suits a model trained for this station's organisms, such as a sponge classifier. BioCLIP 2 names organisms across the tree of life, so it suits a station watching many species, such as birds." }));
        editors.push({ scope: "station", field: "desktop_verifier", station_id: sid, original: m.desktop_verifier || "",
          get: function () { return verifierSelect.value; }, kind: "textOrNull" });
      }
    });
  }

  // Path, version and citation for one model slot. Every path field clears to
  // null when emptied, so a model can be unset as deliberately as it is set,
  // and no field is ever pre-filled with a filename the system merely guessed.
  function modelPathFields(editors, host, scope, sid, label, pathField, versionField, citationField, entry, hint, example) {
    entry = entry || {};
    function push(field, input, original) {
      var e = { scope: scope, field: field, original: original == null ? "" : original, get: function () { return input.value; }, kind: "textOrNull" };
      if (sid) { e.station_id = sid; }
      editors.push(e);
    }
    // The example lives in the placeholder, never as a stored value. A shipped
    // path that names a file nobody has reads as a model that is set and then
    // fails at capture; shown here it is plainly a form to fill in.
    var pathIn = el("input", { type: "text", class: "form-input", value: entry.path || "",
      placeholder: example || "No model set" });
    push(pathField, pathIn, entry.path);
    host.appendChild(editField(label, pathIn, hint));

    // Confirm the file at the moment the path is entered, without a trip to
    // Brain: whether it is present, its size (so a zero-byte or partial download
    // shows), and, for a visual slot whose type is fixed by its runtime, whether
    // the file is the kind the slot loads.
    var pathStatus = el("p", { class: "form-hint model-probe-status" });
    host.appendChild(pathStatus);
    function confirmPath() {
      var p = String(pathIn.value || "").trim();
      if (!p) { pathStatus.textContent = ""; pathStatus.className = "form-hint model-probe-status"; return; }
      pathStatus.textContent = "Checking this path...";
      pathStatus.className = "form-hint model-probe-status";
      apiSend("/models/probe", "POST", { path: p, field: pathField })
        .then(function (r) { renderVisualProbe(r, pathStatus); })
        .catch(function () {
          pathStatus.textContent = "Could not check this path.";
          pathStatus.className = "form-hint model-probe-status is-absent";
        });
    }
    pathIn.addEventListener("change", confirmPath);
    if (String(pathIn.value || "").trim()) { confirmPath(); }

    var verIn = el("input", { type: "text", class: "form-input", value: entry.version || "" });
    push(versionField, verIn, entry.version);
    host.appendChild(editField(label + " version", verIn, "Optional. Record which version of the model this is, so an observation can name the model that actually ran."));

    var citeIn = el("input", { type: "text", class: "form-input", value: entry.citation || "" });
    push(citationField, citeIn, entry.citation);
    host.appendChild(editField(label + " citation", citeIn, "Optional. Credit the model's source."));
  }

  // The one acoustic model a station listens with, edited as one flat form:
  // the model file, its labels file, and the audio shape the file expects. The
  // shape is read from the file when it can be, and what is read is kept apart
  // from what is proposed, so a guessed sample rate is never shown as measured.
  // No model family is named, and no file type is required: a .tflite file or a
  // TensorFlow SavedModel folder are both accepted.
  function acousticModelFields(editors, host, sid, acoustic) {
    acoustic = acoustic || {};

    var pathIn = el("input", { type: "text", class: "form-input", value: acoustic.path || "",
      placeholder: "models/acoustic/my_model_file (a .tflite file or a SavedModel folder)" });
    editors.push({ scope: "station", field: "acoustic_path", station_id: sid, original: acoustic.path || "", get: function () { return pathIn.value; }, kind: "textOrNull" });
    host.appendChild(editField("Acoustic model", pathIn,
      "Any acoustic model this station can run, in whatever form you trained or downloaded it. No file type is required."));
    var pathStatus = el("p", { class: "form-hint model-probe-status" });
    host.appendChild(pathStatus);

    var labelsIn = el("input", { type: "text", class: "form-input", value: acoustic.labels_path || "",
      placeholder: "models/acoustic/my_labels.txt" });
    editors.push({ scope: "station", field: "acoustic_labels_path", station_id: sid, original: acoustic.labels_path || "", get: function () { return labelsIn.value; }, kind: "textOrNull" });
    host.appendChild(editField("Labels file", labelsIn,
      "One label per line in class order, or a JSON list or map. Without it every detection is recorded as a class number instead of a name."));

    var rateIn = el("input", { type: "number", step: "1", class: "form-input",
      value: (acoustic.sample_rate === null || acoustic.sample_rate === undefined) ? "" : String(acoustic.sample_rate),
      placeholder: "e.g. 48000" });
    editors.push({ scope: "station", field: "acoustic_sample_rate", station_id: sid, original: (acoustic.sample_rate === null || acoustic.sample_rate === undefined) ? "" : acoustic.sample_rate, get: function () { return rateIn.value; }, kind: "numberOrNull" });
    host.appendChild(editField("Sample rate (Hz)", rateIn,
      "The rate the model expects. This is not stored in the model file and cannot be read from it, so it is entered or confirmed once, never guessed."));

    var winIn = el("input", { type: "number", step: "any", class: "form-input",
      value: (acoustic.window_seconds === null || acoustic.window_seconds === undefined) ? "" : String(acoustic.window_seconds),
      placeholder: "e.g. 3.0" });
    editors.push({ scope: "station", field: "acoustic_window_seconds", station_id: sid, original: (acoustic.window_seconds === null || acoustic.window_seconds === undefined) ? "" : acoustic.window_seconds, get: function () { return winIn.value; }, kind: "numberOrNull" });
    host.appendChild(editField("Window length (seconds)", winIn,
      "The length of audio the model scores at once. Derived from the file's sample count and the sample rate when both are known."));

    var keyIn = el("input", { type: "text", class: "form-input", value: acoustic.output_key || "",
      placeholder: "e.g. label" });
    editors.push({ scope: "station", field: "acoustic_output_key", station_id: sid, original: acoustic.output_key || "", get: function () { return keyIn.value; }, kind: "textOrNull" });
    host.appendChild(editField("Output key", keyIn,
      "Only for a model with more than one output head: the name of the head to read. Leave empty for a single-output model."));

    var verIn = el("input", { type: "text", class: "form-input", value: acoustic.version || "" });
    editors.push({ scope: "station", field: "acoustic_version", station_id: sid, original: acoustic.version || "", get: function () { return verIn.value; }, kind: "textOrNull" });
    host.appendChild(editField("Acoustic model version", verIn, "Optional. Record which version of the model this is, so an observation can name the model that ran."));

    var citeIn = el("input", { type: "text", class: "form-input", value: acoustic.citation || "" });
    editors.push({ scope: "station", field: "acoustic_citation", station_id: sid, original: acoustic.citation || "", get: function () { return citeIn.value; }, kind: "textOrNull" });
    host.appendChild(editField("Acoustic model citation", citeIn, "Optional. Credit the model's source."));

    function probeAcoustic() {
      var p = String(pathIn.value || "").trim();
      if (!p) { pathStatus.textContent = ""; pathStatus.className = "form-hint model-probe-status"; return; }
      pathStatus.textContent = "Checking this path...";
      pathStatus.className = "form-hint model-probe-status";
      apiSend("/models/probe", "POST", { path: p, kind: "acoustic", labels_path: String(labelsIn.value || "").trim() })
        .then(function (r) { renderAcousticProbe(r, pathStatus, rateIn, winIn); })
        .catch(function () {
          pathStatus.textContent = "Could not check this path.";
          pathStatus.className = "form-hint model-probe-status is-absent";
        });
    }
    pathIn.addEventListener("change", probeAcoustic);
    labelsIn.addEventListener("change", probeAcoustic);
    // Confirm whatever is already configured, so an existing model shows its
    // status the moment the form opens rather than only after a trip to Brain.
    if (String(pathIn.value || "").trim()) { probeAcoustic(); }
  }

  // A visual model path confirmation: present or not, its size, and whether the
  // file is the type the slot's runtime loads. The type check applies only to
  // visual slots, which are fixed by their runtime; it never runs for acoustic.
  function renderVisualProbe(r, statusEl) {
    if (!r || !r.present) {
      statusEl.textContent = "No file is present yet at this path.";
      statusEl.className = "form-hint model-probe-status is-absent";
      return;
    }
    var parts = ["File present" + (r.size_bytes !== null && r.size_bytes !== undefined ? ", " + fmtBytes(r.size_bytes) : "")];
    var wrong = false;
    if (r.suffix_ok === false) {
      wrong = true;
      parts.push("but this is not one of " + (r.expected_suffixes || []).join(" or ") + ", which this slot loads. Check it is in the slot you meant");
    }
    statusEl.textContent = parts.join(". ");
    statusEl.className = "form-hint model-probe-status" + (wrong ? " is-absent" : " is-present");
  }

  // Turn a probe result into a one-line confirmation, filling the shape fields
  // from the file when they are still empty. What was read from the file and
  // what is only proposed are said separately, so a proposed rate is never
  // presented as measured.
  function renderAcousticProbe(r, statusEl, rateIn, winIn) {
    if (!r || !r.present) {
      statusEl.textContent = "No file is present yet at this path.";
      statusEl.className = "form-hint model-probe-status is-absent";
      return;
    }
    var parts = ["File present" + (r.size_bytes !== null && r.size_bytes !== undefined ? ", " + fmtBytes(r.size_bytes) : "")];
    var ac = r.acoustic || {};
    var read = ac.read || {};
    var proposed = ac.proposed || {};
    var derived = ac.derived || {};
    if (read.input_samples !== null && read.input_samples !== undefined) {
      parts.push("window read from file: " + read.input_samples + " samples");
    }
    if (read.class_count !== null && read.class_count !== undefined) {
      parts.push(read.class_count + " classes read from file");
    }
    if (proposed.sample_rate !== null && proposed.sample_rate !== undefined) {
      parts.push("proposed sample rate " + proposed.sample_rate + " Hz (not read from the file; confirm or change)");
      if (rateIn && !String(rateIn.value || "").trim()) { rateIn.value = String(proposed.sample_rate); }
      if (winIn && !String(winIn.value || "").trim() && derived.window_seconds !== null && derived.window_seconds !== undefined) {
        winIn.value = String(derived.window_seconds);
      }
    }
    if (r.labels) {
      if (!r.labels.present) { parts.push("labels file not found at the labels path"); }
      else if (r.labels.matches_class_count === false) { parts.push("labels count " + r.labels.count + " does not match the model's class count"); }
      else if (r.labels.count !== null && r.labels.count !== undefined) { parts.push(r.labels.count + " labels"); }
    }
    if (ac.error) { parts.push("could not read the audio shape from this file"); }
    statusEl.textContent = parts.join(". ");
    statusEl.className = "form-hint model-probe-status" + (ac.error ? " is-absent" : "");
  }

  // Shared builders for the global-scope editors below. Each records an editor in
  // the list so one Save writes the batch through the guarded settings path.
  function globalNumberField(editors, host, label, field, value, hint) {
    var input = el("input", { type: "number", step: "any", class: "form-input", value: (value === null || value === undefined) ? "" : String(value) });
    editors.push({ scope: "global", field: field, original: value, get: function () { return input.value; }, kind: "numberSkipBlank" });
    host.appendChild(editField(label, input, hint));
  }

  function globalTextField(editors, host, label, field, value, hint, kind) {
    var input = el("input", { type: "text", class: "form-input", value: (value === null || value === undefined) ? "" : String(value) });
    editors.push({ scope: "global", field: field, original: (value === null || value === undefined) ? "" : value, get: function () { return input.value; }, kind: kind || "text" });
    host.appendChild(editField(label, input, hint));
  }

  function globalSelectField(editors, host, label, field, value, options) {
    var sel = el("select", { class: "form-input" });
    options.forEach(function (o) { var opt = el("option", { value: o, text: humanize(o) }); if (o === value) { opt.selected = true; } sel.appendChild(opt); });
    editors.push({ scope: "global", field: field, original: value, get: function () { return sel.value; }, kind: "text" });
    host.appendChild(editField(label, sel));
  }

  function globalSwitchField(editors, host, label, field, on) {
    var sw = editSwitch(on);
    editors.push({ scope: "global", field: field, original: on, get: sw.get, kind: "bool" });
    host.appendChild(el("div", { class: "switch-field" }, [el("span", { class: "form-label", text: label }), sw.node]));
  }

  // A settings section that shows its values read-only with an Edit affordance,
  // and switches to a form with Save and Cancel, matching the station cards so
  // every configuration surface is edited the same way. Each spec is a field:
  //   { label, hint, field, value, kind, options, onLabel, offLabel, advanced }.
  function readRow(f) {
    if (f.kind === "switch") { return boolRow(f.label, !!f.value, f.onLabel, f.offLabel); }
    if (f.kind === "multiselect") { return fieldRow(f.label, (f.value && f.value.length) ? f.value.join(", ") : "none"); }
    return fieldRow(f.label, (f.value === undefined ? null : f.value));
  }

  function sectionAddControl(editors, multis, parent, f) {
    if (f.kind === "number") { globalNumberField(editors, parent, f.label, f.field, f.value, f.hint); }
    else if (f.kind === "select") { globalSelectField(editors, parent, f.label, f.field, f.value, f.options); }
    else if (f.kind === "switch") { globalSwitchField(editors, parent, f.label, f.field, !!f.value); }
    else if (f.kind === "textOrNull") { globalTextField(editors, parent, f.label, f.field, f.value, f.hint, "textOrNull"); }
    else if (f.kind === "multiselect") {
      var boxes = {};
      var wrap = el("div", { class: "format-choices" });
      f.options.forEach(function (o) {
        var cb = el("input", { type: "checkbox" }); cb.checked = (f.value || []).indexOf(o) !== -1;
        boxes[o] = cb;
        wrap.appendChild(el("label", { class: "format-choice" }, [cb, el("span", { text: String(o).toUpperCase() })]));
      });
      parent.appendChild(editField(f.label, wrap));
      multis.push({ field: f.field, boxes: boxes, options: f.options, original: (f.value || []).slice(), minOne: f.minOne });
    }
    else { globalTextField(editors, parent, f.label, f.field, f.value, f.hint, "text"); }
  }

  function sectionSplit(specs, container, render) {
    var advanced = [];
    specs.forEach(function (f) { if (f.advanced) { advanced.push(f); } else { render(container, f); } });
    if (advanced.length) {
      var adv = el("details", { class: "subgroup edit-advanced" }, [el("summary", { text: "Advanced" })]);
      advanced.forEach(function (f) { render(adv, f); });
      container.appendChild(adv);
    }
  }

  function editableSection(target, desc, specs, saveLabel, footer) {
    var host = (typeof target === "string") ? region(target) : target;
    if (!host) { return; }
    clear(host);
    host.appendChild(el("p", { class: "settings-desc", text: desc }));
    var body = el("div");
    host.appendChild(body);
    if (footer) { host.appendChild(el("p", { class: "card-note", text: footer })); }
    var canEdit = state.settingsCanEdit;

    function showRead() {
      clear(body);
      sectionSplit(specs, body, function (parent, f) { parent.appendChild(readRow(f)); });
      if (canEdit) {
        var edit = el("button", { type: "button", class: "btn btn-small", text: "Edit" });
        edit.addEventListener("click", showEdit);
        body.appendChild(el("div", { class: "card-actions" }, [edit]));
      } else {
        body.appendChild(el("p", { class: "card-note", text: "Editing is available on the desktop hub." }));
      }
    }

    function showEdit() {
      clear(body);
      var editors = [], multis = [];
      var msg = el("p", { class: "form-message" });
      sectionSplit(specs, body, function (parent, f) { sectionAddControl(editors, multis, parent, f); });
      body.appendChild(msg);
      var save = el("button", { type: "button", class: "btn btn-primary", text: saveLabel });
      save.addEventListener("click", function () {
        var changes = collectChanges(editors, msg);
        if (changes === null) { return; }
        for (var i = 0; i < multis.length; i++) {
          var m = multis[i];
          var chosen = m.options.filter(function (o) { return m.boxes[o].checked; });
          if (m.minOne && !chosen.length) { msg.textContent = "Choose at least one option."; return; }
          if (chosen.slice().sort().join(",") !== m.original.slice().sort().join(",")) {
            changes.push({ scope: "global", field: m.field, value: chosen });
          }
        }
        if (!changes.length) { msg.textContent = "No changes to save."; return; }
        save.disabled = true; msg.textContent = "Saving.";
        saveSettings(changes).then(settingsSaved).catch(function (e) { save.disabled = false; msg.textContent = "Could not save: " + e.message; });
      });
      var cancel = el("button", { type: "button", class: "btn", text: "Cancel", onclick: showRead });
      body.appendChild(el("div", { class: "form-actions" }, [save, cancel]));
    }

    showRead();
  }

  function renderCaptureEditor(media) {
    media = media || {};
    var img = media.image || {}, aud = media.audio || {};
    editableSection("settings-capture",
      "How captured frames and clips are stored. Per-station capture tuning (frame rate, resolution, ByteTrack) is set on each station under Stations.",
      [
        { label: "Image format", field: "media_image_format", value: img.format, kind: "text", hint: "For example jpg or png." },
        { label: "Image quality (1 to 100)", field: "media_image_quality", value: img.quality, kind: "number" },
        { label: "Audio format", field: "media_audio_format", value: aud.format, kind: "text", hint: "For example wav." },
        { label: "Audio sample width (bytes)", field: "media_audio_sample_width_bytes", value: aud.sample_width_bytes, kind: "number" }
      ],
      "Save capture settings");
  }

  function renderAnalysisEditor(analysis) {
    analysis = analysis || {};
    var baseline = analysis.baseline || {}, sal = analysis.salience || {}, w = sal.weights || {}, anom = sal.anomaly || {};
    var th = analysis.thresholds || {}, fq = th.field_qc || {}, ver = th.verification || {}, dr = th.dream || {};
    editableSection("settings-analysis",
      "Where per-observation analysis runs, and the scientific tuning behind salience and the dream pass.",
      [
        { label: "Per-observation analysis location", field: "analysis_location", value: analysis.per_observation_analysis_location, kind: "select", options: ["pi", "desktop"] },
        { label: "Baseline period granularity", field: "baseline_period_granularity", value: baseline.period_granularity, kind: "select", options: ["month", "iso_week", "doy"], advanced: true },
        { label: "Salience weight: confidence", field: "salience_weight_confidence", value: w.confidence, kind: "number", advanced: true },
        { label: "Salience weight: anomaly", field: "salience_weight_anomaly", value: w.anomaly, kind: "number", advanced: true },
        { label: "Salience weight: rarity", field: "salience_weight_rarity", value: w.rarity, kind: "number", advanced: true },
        { label: "Anomaly min effective n", field: "salience_min_effective_n", value: anom.min_effective_n, kind: "number", advanced: true },
        { label: "Field QC pass confidence (0 to 1)", field: "field_qc_pass_confidence", value: fq.pass_confidence, kind: "number", advanced: true },
        { label: "Verification clear confidence (0 to 1)", field: "verification_clear_confidence", value: ver.clear_confidence, kind: "number", advanced: true },
        { label: "Verification max frames scored", field: "verification_max_frames_scored", value: ver.max_frames_scored, kind: "number", advanced: true },
        { label: "Dream min periods for trend", field: "dream_min_periods_for_trend", value: dr.min_periods_for_trend, kind: "number", advanced: true },
        { label: "Dream min events for correlation", field: "dream_min_events_for_correlation", value: dr.min_events_for_correlation, kind: "number", advanced: true },
        { label: "Dream min events for co-occurrence", field: "dream_min_events_for_co_occurrence", value: dr.min_events_for_co_occurrence, kind: "number", advanced: true },
        { label: "Dream min absolute effect", field: "dream_min_abs_effect", value: dr.min_abs_effect, kind: "number", advanced: true },
        { label: "Dream max p-value (0 to 1)", field: "dream_max_p_value", value: dr.max_p_value, kind: "number", advanced: true }
      ],
      "Save analysis settings");
  }

  function renderStorageEditor(buffer) {
    var host = region("settings-storage");
    if (!host) { return; }
    clear(host);
    var statusHost = el("div", { class: "storage-panel" });
    host.appendChild(statusHost);
    statusHost.appendChild(el("p", { class: "empty-state", text: "Loading storage status." }));

    var bufferHost = el("div");
    host.appendChild(bufferHost);
    buffer = buffer || {};
    editableSection(bufferHost,
      "Buffer limits that govern how the field buffer is kept before a sync.",
      [
        { label: "High-water mark (%)", field: "buffer_high_water_pct", value: buffer.high_water_pct, kind: "number", hint: "Prompts a sync at this fill level." },
        { label: "Hard ceiling (%)", field: "buffer_hard_ceiling_pct", value: buffer.hard_ceiling_pct, kind: "number", hint: "Must be greater than the high-water mark." },
        { label: "Auto-sync when reachable", field: "buffer_auto_sync_when_reachable", value: !!buffer.auto_sync_when_reachable, kind: "switch" },
        { label: "Pause capture at ceiling", field: "buffer_pause_capture_at_ceiling", value: !!buffer.pause_capture_at_ceiling, kind: "switch" }
      ],
      "Save storage settings");

    apiGet("/storage").then(function (s) { renderStorageStatus(statusHost, s); })
      .catch(function (e) { setState(statusHost, "card-note", "Could not load storage status: " + e.message); });
  }

  function storageBar(used, total) {
    var pct = Math.max(0, Math.min(100, (Number(used) / Number(total)) * 100));
    var fill = el("div", { class: "storage-bar-fill" });
    fill.style.width = pct.toFixed(1) + "%";
    return el("div", { class: "storage-bar", "aria-hidden": "true" }, [fill]);
  }

  // A folder size still being measured in the background reads as such, never
  // as unknown.
  function sizeOrMeasuring(size, measuring) {
    if ((size === null || size === undefined) && measuring) { return "measuring"; }
    return fmtBytes(size);
  }

  function renderStorageStatus(host, s) {
    clear(host);
    if (s && s.measuring) {
      // The server is measuring the data folders; read again until it is done.
      setTimeout(function () {
        if (!host.isConnected) { return; }
        apiGet("/storage").then(function (ns) { if (host.isConnected) { renderStorageStatus(host, ns); } })
          .catch(function () {});
      }, 3000);
    }
    var disk = s.disk || {};
    if (disk.total) {
      host.appendChild(el("p", { class: "settings-desc", text: "Drive that holds your Audtheia data" }));
      host.appendChild(storageBar(disk.used, disk.total));
      host.appendChild(el("p", { class: "card-note", text: fmtBytes(disk.used) + " used of " + fmtBytes(disk.total) + " (" + fmtBytes(disk.free) + " free). This is the whole drive; Audtheia's own footprint is the Database and Captured data below, and stays small until detections are stored." }));
    } else {
      host.appendChild(el("p", { class: "card-note", text: "Disk capacity is unavailable on this system." }));
    }
    host.appendChild(metricRow([
      metricCard("Database", fmtBytes((s.database || {}).size)),
      metricCard("Captured data", sizeOrMeasuring((s.data || {}).size, s.measuring)),
      metricCard("Reports", sizeOrMeasuring((s.reports || {}).size, s.measuring)),
      metricCard("Awaiting sync", fmtNum(s.total_unsynced))
    ]));
    if (s.total_unsynced) {
      var rows = Object.keys(s.unsynced || {}).filter(function (k) { return s.unsynced[k]; }).map(function (k) {
        return el("div", { class: "field-row" }, [el("span", { class: "field-label", text: humanize(k) }), el("span", { class: "field-value", text: fmtNum(s.unsynced[k]) })]);
      });
      if (rows.length) { host.appendChild(el("div", { class: "subgroup" }, [el("h4", { text: "Records awaiting sync" })].concat(rows))); }
    }
    host.appendChild(el("p", { class: "card-note", text: s.note || "" }));

    if (state.settingsCanEdit) {
      host.appendChild(renderDataDirectory(host, s));
      host.appendChild(renderArchiveControl(host, s));
    }
  }

  // Choose where captured data is stored (for example an external drive). It
  // applies to new captures; data already on disk is not moved.
  function renderDataDirectory(statusHost, s) {
    var wrap = el("div", { class: "subgroup" });
    wrap.appendChild(el("h4", { text: "Data directory" }));
    wrap.appendChild(el("p", { class: "settings-desc", text:
      "Where captured images and clips are stored. Point this at a large or external drive to keep the working drive free. It applies to new captures; data already saved is not moved." }));
    wrap.appendChild(el("p", { class: "card-note", text: "Currently: " + ((s.data && s.data.path) || "not set") }));
    var input = el("input", { type: "text", class: "form-input", placeholder: "for example D:/AudtheiaData", value: (s.data && s.data.path) || "" });
    var msg = el("p", { class: "form-message" });
    var save = el("button", { type: "button", class: "btn btn-small", text: "Save data directory" });
    save.addEventListener("click", function () {
      var path = input.value.trim();
      if (!path) { msg.textContent = "Enter a folder path."; return; }
      save.disabled = true; msg.textContent = "Saving.";
      apiSend("/settings/data-directory", "POST", { path: path })
        .then(function (r) { msg.textContent = r.note || "Saved."; save.disabled = false; apiGet("/storage").then(function (ns) { renderStorageStatus(statusHost, ns); }); })
        .catch(function (e) { save.disabled = false; msg.textContent = "Could not save: " + e.message; });
    });
    wrap.appendChild(el("div", { class: "control-row" }, [input, save]));
    wrap.appendChild(msg);
    return wrap;
  }

  // Export captured frames to a chosen folder, optionally freeing the originals
  // to reclaim space while keeping the observation record.
  function renderArchiveControl(statusHost, s) {
    var wrap = el("div", { class: "subgroup" });
    wrap.appendChild(el("h4", { text: "Export and free space" }));
    wrap.appendChild(el("p", { class: "settings-desc", text:
      "Copy captured frames (with a metadata sidecar) to another folder, for training or long-term keeping. Optionally free the originals afterward to reclaim space; the observation record, with its counts, taxa, verdicts and salience, always stays. Copying is verified before anything is freed, and the record is never deleted." }));
    var start = el("input", { type: "date", "aria-label": "From date" });
    var end = el("input", { type: "date", "aria-label": "To date" });
    var dest = el("input", { type: "text", class: "form-input", placeholder: "destination folder, for example E:/AudtheiaArchive" });
    var reclaim = el("input", { type: "checkbox", "aria-label": "Free the originals after copying" });
    var msg = el("p", { class: "form-message" });
    var run = el("button", { type: "button", class: "btn btn-small", text: "Export" });
    run.addEventListener("click", function () {
      var target = dest.value.trim();
      if (!target) { msg.textContent = "Enter a destination folder."; return; }
      if (reclaim.checked && !window.confirm("This will copy the selected frames to the destination and then delete the originals from Audtheia to free space. The observation records are kept. Continue?")) { return; }
      run.disabled = true; msg.textContent = reclaim.checked ? "Exporting and freeing space." : "Exporting.";
      apiSend("/storage/archive", "POST", {
        start: start.value || null, end: end.value || null,
        target_dir: target, reclaim: !!reclaim.checked
      }).then(function (r) {
        run.disabled = false; msg.textContent = r.note || "Done.";
        apiGet("/storage").then(function (ns) { renderStorageStatus(statusHost, ns); });
      }).catch(function (e) { run.disabled = false; msg.textContent = "Could not export: " + e.message; });
    });
    wrap.appendChild(el("div", { class: "control-row" }, [
      el("label", { class: "filter-field" }, [el("span", { text: "From" }), start]),
      el("label", { class: "filter-field" }, [el("span", { text: "To" }), end]),
      dest
    ]));
    wrap.appendChild(el("label", { class: "filter-field" }, [reclaim, el("span", { text: "Free the originals after copying (reclaim space)" })]));
    wrap.appendChild(el("div", { class: "control-row" }, [run]));
    wrap.appendChild(msg);
    return wrap;
  }

  function credStatusRow(label, on) {
    return el("div", { class: "field-row" }, [el("span", { class: "field-label", text: label }), statusPill(!!on, "Configured", "Not set")]);
  }

  function renderCredentialsEditor(status) {
    var host = region("settings-credentials");
    if (!host) { return; }
    clear(host);
    host.appendChild(el("p", { class: "settings-desc", text: "Credentials for the one-time species-data fetch. GBIF taxonomy and occurrence are anonymous; only IUCN Red List status needs a free API token. They are kept in a local file that is never committed." }));
    status = status || {};
    var body = el("div");
    host.appendChild(body);
    credRead(body, status);
  }

  function credRead(body, status) {
    clear(body);
    body.appendChild(credStatusRow("IUCN API key", status.iucn_api_key));
    body.appendChild(credStatusRow("GBIF username", status.gbif_username));
    body.appendChild(credStatusRow("GBIF password", status.gbif_password));
    if (state.settingsCanEdit) {
      var edit = el("button", { type: "button", class: "btn btn-small", text: "Edit credentials" });
      edit.addEventListener("click", function () { credEdit(body, status); });
      body.appendChild(el("div", { class: "card-actions" }, [edit]));
    } else {
      body.appendChild(el("p", { class: "card-note", text: "Entering credentials is available on the desktop hub." }));
    }
  }

  function credEdit(body, status) {
    clear(body);
    var msg = el("p", { class: "form-message" });
    var fields = [
      ["iucn_api_key", "IUCN API key", "Get a free token at api.iucnredlist.org."],
      ["gbif_username", "GBIF username", "Optional. Only for the GBIF bulk download API, which Audtheia does not use."],
      ["gbif_password", "GBIF password", "Optional."]
    ];
    var inputs = {}, clears = {};
    fields.forEach(function (f) {
      var input = el("input", { type: "password", class: "form-input", value: "", autocomplete: "off" });
      input.placeholder = status[f[0]] ? "Configured. Type to replace." : "Not set.";
      inputs[f[0]] = input;
      var clearBox = el("input", { type: "checkbox" });
      clears[f[0]] = clearBox;
      body.appendChild(el("div", { class: "cred-field" }, [
        editField(f[1], input, f[2]),
        status[f[0]] ? el("label", { class: "cred-clear" }, [clearBox, el("span", { text: "Clear" })]) : null,
        el("span", { class: "cred-status" }, [statusPill(!!status[f[0]], "Configured", "Not set")])
      ]));
    });
    body.appendChild(msg);
    var save = el("button", { type: "button", class: "btn btn-primary", text: "Save credentials" });
    save.addEventListener("click", function () {
      var values = {};
      fields.forEach(function (f) {
        var k = f[0];
        if (clears[k] && clears[k].checked) { values[k] = ""; }
        else if (inputs[k].value) { values[k] = inputs[k].value; }
      });
      if (!Object.keys(values).length) { msg.textContent = "Enter a credential, or check Clear, to change something."; return; }
      save.disabled = true; msg.textContent = "Saving.";
      apiSend("/settings/secrets", "POST", { values: values }).then(function () { loaders.settings(); })
        .catch(function (e) { save.disabled = false; msg.textContent = "Could not save: " + e.message; });
    });
    var cancel = el("button", { type: "button", class: "btn", text: "Cancel", onclick: function () { credRead(body, status); } });
    body.appendChild(el("div", { class: "form-actions" }, [save, cancel]));
  }

  // A short, built-in walkthrough, rebuilt as a foldable accordion. Each phase is
  // a card that is collapsed by default, so a first-time user opens one thing at a
  // time and is never shown everything at once. A step that carries a terminal
  // command shows it in a monospace block with a one-click copy button. The copy
  // reuses the same hidden-textarea plus execCommand path as the Connect to Pi
  // key, so it works offline over http with no clipboard-permission prompt.
  function guideCopy(text, btn) {
    var scratch = el("textarea", { class: "guide-copy-scratch", "aria-hidden": "true" });
    scratch.value = text;
    document.body.appendChild(scratch);
    scratch.select();
    try {
      document.execCommand("copy");
      var was = btn.textContent;
      btn.textContent = "Copied";
      window.setTimeout(function () { btn.textContent = was; }, 1500);
    } catch (e) { /* selection is left for a manual copy */ }
    document.body.removeChild(scratch);
  }

  // A command block: one or more command lines shown as monospace text with a
  // Copy button that copies the exact lines.
  function guideCommand(lines) {
    var text = lines.join("\n");
    var btn = el("button", { type: "button", class: "btn btn-small guide-copy", text: "Copy" });
    btn.addEventListener("click", function () { guideCopy(text, btn); });
    return el("div", { class: "guide-cmd" }, [
      el("pre", { class: "guide-cmd-text" }, [el("code", { text: text })]),
      btn
    ]);
  }

  // Build one collapsible phase from { title, steps, note }. A step is a plain
  // string, or an object { text, cmds, examples } that attaches a copyable command
  // block or a set of inline example tokens beneath the step.
  function guidePhase(phase) {
    var ol = el("ol", { class: "guide-steps" });
    phase.steps.forEach(function (s) {
      if (typeof s === "string") { ol.appendChild(el("li", { text: s })); return; }
      var li = el("li", {}, [el("span", { text: s.text })]);
      if (s.cmds) { li.appendChild(guideCommand(s.cmds)); }
      if (s.examples) {
        var ex = el("div", { class: "guide-examples" });
        s.examples.forEach(function (e) { ex.appendChild(el("code", { class: "guide-example", text: e })); });
        li.appendChild(ex);
      }
      ol.appendChild(li);
    });
    var body = el("div", { class: "fold-body" }, [ol]);
    if (phase.note) { body.appendChild(el("p", { class: "card-note guide-phase-note", text: phase.note })); }
    return el("details", { class: "fold-card guide-phase" }, [
      el("summary", { class: "guide-phase-title", text: phase.title }),
      body
    ]);
  }

  function renderSetupGuide(host) {
    if (!host) { return; }
    clear(host);
    host.appendChild(el("p", { class: "settings-desc", text: "A short walkthrough to get Audtheia running, on the desktop alone or with a Raspberry Pi field station. Open one phase at a time; any command can be copied with a click." }));

    var phases = [
      {
        title: "Set up the visual detection model (desktop)",
        steps: [
          "Get your trained detector's weights. From Roboflow, use Download Weights (not the dataset); this is the checkpoint file, for example weights.pt.",
          { text: "Export it to ONNX. This is a one-time, offline build step, not something that runs during capture:", cmds: ["pip install \"rfdetr[onnxexport]\"", "python scripts/export_rfdetr_onnx.py"] },
          "The exporter writes an .onnx file under models/visual. The exact arguments and the training workflow are in the custom models guide (docs/custom-models.md).",
          "Point the app at it in two places, because the desktop uses two models. Edit the station and set its Desktop screening model to that .onnx (the detector that runs during capture), and under Settings, Model paths set the Verification model to the same file (the re-score). One file can serve both.",
          "The .onnx file must actually exist on disk. Setting a path or a citation does not create it; if a path points at no file, capture cannot start."
        ]
      },
      {
        title: "Run desktop capture, no hardware",
        steps: [
          { text: "Open Detections, use Set capture source, pick a station, and enter a source, one of:", examples: ["webcam:0", "stream:<web page url>", "url:<direct stream url>", "file:C:/clip.mp4"] },
          "Open Detections, Capture, and press Start for that station. Detections appear below, each with its captured frame; a station with no screening model in place cannot start."
        ]
      },
      {
        title: "Connect a Raspberry Pi field station",
        steps: [
          "Settings, Stations, Add station: give it a name and environment. A station identifier is generated for you.",
          "On the station card, choose Connect to Pi and copy the shown desktop key.",
          "Flash a Raspberry Pi 5 with the AI HAT+ 2 using Raspberry Pi Imager. In the advanced options, enable SSH with public-key authentication and paste the key.",
          { text: "Boot the Pi on the same network, return to Connect to Pi, enter its address and user, and connect. It then runs on its own and broadcasts its field hotspot. The address is an IP or a name ending in .local:", examples: ["<ip address>", "<name>.local"] }
        ]
      },
      {
        title: "Add environmental sensors",
        steps: [
          "Settings, Sensors: expand a station and choose Add channel.",
          "Pick a reference sensor (pH, temperature, salinity, and so on) to fill the driver and quality-control ranges, or choose Custom, then save. Readings appear on the Sensors panel once the station is capturing."
        ]
      },
      {
        title: "Species data and reports",
        steps: [
          "Settings, Species data credentials: add your free IUCN token to enrich records with Red List conservation status. GBIF taxonomy is anonymous and needs no login.",
          "Settings, Schedules: choose how often reports and the longitudinal pass run. Generate a report any time from the Reports panel."
        ]
      }
    ];

    phases.forEach(function (p) { host.appendChild(guidePhase(p)); });

    host.appendChild(el("p", { class: "card-note", text: "Where your data lives: this desktop is the authoritative, long-term store. A Pi keeps only a rolling buffer and syncs to the desktop when they are on the same network." }));
  }

  // ----------------------------------------------------------------------
  // 8b. Train: preparing a dataset from reviewed events
  //
  // The Dataset view turns the events an expert has judged into a training set.
  // It reads the record and the stored media and writes only a new folder under
  // the datasets directory. The preview and the build come from one plan on the
  // server, so the counts shown here are the counts that get written.
  // ----------------------------------------------------------------------

  var TRAIN_CRITERIA = [
    { key: "expert_confirmed", label: "Expert Confirmed",
      hint: "A person confirmed, relabelled or rejected the event." },
    { key: "qc_passed", label: "QC Passed",
      hint: "The quality-control state is passed or verified." },
    { key: "verified", label: "Verified",
      hint: "The desktop verifier has checked the event." }
  ];

  // What would let events pass a check, said when a ticked check has none.
  var TRAIN_CRITERIA_REMEDY = {
    expert_confirmed: "Confirm, relabel or reject events in Detections first.",
    qc_passed: "Events pass quality control as they are reviewed and checked.",
    verified: "Events are Verified once the desktop verifier has checked them."
  };

  function trainEmptyReason(T) {
    var per = (T.lastCounts && T.lastCounts.per_criterion) || null;
    if (!per) { return "Nothing qualifies under these settings. Review more events, or relax a check above."; }
    var blocking = TRAIN_CRITERIA.filter(function (c) { return T.criteria[c.key] && !(per[c.key] > 0); });
    if (blocking.length) {
      var names = blocking.map(function (c) { return c.label; });
      var named = names.length === 1 ? names[0] : names.slice(0, -1).join(", ") + " and " + names[names.length - 1];
      return named + (names.length === 1 ? " has" : " have") + " 0 events, so nothing can qualify while " +
        (names.length === 1 ? "it is" : "they are") + " ticked. Untick " + (names.length === 1 ? "it" : "them") +
        " to build from the other checks. " + blocking.map(function (c) { return TRAIN_CRITERIA_REMEDY[c.key]; }).join(" ");
    }
    return "No event has passed all of the ticked checks together. The table of combinations above shows which checks your events have passed, so untick one of them or review more events.";
  }

  var TRAIN_ACTIONS = [
    ["keep", "Keep as it is"],
    ["exclude", "Leave out"],
    ["roll_up_genus", "Merge into its genus"],
    ["roll_up_family", "Merge into its family"]
  ];

  var TRAIN_LABEL_STATES = {
    positive: "Confirmed by an expert",
    negative: "Rejected as a false alarm",
    partial: "Partly judged",
    model_labelled: "Model's own label",
    unresolved: "No usable label"
  };

  var TRAIN_SPLITS = [["train", "Training"], ["validation", "Validation"], ["test", "Test"]];

  function trainState(status) {
    if (!state.train) {
      var d = (status && status.dataset_defaults) || {};
      var split = d.split || {};
      var chosen = d.default_required_criteria || ["expert_confirmed", "qc_passed"];
      var criteria = {};
      TRAIN_CRITERIA.forEach(function (c) { criteria[c.key] = chosen.indexOf(c.key) >= 0; });
      var engines = (status && status.acoustic_engines) || [];
      state.train = {
        modality: "vision",
        engine: engines.length ? engines[0].key : "",
        stationId: "",
        criteria: criteria,
        policy: {},
        options: {
          minExamples: d.min_examples_per_class === undefined ? 5 : d.min_examples_per_class,
          background: d.background_max_fraction === undefined ? 0.1 : d.background_max_fraction,
          modelLabelled: d.model_labelled_max_fraction === undefined ? 0 : d.model_labelled_max_fraction,
          maxFrames: d.max_frames_per_event === undefined ? 10 : d.max_frames_per_event,
          splitMode: split.mode || "event",
          seed: split.seed === undefined ? 20260101 : split.seed
        },
        preview: null,
        previewKey: null
      };
    }
    return state.train;
  }

  loaders.train = function () {
    loadTrainDataset();
    loadTrainSetup();
    loadTrainRuns();
  };

  function trainRequest(T) {
    var chosen = TRAIN_CRITERIA.filter(function (c) { return T.criteria[c.key]; })
      .map(function (c) { return c.key; });
    var o = T.options;
    var req = {
      modality: T.modality,
      required_criteria: chosen,
      station_id: T.stationId || null,
      class_policy: T.policy,
      min_examples_per_class: Number(o.minExamples),
      background_max_fraction: Number(o.background),
      model_labelled_max_fraction: Number(o.modelLabelled),
      split: { mode: o.splitMode, seed: Number(o.seed) }
    };
    if (T.modality === "vision") { req.max_frames_per_event = Number(o.maxFrames); }
    else { req.engine = T.engine; }
    return req;
  }

  function trainCombinationLabel(name) {
    if (name === "none") { return "None of the three"; }
    return name.split("+").map(function (p) {
      var found = TRAIN_CRITERIA.filter(function (c) { return c.key === p; })[0];
      return found ? found.label : humanize(p);
    }).join(" and ");
  }

  function loadTrainDataset() {
    var host = region("train-dataset");
    if (!host) { return; }
    clear(host);
    host.appendChild(el("p", { class: "empty-state", text: "Loading the dataset view." }));
    apiGet("/train/status").then(function (status) {
      clear(host);
      if (!status.is_desktop) {
        host.appendChild(el("p", { class: "card-note", text:
          "Training datasets are prepared on the desktop, where the record and its media live. This node is not the desktop." }));
        return;
      }
      renderTrainDataset(host, status);
    }).catch(function (e) {
      setState(host, "empty-state", "Could not load the dataset view: " + e.message);
    });
  }

  function renderTrainDataset(host, status) {
    var T = trainState(status);
    var block = el("div", { class: "info-block" });
    block.appendChild(el("p", { class: "settings-desc", text:
      "A dataset is built from events an expert has judged. Choose which checks an event must have passed, and the counts below show how many events qualify before anything is written. Building only reads the record and copies or links media into a new folder. Nothing in the record or the data folder is changed." }));
    block.appendChild(el("p", { class: "card-note", text:
      "Events are split into training, validation and test as whole events, never frame by frame, so a test score cannot be inflated by near-identical frames from the same animal. Examples that carry the model's own label are used for training only." }));

    var modality = el("select", { class: "form-input", "aria-label": "Data type" }, [
      el("option", { value: "vision", text: "Visual, camera frames" }),
      el("option", { value: "audio", text: "Acoustic, sound clips" })
    ]);
    modality.value = T.modality;

    var engine = el("select", { class: "form-input", "aria-label": "Acoustic engine" });
    (status.acoustic_engines || []).forEach(function (e) {
      engine.appendChild(el("option", { value: e.key,
        text: (e.label || e.key) + ", " + e.window_seconds + " second windows at " + e.sample_rate + " Hz" }));
    });
    engine.value = T.engine;
    var engineField = el("label", { class: "form-field" }, [
      el("span", { class: "form-label", text: "Acoustic engine" }), engine,
      el("span", { class: "form-hint", text: "Sets the window length and sample rate the sound clips are cut to." })
    ]);

    var station = el("select", { class: "form-input", "aria-label": "Station" });
    station.appendChild(el("option", { value: "", text: "All stations" }));
    (state.stations || []).forEach(function (s) {
      station.appendChild(el("option", { value: s.id, text: s.station_name || s.id }));
    });
    station.value = T.stationId;

    var counts = el("div", { class: "kv-list", "data-region": "train-counts" });
    var previewHost = el("div", { class: "train-preview", "data-region": "train-preview" });
    var message = el("p", { class: "form-message" });
    var builtHost = el("div", { "data-region": "train-built" });

    var previewBtn = el("button", { type: "button", class: "btn", text: "Preview dataset" });
    var buildBtn = el("button", { type: "button", class: "btn btn-primary", text: "Build dataset" });
    buildBtn.disabled = true;

    function markStale() {
      T.previewKey = null;
      buildBtn.disabled = true;
      if (T.preview) {
        message.textContent = "The settings changed since the last preview. Preview again before building.";
      }
    }

    var criteriaBox = el("div", { class: "train-criteria" });
    var countCells = {};
    TRAIN_CRITERIA.forEach(function (c) {
      var box = el("input", { type: "checkbox" });
      box.checked = !!T.criteria[c.key];
      var count = el("span", { class: "train-count", text: "" });
      countCells[c.key] = count;
      box.addEventListener("change", function () {
        T.criteria[c.key] = box.checked;
        markStale();
        refreshCounts();
      });
      criteriaBox.appendChild(el("label", { class: "train-criterion" }, [
        box,
        el("span", { class: "train-criterion-text" }, [
          el("span", { class: "form-label", text: c.label }),
          el("span", { class: "form-hint", text: c.hint })
        ]),
        count
      ]));
    });

    function numberField(label, hint, key, attrs) {
      var input = el("input", { type: "number", class: "form-input" });
      Object.keys(attrs).forEach(function (k) { input.setAttribute(k, attrs[k]); });
      input.value = T.options[key];
      input.addEventListener("input", function () { T.options[key] = input.value; markStale(); });
      return el("label", { class: "form-field" }, [
        el("span", { class: "form-label", text: label }), input,
        el("span", { class: "form-hint", text: hint })
      ]);
    }

    var splitMode = el("select", { class: "form-input", "aria-label": "How to divide events" }, [
      el("option", { value: "event", text: "By event" }),
      el("option", { value: "station", text: "By station, holding whole stations out" }),
      el("option", { value: "time_block", text: "By time, holding the newest events out" })
    ]);
    splitMode.value = T.options.splitMode;
    splitMode.addEventListener("change", function () { T.options.splitMode = splitMode.value; markStale(); });

    var advanced = el("div", { class: "train-advanced" }, [
      numberField("Fewest expert-judged events a class needs", "Classes below this are left out, kept with a warning, or merged into a genus or family, one class at a time, after the preview.", "minExamples", { min: "1", step: "1" }),
      numberField("Most background examples", "As a fraction of the examples of animals in each split. Background comes from events an expert rejected as false alarms.", "background", { min: "0", max: "1", step: "0.05" }),
      numberField("Most model-labelled examples", "As a fraction of the dataset. Zero keeps every label a person's.", "modelLabelled", { min: "0", max: "0.99", step: "0.05" }),
      el("label", { class: "form-field" }, [
        el("span", { class: "form-label", text: "How events are divided" }), splitMode,
        el("span", { class: "form-hint", text: "Holding out whole stations or the newest events tests whether the model works somewhere new." })
      ]),
      numberField("Random seed", "The same seed gives the same split every time.", "seed", { step: "1" })
    ]);
    var framesField = numberField("Most frames kept per event", "Spread evenly along the track, then near-identical frames are dropped.", "maxFrames", { min: "1", step: "1" });
    advanced.insertBefore(framesField, advanced.firstChild);

    function syncModalityControls() {
      engineField.hidden = T.modality !== "audio";
      framesField.hidden = T.modality !== "vision";
    }

    modality.addEventListener("change", function () {
      T.modality = modality.value;
      T.policy = {};
      T.preview = null;
      clear(previewHost);
      syncModalityControls();
      markStale();
      message.textContent = "";
      refreshCounts();
    });
    engine.addEventListener("change", function () { T.engine = engine.value; markStale(); });
    station.addEventListener("change", function () {
      T.stationId = station.value;
      T.policy = {};
      markStale();
      refreshCounts();
    });

    block.appendChild(el("div", { class: "train-controls" }, [
      el("label", { class: "form-field" }, [el("span", { class: "form-label", text: "Data type" }), modality]),
      engineField,
      el("label", { class: "form-field" }, [el("span", { class: "form-label", text: "Station" }), station])
    ]));
    block.appendChild(el("h4", { text: "Which events qualify" }));
    block.appendChild(criteriaBox);
    block.appendChild(counts);
    block.appendChild(el("h4", { text: "Settings" }));
    block.appendChild(advanced);
    block.appendChild(el("div", { class: "form-actions" }, [previewBtn, buildBtn]));
    block.appendChild(message);
    host.appendChild(block);
    host.appendChild(previewHost);
    host.appendChild(el("h3", { text: "Datasets already built" }));
    host.appendChild(builtHost);
    syncModalityControls();
    renderBuilt(builtHost, status.datasets || []);

    function criteriaParam() {
      return TRAIN_CRITERIA.filter(function (c) { return T.criteria[c.key]; })
        .map(function (c) { return c.key; }).join(",");
    }

    function refreshCounts() {
      clear(counts);
      counts.appendChild(el("p", { class: "card-note", text: "Counting events." }));
      var wantedModality = T.modality, wantedStation = T.stationId;
      apiGet("/train/candidates/summary" + query({
        modality: T.modality, station_id: T.stationId,
        criteria: criteriaParam() || "none"
      })).then(function (s) {
        if (wantedModality !== T.modality || wantedStation !== T.stationId) { return; }
        paintCounts(s);
      }).catch(function (e) {
        clear(counts);
        counts.appendChild(el("p", { class: "card-note", text: "Could not count events: " + e.message }));
      });
    }

    function paintCounts(s) {
      T.lastCounts = s;
      clear(counts);
      TRAIN_CRITERIA.forEach(function (c) {
        countCells[c.key].textContent = fmtNum(s.per_criterion[c.key] || 0) + " events";
      });
      counts.appendChild(modelKvRow("Events with a stored " + (T.modality === "vision" ? "frame" : "clip") + " and a detection", fmtNum(s.candidates)));
      counts.appendChild(modelKvRow("Qualify under the chosen checks", fmtNum(s.eligible), "kv-strong"));
      var states = Object.keys(s.label_states || {}).map(function (k) {
        return (TRAIN_LABEL_STATES[k] || humanize(k)) + " " + fmtNum(s.label_states[k]);
      }).join(", ");
      if (states) { counts.appendChild(modelKvRow("How the labels stand", states)); }
      if (s.disagreement_set) {
        counts.appendChild(modelKvRow("Verifier disagreed, expert resolved", fmtNum(s.disagreement_set) + " events"));
      }
      var combos = el("table", { class: "trust-table train-table" });
      combos.appendChild(el("thead", {}, [el("tr", {}, [
        el("th", { text: "Checks an event has passed" }), el("th", { class: "num", text: "Events" })
      ])]));
      var body = el("tbody");
      Object.keys(s.combinations || {}).forEach(function (name) {
        body.appendChild(el("tr", { class: s.combinations[name] ? "" : "muted-row" }, [
          el("td", { text: trainCombinationLabel(name) }),
          el("td", { class: "num", text: fmtNum(s.combinations[name]) })
        ]));
      });
      combos.appendChild(body);
      counts.appendChild(combos);
      counts.appendChild(el("p", { class: "form-hint", text:
        "An event missing a step is not hidden. It is counted here so you can see what review, quality control or verification would add." }));
    }

    function paintPreview(summary) {
      renderTrainPreview(previewHost, summary, T, function (key, action) {
        T.policy[key] = action;
        runPreview();
      }, runPreview);
    }

    function runPreview() {
      var req = trainRequest(T);
      message.textContent = "Planning the dataset. A large record can take a minute.";
      previewBtn.disabled = true; buildBtn.disabled = true;
      apiSend("/train/dataset/preview", "POST", req).then(function (summary) {
        T.preview = summary;
        T.previewKey = JSON.stringify(req);
        message.textContent = "";
        paintPreview(summary);
        buildBtn.disabled = !!summary.empty || !(summary.totals.train.examples > 0);
      }).catch(function (e) {
        message.textContent = "Could not plan the dataset: " + e.message;
      }).then(function () { previewBtn.disabled = false; });
    }

    previewBtn.addEventListener("click", runPreview);
    buildBtn.addEventListener("click", function () {
      var req = trainRequest(T);
      if (T.previewKey !== JSON.stringify(req)) {
        message.textContent = "Preview again first, so what is built matches what you saw.";
        buildBtn.disabled = true;
        return;
      }
      message.textContent = "Writing the dataset.";
      previewBtn.disabled = true; buildBtn.disabled = true;
      apiSend("/train/dataset/build", "POST", req).then(function (r) {
        message.textContent = r.already_exists
          ? "This exact dataset was already built at " + r.path + ". Nothing was written again."
          : "Wrote dataset " + r.dataset_id + " to " + r.path + ".";
        return apiGet("/train/status").then(function (fresh) { renderBuilt(builtHost, fresh.datasets || []); });
      }).catch(function (e) {
        message.textContent = "Could not build the dataset: " + e.message;
      }).then(function () {
        previewBtn.disabled = false;
        buildBtn.disabled = T.previewKey === null;
      });
    });

    if (T.preview) {
      paintPreview(T.preview);
      buildBtn.disabled = T.previewKey === null || !!T.preview.empty || !(T.preview.totals.train.examples > 0);
    }
    refreshCounts();
  }

  function renderBuilt(host, datasets) {
    clear(host);
    if (!datasets.length) {
      host.appendChild(el("p", { class: "empty-state", text: "No dataset has been built yet." }));
      return;
    }
    var table = el("table", { class: "trust-table train-table" });
    table.appendChild(el("thead", {}, [el("tr", {}, [
      el("th", { text: "Dataset" }), el("th", { text: "Type" }), el("th", { text: "Built" }),
      el("th", { class: "num", text: "Training" }), el("th", { class: "num", text: "Validation" }),
      el("th", { class: "num", text: "Test" })
    ])]));
    var body = el("tbody");
    datasets.forEach(function (d) {
      var t = d.totals || {};
      function cell(k) { return el("td", { class: "num", text: t[k] ? fmtNum(t[k].examples) : "-" }); }
      body.appendChild(el("tr", {}, [
        el("td", { class: "mono", text: d.dataset_id || "" }),
        el("td", { text: d.modality === "audio" ? "Acoustic" : "Visual" }),
        el("td", { text: d.created_at ? fmtTime(d.created_at) : "-" }),
        cell("train"), cell("validation"), cell("test")
      ]));
    });
    table.appendChild(body);
    host.appendChild(table);
  }

  // One identity per species. A label no rule could match to the backbone, such
  // as a model's own class name, is mapped once by a person, choosing the taxon
  // from the backbone search so only a real key is stored, or kept as its own
  // class. The record is never changed; the decision lives beside the datasets.
  function trainIdentitySend(body, status, done, savedText) {
    status.textContent = "Saving.";
    apiSend("/train/identity/labels", "POST", body).then(function () {
      status.textContent = savedText || "Saved. Planning the dataset again.";
      done();
    }).catch(function (e) { status.textContent = "Could not save: " + e.message; });
  }

  function trainIdentityPicker(label, status, done, savedText) {
    var box = el("div", { class: "correction-search train-identity-picker" });
    var input = el("input", { type: "text", class: "correction-input", "aria-label": "Species for " + label,
      placeholder: "Type at least two letters of the scientific name" });
    var results = el("div", { class: "correction-results" });
    box.appendChild(input);
    box.appendChild(results);
    var timer = null;
    input.addEventListener("input", function () {
      if (timer) { clearTimeout(timer); }
      var term = input.value.trim();
      if (term.length < 2) { clear(results); return; }
      timer = setTimeout(function () {
        apiGet("/species/search" + query({ q: term })).then(function (data) {
          clear(results);
          if (data.index_available === false) {
            results.appendChild(el("p", { class: "form-hint", text: "The taxonomic index has not been built yet, so a species cannot be chosen." }));
            return;
          }
          var list = data.results || [];
          if (!list.length) {
            results.appendChild(el("p", { class: "form-hint", text: "No matching taxon in the shipped backbone." }));
            return;
          }
          list.forEach(function (r) {
            var line = r.canonical_name;
            if (r.status === "SYNONYM" && r.accepted_name) { line += ", a synonym of " + r.accepted_name; }
            var opt = el("button", { type: "button", class: "correction-result", text: line });
            opt.addEventListener("click", function () {
              clear(results);
              input.value = r.canonical_name;
              trainIdentitySend({ label: label, action: "map", gbif_usage_key: r.usage_key }, status, done, savedText);
            });
            results.appendChild(opt);
          });
        }).catch(function (e) {
          clear(results);
          results.appendChild(el("p", { class: "form-hint", text: "Species search failed: " + e.message }));
        });
      }, 150);
    });
    return box;
  }

  function renderTrainIdentity(host, identity, onIdentity) {
    if (!identity) { return; }
    var merged = identity.merged || [];
    var unresolved = identity.unresolved || [];
    var kept = (identity.kept_as_label || []).map(function (k) {
      return { label: k.label, text: k.label + " is kept as its own class by your decision. " };
    });
    (identity.classes || []).forEach(function (c) {
      (c.labels || []).forEach(function (l) {
        if (l.method === "label_map") {
          kept.push({ label: l.label, text: l.label + " is mapped to " + c.class_name + " by your decision. " });
        }
      });
    });
    if (!merged.length && !unresolved.length && !kept.length) { return; }
    host.appendChild(el("h4", { text: "One identity per species" }));
    host.appendChild(el("p", { class: "form-hint", text:
      "Every label is matched to the shipped taxonomic backbone, so one species named two ways becomes one class. Your record is not changed." }));
    if (merged.length) {
      var ml = el("ul", { class: "train-notes" });
      merged.forEach(function (m) {
        ml.appendChild(el("li", { text: m.labels.map(function (l) { return l.label; }).join(", ") + " are one taxon, " + m.class_name + "." }));
      });
      host.appendChild(ml);
    }
    if (unresolved.length) {
      host.appendChild(el("p", { class: "form-hint", text:
        "These labels could not be matched to the backbone. Map each one to its species once, or keep it as its own class if it is a morphotype or an informal name." }));
      var ut = el("table", { class: "trust-table train-table train-identity" });
      ut.appendChild(el("thead", {}, [el("tr", {}, [
        el("th", { text: "Label" }), el("th", { text: "Why it was not matched" }), el("th", { text: "Decision" })
      ])]));
      var ub = el("tbody");
      unresolved.forEach(function (u) {
        var status = el("p", { class: "form-hint", role: "status" });
        var cell = el("td");
        var mapBtn = el("button", { type: "button", class: "btn", text: "Map to a species" });
        var keepBtn = el("button", { type: "button", class: "btn", text: "Keep as its own class" });
        mapBtn.addEventListener("click", function () {
          mapBtn.disabled = true;
          cell.insertBefore(trainIdentityPicker(u.label, status, onIdentity), status);
        });
        keepBtn.addEventListener("click", function () {
          keepBtn.disabled = true;
          trainIdentitySend({ label: u.label, action: "keep" }, status, onIdentity);
        });
        cell.appendChild(el("div", { class: "correction-actions" }, [mapBtn, keepBtn]));
        cell.appendChild(status);
        ub.appendChild(el("tr", {}, [el("td", { class: "mono", text: u.label }), el("td", { text: u.reason || "" }), cell]));
      });
      ut.appendChild(ub);
      host.appendChild(ut);
    }
    if (kept.length) {
      var kl = el("ul", { class: "train-notes" });
      kept.forEach(function (k) {
        var status = el("span", { class: "form-hint", role: "status" });
        var undo = el("button", { type: "button", class: "btn btn-small", text: "Undo" });
        undo.addEventListener("click", function () {
          undo.disabled = true;
          trainIdentitySend({ label: k.label, action: "clear" }, status, onIdentity);
        });
        kl.appendChild(el("li", {}, [el("span", { text: k.text }), undo, status]));
      });
      host.appendChild(kl);
    }
  }

  function renderTrainPreview(host, s, T, onPolicy, onIdentity) {
    clear(host);
    host.appendChild(el("h3", { text: "Preview" }));
    if (s.empty) {
      host.appendChild(el("p", { class: "empty-state", text: trainEmptyReason(T) }));
    }

    host.appendChild(metricRow(TRAIN_SPLITS.map(function (p) {
      var t = s.totals[p[0]];
      return metricCard(p[1] + " examples from " + fmtNum(t.events) + (t.events === 1 ? " event" : " events"), fmtNum(t.examples));
    })));
    host.appendChild(modelKvRow("Dataset id", s.dataset_id, "mono"));
    host.appendChild(modelKvRow("Events divided", s.split_mode_used === "event" ? "by event" : s.split_mode_used === "station" ? "by station" : "by time"));
    var bg = s.background || {};
    var bgText = TRAIN_SPLITS.map(function (p) {
      var b = bg[p[0]] || { kept: 0, available: 0 };
      return p[1].toLowerCase() + " " + fmtNum(b.kept) + " of " + fmtNum(b.available);
    }).join(", ");
    host.appendChild(modelKvRow("Background kept", bgText));
    if (T.modality === "vision") {
      var bx = s.box_stats || {};
      host.appendChild(modelKvRow("Boxes", fmtNum(bx.model || 0) + " from the model, " + fmtNum(bx.expert_adjusted || 0) + " adjusted and " + fmtNum(bx.expert_added || 0) + " added by an expert"));
    }

    if ((s.warnings || []).length) {
      host.appendChild(el("h4", { text: "Read before building" }));
      var list = el("ul", { class: "train-warnings" });
      s.warnings.forEach(function (w) {
        list.appendChild(el("li", {}, [badge("Note", "warn"), el("span", { text: " " + w })]));
      });
      host.appendChild(list);
    }

    renderTrainIdentity(host, s.identity, onIdentity || function () {});

    var before = s.classes_before || [];
    if (before.length) {
      host.appendChild(el("h4", { text: "What to do with each class" }));
      host.appendChild(el("p", { class: "form-hint", text:
        "Classes with few expert-judged events cannot be learned or scored reliably. Choose for each one. Merging uses the taxonomic backbone shipped with Audtheia, with no internet needed." }));
      var pt = el("table", { class: "trust-table train-table" });
      pt.appendChild(el("thead", {}, [el("tr", {}, [
        el("th", { text: "Class" }), el("th", { class: "num", text: "Expert-judged events" }),
        el("th", { text: "Decision" }), el("th", { text: "Result" })
      ])]));
      var pb = el("tbody");
      before.forEach(function (row) {
        var dec = (s.class_policy || {})[row.class_key] || { action: "keep" };
        var sel = el("select", { class: "form-input", "aria-label": "Decision for " + row.class_name });
        TRAIN_ACTIONS.forEach(function (a) { sel.appendChild(el("option", { value: a[0], text: a[1] })); });
        sel.value = dec.action;
        sel.addEventListener("change", function () { onPolicy(row.class_key, sel.value); });
        pb.appendChild(el("tr", { class: dec.under_threshold ? "" : "muted-row" }, [
          el("td", { text: row.class_name }),
          el("td", { class: "num", text: fmtNum(row.events) }),
          el("td", {}, [sel]),
          el("td", { text: dec.note || (dec.under_threshold ? "below the threshold" : "") })
        ]));
      });
      pt.appendChild(pb);
      host.appendChild(pt);
    }

    var classes = s.classes || [];
    if (classes.length) {
      host.appendChild(el("h4", { text: "Classes in the dataset" }));
      var ct = el("table", { class: "trust-table train-table" });
      ct.appendChild(el("thead", {}, [el("tr", {}, [
        el("th", { text: "Class" }), el("th", { class: "num", text: "Training" }),
        el("th", { class: "num", text: "Validation" }), el("th", { class: "num", text: "Test" }),
        el("th", { text: "Scored" })
      ])]));
      var cb = el("tbody");
      classes.forEach(function (c) {
        var name = c.class_name;
        if ((c.merged_from || []).length) {
          name += " (includes " + c.merged_from.map(function (m) { return m.class_name; }).join(", ") + ")";
        }
        function cell(k) {
          var n = (c.counts || {})[k] || { events: 0, instances: 0 };
          return el("td", { class: "num", text: fmtNum(n.instances) + " in " + fmtNum(n.events) });
        }
        cb.appendChild(el("tr", {}, [
          el("td", { text: name }), cell("train"), cell("validation"), cell("test"),
          el("td", {}, [c.tested ? badge("Scored", "ok") : badge("Untested", "warn")])
        ]));
      });
      ct.appendChild(cb);
      host.appendChild(ct);
      host.appendChild(el("p", { class: "form-hint", text:
        "Each count reads as examples in events. An untested class is still trained on but has too few expert-judged events to hold one out, so it gets no score." }));
    }

    var sk = s.skipped || {};
    var notes = [];
    if ((sk.events || []).length) { notes.push(fmtNum(sk.events.length) + (sk.events.length === 1 ? " event" : " events") + " left out, for example " + sk.events[0].event + ": " + sk.events[0].reason); }
    if (sk.missing_media) { notes.push(fmtNum(sk.missing_media) + " files were missing from storage"); }
    if (sk.near_duplicates) { notes.push(fmtNum(sk.near_duplicates) + " near-identical frames dropped"); }
    Object.keys(sk.frames_left_out || {}).forEach(function (reason) {
      notes.push(fmtNum(sk.frames_left_out[reason]) + " frames left out, " + reason);
    });
    if (sk.model_labelled_removed) { notes.push(fmtNum(sk.model_labelled_removed) + " model-labelled examples over the cap removed"); }
    if (notes.length) {
      host.appendChild(el("h4", { text: "Left out" }));
      var nl = el("ul", { class: "train-notes" });
      notes.forEach(function (n) { nl.appendChild(el("li", { text: n })); });
      host.appendChild(nl);
    }
  }

  // ----------------------------------------------------------------------
  // 8c. Train: installing the training components and starting a run
  //
  // The training libraries live in separate folders, one for images and one for
  // sounds, and are installed only when the person presses the button, after
  // seeing the real download size. A run starts only when the safety checks
  // pass, and its worker reports through its own folder, which the Runs view
  // reads every few seconds.
  // ----------------------------------------------------------------------

  var TRAIN_POLL_MS = 3000;
  var TRAIN_ENGINES = { images: "vision_detector", sounds: "acoustic_head" };

  var TRAIN_ADVANCED = {
    images: [
      ["epochs", "Epochs", "How many times the model sees every training image. Early stopping may end it sooner.", 1, 1],
      ["batch_size", "Images per update", "How many images the model learns from before each change to its weights. Gentle feeds them one at a time and adds up their learning signal, so the batch is the same.", 1, 1],
      ["learning_rate", "Learning rate", "How large each change to the weights is. The default is the library's tested value.", 0, "any"],
      ["encoder_learning_rate", "Encoder learning rate", "The learning rate of the part of the model that reads the image.", 0, "any"],
      ["weight_decay", "Weight decay", "A small pull towards simpler weights, which helps the model generalise.", 0, "any"],
      ["early_stopping_patience", "Early stopping patience", "Stop after this many epochs without the validation score rising.", 1, 1],
      ["checkpoint_interval", "Full checkpoint every", "Epochs between kept full checkpoints. The newest epoch is always saved so the run can resume.", 1, 1]
    ],
    sounds: [
      ["epochs", "Epochs", "How many times the final layer sees every training window. Early stopping may end it sooner.", 1, 1],
      ["batch_size", "Windows per update", "How many windows the final layer learns from before each change to its weights. It is the same in both speeds.", 1, 1],
      ["learning_rate", "Learning rate", "How large each change to the final layer's weights is.", 0, "any"],
      ["dropout", "Dropout", "The share of the base model's summary hidden at random during training, which helps the layer generalise. At least 0 and below 1.", 0, "any"],
      ["early_stopping_patience", "Early stopping patience", "Stop after this many epochs without the validation score rising.", 1, 1]
    ]
  };

  var TRAIN_STATUS_TEXT = {
    queued: "Waiting to start", preparing: "Preparing", running: "Training", paused: "Paused",
    completed: "Finished", failed: "Stopped by an error", cancelled: "Cancelled", interrupted: "Interrupted"
  };

  function trainRunState() {
    if (!state.trainRun) {
      state.trainRun = { kind: "images", datasetId: "", base: "", mode: "", name: "", startKind: "pretrained",
                         checkpoint: "", overrides: {}, continueWhileCapturing: false, estimate: null };
    }
    return state.trainRun;
  }

  function trainEngine() { return TRAIN_ENGINES[trainRunState().kind] || TRAIN_ENGINES.images; }

  function trainStillShown(node) {
    return node && node.isConnected && state.activePanel === "train";
  }

  function trainFmtHours(h) {
    if (h === null || h === undefined) { return "not measured yet"; }
    if (h < 1) { return Math.max(1, Math.round(h * 60)) + " minutes"; }
    return h.toFixed(1) + " hours";
  }

  function trainNote(text, kind) {
    return el("p", { class: kind || "card-note", text: text });
  }

  function loadTrainSetup() {
    var host = region("train-train");
    if (!host) { return; }
    clear(host);
    host.appendChild(el("p", { class: "empty-state", text: "Reading this computer and the training components." }));
    Promise.all([apiGet("/train/status"), apiGet("/train/hardware"), apiGet("/train/components" + query({ engine: trainEngine() }))])
      .then(function (res) {
        clear(host);
        renderTrainSetup(host, res[0], res[1], res[2]);
      })
      .catch(function (e) {
        setState(host, "empty-state", "Could not load the Train view: " + e.message);
      });
  }

  function renderTrainSetup(host, status, hw, comp) {
    var R = trainRunState();
    var kinds = el("div", { class: "train-criteria", role: "radiogroup", "aria-label": "What to train" });
    [["images", "Images", "A detector for the camera frames, trained from your expert-confirmed boxes."],
     ["sounds", "Sounds", "A species layer on top of a fixed base sound model, trained from your expert-confirmed clips."]].forEach(function (k) {
      var radio = el("input", { type: "radio", name: "train-kind", value: k[0] });
      radio.checked = R.kind === k[0];
      radio.addEventListener("change", function () {
        if (!radio.checked) { return; }
        R.kind = k[0]; R.datasetId = ""; R.overrides = {}; R.estimate = null;
        loadTrainSetup();
      });
      kinds.appendChild(el("label", { class: "train-criterion" }, [radio,
        el("span", { class: "train-criterion-text" }, [el("span", { class: "form-label", text: k[1] }), el("span", { class: "form-hint", text: k[2] })])]));
    });
    var kindBlock = el("div", { class: "info-block" });
    kindBlock.appendChild(el("h4", { text: "What to train" }));
    kindBlock.appendChild(kinds);
    host.appendChild(kindBlock);

    var hwBlock = el("div", { class: "info-block" });
    hwBlock.appendChild(el("h4", { text: "This computer" }));
    (hw.lines || []).forEach(function (line) { hwBlock.appendChild(el("p", { class: "settings-desc", text: line })); });
    var check = hw.start_check || { stop: [], warnings: [] };
    check.stop.forEach(function (s) { hwBlock.appendChild(trainNote(s.message, "form-message train-stop")); });
    check.warnings.forEach(function (w) { hwBlock.appendChild(trainNote(w.message)); });
    hwBlock.appendChild(trainNote("Training is ordinary computation and cannot damage the computer. A long run keeps the processor busy for hours, so Audtheia will not start on battery, pauses, keeping every finished epoch, if the charger is removed, the battery runs low, the disk fills or the computer reports overheating, and Gentle limits how hard the processor works."));
    var recheck = el("button", { type: "button", class: "btn", text: "Check again" });
    recheck.addEventListener("click", loadTrainSetup);
    hwBlock.appendChild(el("div", { class: "form-actions" }, [recheck]));
    host.appendChild(hwBlock);

    var compBlock = el("div", { class: "info-block", "data-region": "train-components" });
    host.appendChild(compBlock);
    renderTrainComponents(compBlock, comp, hw);

    if (comp.state !== "ready") {
      host.appendChild(trainNote("Once the training components are installed, the choices for a run appear here. Building and exporting datasets works without them."));
      return;
    }
    renderTrainForm(host, status, hw, comp, R);
  }

  function renderTrainComponents(block, comp, hw) {
    var sounds = trainRunState().kind === "sounds";
    clear(block);
    block.appendChild(el("h4", { text: sounds ? "Sound training components" : "Image training components" }));
    var msg = el("p", { class: "form-message" });
    if (comp.state === "ready") {
      var c = comp.component || {};
      var test = c.self_test || {};
      block.appendChild(el("p", { class: "settings-desc", text: sounds
        ? "Installed in a separate folder, so the everyday application is unchanged. TensorFlow " + (test.tensorflow || "") + ", training on the processor. The base sound model is downloaded into the same folder at the start of the first run."
        : "Installed in a separate folder, so the everyday application is unchanged. PyTorch " + (test.torch || "") + ", training on " + (test.device || "the processor") + "." }));
      var remove = el("button", { type: "button", class: "btn", text: "Remove training components" });
      var armed = false;
      remove.addEventListener("click", function () {
        if (!armed) {
          armed = true;
          remove.textContent = "Press again to remove them";
          msg.textContent = sounds
            ? "This deletes only the sound training environment folder, with the downloaded base model inside it. Datasets, runs and models are kept."
            : "This deletes only the training environment folder. Datasets, runs and models are kept.";
          return;
        }
        remove.disabled = true;
        apiSend("/train/components/remove", "POST", { engine: trainEngine(), confirm: true })
          .then(function () { loadTrainSetup(); })
          .catch(function (e) { remove.disabled = false; msg.textContent = e.message; });
      });
      block.appendChild(el("div", { class: "form-actions" }, [remove]));
      block.appendChild(msg);
      return;
    }
    if (comp.state === "installing" || (comp.job && comp.job.state === "running")) {
      block.appendChild(el("p", { class: "settings-desc", text: "Installing: " + ((comp.job && comp.job.message) || "working") }));
      var logBox = el("pre", { class: "train-log" });
      block.appendChild(logBox);
      trainFollowInstallLog(block, logBox, 0);
      return;
    }
    if (comp.state === "incomplete") {
      block.appendChild(el("p", { class: "form-message train-stop", text:
        "An earlier install did not finish" + (comp.job && comp.job.message ? ": " + comp.job.message : ".") +
        " Remove it, then install again." }));
      var clean = el("button", { type: "button", class: "btn", text: "Remove the unfinished install" });
      clean.addEventListener("click", function () {
        clean.disabled = true;
        apiSend("/train/components/remove", "POST", { engine: trainEngine(), confirm: true })
          .then(function () { loadTrainSetup(); })
          .catch(function (e) { clean.disabled = false; msg.textContent = e.message; });
      });
      block.appendChild(el("div", { class: "form-actions" }, [clean]));
      block.appendChild(msg);
      return;
    }
    block.appendChild(el("p", { class: "settings-desc", text: sounds
      ? "Training a sound model needs TensorFlow and the TFLite runtime. They are large, so they are installed only when you ask, into their own folder beside the application. First Audtheia asks the package servers exactly what would be downloaded for this computer and shows the real size. Nothing is installed until you press the download button."
      : "Training needs PyTorch and the RF-DETR training library. They are large, so they are installed only when you ask, into their own folder beside the application. First Audtheia asks the package servers exactly what would be downloaded for this computer and shows the real size. Nothing is installed until you press the download button." }));
    var choice = hw.choice || {};
    if (!sounds && choice.reason) { block.appendChild(trainNote(choice.reason)); }
    var planBtn = el("button", { type: "button", class: "btn", text: "Work out the download size" });
    var planHost = el("div");
    planBtn.addEventListener("click", function () {
      planBtn.disabled = true;
      msg.textContent = "Asking the package servers. This needs the internet and can take a few minutes.";
      apiSend("/train/components/plan", "POST", { engine: trainEngine() })
        .then(function () { trainWaitPlan(block, planHost, planBtn, msg); })
        .catch(function (e) { planBtn.disabled = false; msg.textContent = e.message; });
    });
    block.appendChild(el("div", { class: "form-actions" }, [planBtn]));
    block.appendChild(msg);
    block.appendChild(planHost);
    if (comp.plan_job && comp.plan_job.status === "done" && comp.plan_job.result) {
      trainShowPlan(planHost, comp.plan_job.result, msg);
    }
  }

  function trainWaitPlan(block, planHost, planBtn, msg) {
    apiGet("/train/components" + query({ engine: trainEngine() })).then(function (comp) {
      if (!trainStillShown(block)) { return; }
      var job = comp.plan_job || {};
      if (job.status === "running") {
        window.setTimeout(function () { trainWaitPlan(block, planHost, planBtn, msg); }, 1500);
        return;
      }
      planBtn.disabled = false;
      if (job.status === "error") { msg.textContent = job.error || "The download size could not be worked out."; return; }
      msg.textContent = "";
      trainShowPlan(planHost, job.result, msg);
    }).catch(function (e) { planBtn.disabled = false; msg.textContent = e.message; });
  }

  function trainShowPlan(planHost, plan, msg) {
    clear(planHost);
    if (!plan) { return; }
    var gb = plan.download_gb;
    var size = gb >= 1 ? gb.toFixed(2) + " GB" : Math.max(1, Math.round(gb * 1024)) + " MB";
    planHost.appendChild(modelKvRow("Download", size + " in " + fmtNum((plan.files || []).length) + " files"));
    if (plan.files_without_size) {
      planHost.appendChild(modelKvRow("Files the server did not size", fmtNum(plan.files_without_size)));
    }
    if ((plan.torch_pins || []).length) {
      planHost.appendChild(modelKvRow("PyTorch build", plan.torch_pins.join(", ")));
      planHost.appendChild(modelKvRow("Downloaded from", plan.index_url + " and the standard package index"));
    } else {
      planHost.appendChild(modelKvRow("Packages", (plan.packages || []).join(", ")));
      planHost.appendChild(modelKvRow("Downloaded from", "the standard package index"));
    }
    planHost.appendChild(modelKvRow("Installed into", plan.path));
    if (plan.cluster_warning) {
      planHost.appendChild(el("p", { class: "form-message" }, [badge("Disk space", "warn"), el("span", { text: " " + plan.cluster_warning })]));
    }
    planHost.appendChild(trainNote(plan.internet_needed + " " + plan.installed_size_note));
    planHost.appendChild(trainNote((plan.torch_pins || []).length
      ? "Licences: PyTorch is BSD-3-Clause and the RF-DETR training library is Apache-2.0. The pretrained weights of each size are downloaded once, the first time that size is trained."
      : "Licences: TensorFlow and the TFLite runtime are Apache-2.0. The base sound model is downloaded once at the start of the first run, and its own licence is shown before you start."));
    var install = el("button", { type: "button", class: "btn btn-primary", text: "Download and install " + size });
    install.addEventListener("click", function () {
      install.disabled = true;
      apiSend("/train/components/install", "POST", { engine: trainEngine(), confirm: true })
        .then(function () { loadTrainSetup(); })
        .catch(function (e) { install.disabled = false; msg.textContent = e.message; });
    });
    planHost.appendChild(el("div", { class: "form-actions" }, [install]));
  }

  function trainFollowInstallLog(block, logBox, offset) {
    if (!trainStillShown(block)) { return; }
    apiGet("/train/components/log" + query({ engine: trainEngine(), offset: offset })).then(function (res) {
      if (res.text) {
        logBox.textContent = (logBox.textContent + res.text).slice(-20000);
        logBox.scrollTop = logBox.scrollHeight;
      }
      return apiGet("/train/components" + query({ engine: trainEngine() })).then(function (comp) {
        if (comp.state === "installing" || (comp.job && comp.job.state === "running")) {
          window.setTimeout(function () { trainFollowInstallLog(block, logBox, res.next_offset); }, TRAIN_POLL_MS);
        } else {
          loadTrainSetup();
        }
      });
    }).catch(function () {
      window.setTimeout(function () { trainFollowInstallLog(block, logBox, offset); }, TRAIN_POLL_MS);
    });
  }

  function trainSoundEngine(status, dataset) {
    var key = dataset && dataset.engine;
    return (status.acoustic_engines || []).filter(function (e) { return e.key === key; })[0] || null;
  }

  function trainLicenceText(base) {
    var text = "The " + base.label + " base model is licensed " + base.licence + ", and a model trained on top of it carries the same terms.";
    if (/\bNC\b/.test(base.licence)) {
      text += " That licence allows non-commercial use only, asks for attribution, and requires a model built on it to be shared under the same licence.";
    }
    return text;
  }

  function renderTrainForm(host, status, hw, comp, R) {
    var sounds = R.kind === "sounds";
    var device = sounds ? "cpu" : (((comp.component || {}).self_test || {}).device || "cpu");
    var datasets = (status.datasets || []).filter(function (d) { return d.modality === (sounds ? "audio" : "vision"); });
    var block = el("div", { class: "info-block" });
    block.appendChild(el("h4", { text: "A new training run" }));
    block.appendChild(el("p", { class: "settings-desc", text: sounds
      ? "The base sound model stays fixed and summarises every window; Audtheia trains only a small final layer that turns that summary into your species. The final accuracy is decided by the quantity and quality of your labels, not by the app."
      : "Audtheia uses the same open training method Roboflow publishes. The final accuracy is decided by the quantity and quality of your labels, not by the app." }));
    if (!datasets.length) {
      block.appendChild(trainNote(sounds ? "Build a sound dataset in the Dataset view first." : "Build a visual dataset in the Dataset view first."));
      host.appendChild(block);
      return;
    }
    if (!R.datasetId || !datasets.some(function (d) { return d.dataset_id === R.datasetId; })) {
      R.datasetId = datasets[0].dataset_id;
    }
    var bases = status.vision_bases || [];
    if (!R.base) { R.base = device === "cpu" ? "nano" : (bases[1] || bases[0] || {}).key || "nano"; }
    if (!R.mode) { R.mode = device === "cpu" ? "gentle" : "full_speed"; }
    function currentDataset() { return datasets.filter(function (d) { return d.dataset_id === R.datasetId; })[0]; }

    var dsSelect = el("select", { class: "form-input", "aria-label": "Dataset" });
    datasets.forEach(function (d) {
      var t = d.totals || {};
      dsSelect.appendChild(el("option", { value: d.dataset_id, text: d.dataset_id + ", " +
        fmtNum((t.train || {}).examples || 0) + (sounds ? " training windows" : " training images") }));
    });
    dsSelect.value = R.datasetId;

    var engineHost = el("div");
    var licenceHost = el("div");
    var startBtn = el("button", { type: "button", class: "btn btn-primary", text: "Start training" });
    function paintSoundEngine() {
      clear(engineHost);
      clear(licenceHost);
      if (!sounds) { return; }
      var engine = trainSoundEngine(status, currentDataset());
      if (!engine) {
        engineHost.appendChild(trainNote("This dataset does not name a sound engine Audtheia knows. Build it again in the Dataset view.", "form-message train-stop"));
        startBtn.disabled = true;
        return;
      }
      engineHost.appendChild(modelKvRow("Engine", engine.label + ", " + engine.sample_rate + " Hz, " + engine.window_seconds + " second windows"));
      if (!engine.base) {
        engineHost.appendChild(trainNote("The " + engine.label + " engine has no base model in this version yet, so it cannot train. A sound dataset built for the other engine can.", "form-message train-stop"));
        startBtn.disabled = true;
        return;
      }
      engineHost.appendChild(modelKvRow("Base model", engine.base.label + ", downloaded once, " + (engine.base.download_bytes / 1e6).toFixed(1) + " MB"));
      licenceHost.appendChild(trainNote(trainLicenceText(engine.base)));
      startBtn.disabled = false;
    }
    dsSelect.addEventListener("change", function () { R.datasetId = dsSelect.value; R.estimate = null; paintSoundEngine(); paintEstimate(); });

    var baseSelect = el("select", { class: "form-input", "aria-label": "Model size" });
    bases.forEach(function (b) {
      baseSelect.appendChild(el("option", { value: b.key, text: b.label + ", " + b.resolution + " pixels" }));
    });
    baseSelect.value = R.base;
    baseSelect.addEventListener("change", function () { R.base = baseSelect.value; R.estimate = null; paintEstimate(); });

    var nameInput = el("input", { type: "text", class: "form-input", maxLength: 40, placeholder: sounds ? "for example Dawn" : "for example Reef" });
    nameInput.value = R.name;
    var nameHint = el("span", { class: "form-hint", text: "Letters, digits, hyphens or underscores. Each new run of the same name becomes the next version." });
    var nameTimer = null;
    nameInput.addEventListener("input", function () {
      R.name = nameInput.value;
      window.clearTimeout(nameTimer);
      nameTimer = window.setTimeout(function () {
        if (!R.name) { nameHint.textContent = "Letters, digits, hyphens or underscores."; return; }
        apiGet("/train/model-name" + query({ name: R.name })).then(function (res) {
          nameHint.textContent = res.valid ? "The model will be named " + res.planned + "." : res.message;
        }).catch(function () { /* the check runs again on the next keystroke */ });
      }, 250);
    });

    var startKind = el("select", { class: "form-input", "aria-label": "Start from" }, [
      el("option", { value: "pretrained", text: "The pretrained weights of this size" }),
      el("option", { value: "checkpoint", text: "My own PyTorch checkpoint (.pth)" })
    ]);
    startKind.value = R.startKind;
    var ckpt = el("input", { type: "text", class: "form-input", placeholder: "Full path to a .pth file" });
    ckpt.value = R.checkpoint;
    var ckptField = el("label", { class: "form-field" }, [
      el("span", { class: "form-label", text: "Checkpoint file" }), ckpt,
      el("span", { class: "form-hint", text: "An ONNX file cannot be trained further. A checkpoint with a different number of classes is accepted and its last layer is resized to your classes." })
    ]);
    ckpt.addEventListener("input", function () { R.checkpoint = ckpt.value; });
    function syncStart() { ckptField.hidden = startKind.value !== "checkpoint"; }
    startKind.addEventListener("change", function () { R.startKind = startKind.value; syncStart(); });

    var modes = el("div", { class: "train-criteria" });
    var gentleText = sounds
      ? "Uses half the processor threads at a lower priority and summarises one window at a time, so the computer stays cool and responsive. It takes longer."
      : "Uses half the processor threads at a lower priority and one image at a time, so the computer stays cool and responsive. It takes longer.";
    [["gentle", "Gentle", gentleText],
     ["full_speed", "Full speed", "Uses the whole computer. Fastest, and the computer will be busy and warm."]].forEach(function (m) {
      var radio = el("input", { type: "radio", name: "train-mode", value: m[0] });
      radio.checked = R.mode === m[0];
      radio.addEventListener("change", function () { if (radio.checked) { R.mode = m[0]; R.estimate = null; paintEstimate(); } });
      modes.appendChild(el("label", { class: "train-criterion" }, [radio,
        el("span", { class: "train-criterion-text" }, [el("span", { class: "form-label", text: m[1] }), el("span", { class: "form-hint", text: m[2] })])]));
    });

    var adv = el("details", { class: "train-drawer" });
    adv.appendChild(el("summary", { text: "Advanced settings" }));
    var advGrid = el("div", { class: "train-advanced" });
    var defaults = (sounds ? status.acoustic_defaults : status.vision_defaults) || {};
    TRAIN_ADVANCED[sounds ? "sounds" : "images"].forEach(function (a) {
      var input = el("input", { type: "number", class: "form-input" });
      input.setAttribute("min", String(a[3]));
      input.setAttribute("step", String(a[4]));
      input.value = R.overrides[a[0]] !== undefined ? R.overrides[a[0]] : defaults[a[0]];
      input.addEventListener("input", function () {
        if (input.value === "" || Number(input.value) === Number(defaults[a[0]])) { delete R.overrides[a[0]]; }
        else { R.overrides[a[0]] = Number(input.value); }
        R.estimate = null;
        paintEstimate();
      });
      advGrid.appendChild(el("label", { class: "form-field" }, [el("span", { class: "form-label", text: a[1] }), input,
        el("span", { class: "form-hint", text: a[2] })]));
    });
    adv.appendChild(advGrid);

    var estimateHost = el("div", { class: "kv-list" });
    var estimateBtn = el("button", { type: "button", class: "btn", text: "Estimate time and disk" });
    var msg = el("p", { class: "form-message" });

    function paintEstimate() {
      clear(estimateHost);
      var e = R.estimate;
      if (!e) {
        estimateHost.appendChild(trainNote(sounds
          ? "Press Estimate time and disk to measure how fast this computer summarises the windows and how much disk space the run will need."
          : "Press Estimate time and disk to measure how fast this computer trains the chosen size and how much disk space the run will need. It takes up to a minute."));
        return;
      }
      estimateHost.appendChild(modelKvRow("Estimated time, at least", trainFmtHours(e.estimate.hours)));
      if (e.note) { estimateHost.appendChild(trainNote(e.note)); }
      if (e.benchmark) {
        estimateHost.appendChild(trainNote(sounds
          ? "The measurement covers the base model summarising every window once, which is most of the work. Reading the clips and training the final layer add a little."
          : "The measurement covers the model's own calculation. Loading images, matching boxes and updating the weights add to it, so the real run takes longer. The Runs view shows the time left from the real speed once training starts."));
      }
      if (e.estimate.disk_gb !== null && e.estimate.disk_gb !== undefined) {
        estimateHost.appendChild(modelKvRow("Disk the run will use, about", e.estimate.disk_gb.toFixed(1) + " GB"));
      }
      if (e.benchmark && sounds) {
        estimateHost.appendChild(modelKvRow("Measured speed", e.benchmark.seconds_per_window.toFixed(3) + " seconds per window on the processor"));
      } else if (e.benchmark) {
        estimateHost.appendChild(modelKvRow("Measured speed", e.benchmark.seconds_per_train_image.toFixed(2) + " seconds per training image on " + e.benchmark.device));
      }
      (e.advice || []).forEach(function (a) { estimateHost.appendChild(trainNote(a.message)); });
    }

    function waitEstimate() {
      apiGet("/train/estimate").then(function (res) {
        if (!trainStillShown(block)) { return; }
        var job = res.job || {};
        if (job.status === "running") { window.setTimeout(waitEstimate, 1500); return; }
        estimateBtn.disabled = false;
        if (job.status === "error") { msg.textContent = job.error; return; }
        msg.textContent = "";
        R.estimate = job.result;
        paintEstimate();
      }).catch(function (e) { estimateBtn.disabled = false; msg.textContent = e.message; });
    }

    estimateBtn.addEventListener("click", function () {
      estimateBtn.disabled = true;
      msg.textContent = "Measuring.";
      var body = { dataset_id: R.datasetId, mode: R.mode, overrides: R.overrides };
      if (!sounds) { body.base = R.base; }
      apiSend("/train/estimate", "POST", body)
        .then(function (res) {
          if (res && res.job && res.job.status === "done") { estimateBtn.disabled = false; msg.textContent = ""; R.estimate = res.job.result; paintEstimate(); return; }
          waitEstimate();
        })
        .catch(function (e) { estimateBtn.disabled = false; msg.textContent = e.message; });
    });

    var capture = el("div");
    if ((hw.capture_running || []).length) {
      var cont = el("input", { type: "checkbox" });
      cont.checked = R.continueWhileCapturing;
      cont.addEventListener("change", function () { R.continueWhileCapturing = cont.checked; });
      capture.appendChild(trainNote("Capture is running on this computer. Training at the same time slows both, and capture may miss frames. You can pause capture in Detections or Audio while training, or continue anyway.", "form-message"));
      capture.appendChild(el("label", { class: "train-criterion" }, [cont,
        el("span", { class: "train-criterion-text" }, [el("span", { class: "form-label", text: "Continue anyway" })])]));
    }

    startBtn.addEventListener("click", function () {
      startBtn.disabled = true;
      msg.textContent = "Checking the safety limits and starting.";
      var body = { engine: trainEngine(), dataset_id: R.datasetId, mode: R.mode, name: R.name,
                   overrides: R.overrides, continue_while_capturing: R.continueWhileCapturing };
      if (!sounds) {
        body.base = R.base;
        body.start_from = R.startKind === "checkpoint" ? { kind: "checkpoint", path: R.checkpoint } : { kind: "pretrained" };
      }
      apiSend("/train/runs", "POST", body).then(function () {
        msg.textContent = "";
        startBtn.disabled = false;
        activateSubpanel("train-runs");
      }).catch(function (e) { startBtn.disabled = false; msg.textContent = e.message; });
    });

    var firstRow = [el("label", { class: "form-field" }, [el("span", { class: "form-label", text: "Dataset" }), dsSelect])];
    if (!sounds) {
      firstRow.push(el("label", { class: "form-field" }, [el("span", { class: "form-label", text: "Model size" }), baseSelect,
        el("span", { class: "form-hint", text: device === "cpu" ? "On the processor alone Nano or Small is recommended." : "Larger sizes are more accurate and slower." })]));
    }
    firstRow.push(el("label", { class: "form-field" }, [el("span", { class: "form-label", text: "Model name" }), nameInput, nameHint]));
    block.appendChild(el("div", { class: "train-controls" }, firstRow));
    if (sounds) {
      block.appendChild(engineHost);
    } else {
      block.appendChild(el("div", { class: "train-controls" }, [
        el("label", { class: "form-field" }, [el("span", { class: "form-label", text: "Start from" }), startKind]), ckptField
      ]));
    }
    block.appendChild(el("h4", { text: "Speed" }));
    block.appendChild(modes);
    block.appendChild(trainNote(sounds
      ? "Both modes summarise the same windows with the same base model and train the final layer with the same data, seed, epochs, batch and learning rate. Gentle only summarises fewer windows at a time, so its result should match Full speed's, at most to within rounding."
      : "Both modes train with the same data, seed, epochs, batch, image size, learning rates and model size. Gentle only divides each batch into smaller pieces, so its result should be close to Full speed's, though not identical bit for bit."));
    block.appendChild(adv);
    block.appendChild(el("h4", { text: "Licence" }));
    if (sounds) {
      block.appendChild(licenceHost);
    } else {
      block.appendChild(trainNote("The RF-DETR Nano, Small, Medium and Large weights are Apache-2.0, and a model fine-tuned from them is Apache-2.0 too. Whether your frames may be shared is your decision, and the model card records it."));
    }
    block.appendChild(estimateHost);
    block.appendChild(capture);
    block.appendChild(el("div", { class: "form-actions" }, [estimateBtn, startBtn]));
    block.appendChild(msg);
    host.appendChild(block);
    syncStart();
    paintSoundEngine();
    paintEstimate();
  }

  // ---- Runs ----------------------------------------------------------------

  var TRAIN_ACTIVE = ["queued", "preparing", "running"];

  function trainRunsView() {
    // What the person has open or pressed, kept across the refresh every few seconds.
    if (!state.trainRunsView) { state.trainRunsView = { open: {}, armed: {}, messages: {}, logs: {} }; }
    return state.trainRunsView;
  }

  function trainIsActive(run) { return TRAIN_ACTIVE.indexOf(run.status) >= 0; }

  function loadTrainRuns() {
    var host = region("train-runs");
    if (!host) { return; }
    if (!host.hasChildNodes()) { host.appendChild(el("p", { class: "empty-state", text: "Loading the training runs." })); }
    var view = trainRunsView();
    apiGet("/train/runs").then(function (res) {
      var runs = res.runs || [];
      runs.forEach(function (run, i) {
        if (view.open[run.id] === undefined) { view.open[run.id] = i === 0 && trainIsActive(run); }
      });
      // The details of every open run are read first, so the page is replaced in
      // one step and does not shrink and grow while it refreshes.
      return Promise.all(runs.map(function (run) {
        if (!view.open[run.id]) { return null; }
        return trainReadRunDetail(run).catch(function (e) { return { error: e.message }; });
      })).then(function (details) { return { runs: runs, details: details }; });
    }).then(function (got) {
      if (!host.isConnected) { return; }
      trainRememberLogScroll(host);
      var cards = got.runs.length ? got.runs.map(function (run, i) { return trainRunCard(run, got.details[i]); })
        : [el("p", { class: "empty-state", text: "No training run yet. Start one in the Train view." })];
      clear(host);
      cards.forEach(function (card) { host.appendChild(card); });
      trainRestoreLogScroll(host);
      var active = got.runs.some(trainIsActive);
      window.clearTimeout(state.trainRunsTimer);
      if (active) {
        state.trainRunsTimer = window.setTimeout(function () {
          var panel = $('.subpanel[data-subpanel="train-runs"]');
          if (state.activePanel === "train" && panel && !panel.hidden) { loadTrainRuns(); }
        }, TRAIN_POLL_MS);
      }
    }).catch(function (e) { setState(host, "empty-state", "Could not load the training runs: " + e.message); });
  }

  function trainRememberLogScroll(host) {
    var view = trainRunsView();
    Array.prototype.forEach.call(host.querySelectorAll(".train-log[data-run]"), function (log) {
      var atEnd = log.scrollHeight - log.scrollTop - log.clientHeight < 8;
      view.logs[log.getAttribute("data-run")] = atEnd ? null : log.scrollTop;
    });
  }

  function trainRestoreLogScroll(host) {
    var view = trainRunsView();
    Array.prototype.forEach.call(host.querySelectorAll(".train-log[data-run]"), function (log) {
      var kept = view.logs[log.getAttribute("data-run")];
      log.scrollTop = (kept === null || kept === undefined) ? log.scrollHeight : kept;
    });
  }

  function trainRunCard(run, detail) {
    var view = trainRunsView();
    var card = el("div", { class: "info-block train-run", "data-run": run.id });
    var label = TRAIN_STATUS_TEXT[run.status] || humanize(run.status);
    card.appendChild(el("h4", { text: run.planned_model_name + ", " + label }));
    var total = run.epochs_total || 0, done = run.epochs_done || 0;
    var bar = el("progress", { class: "train-progress", max: Math.max(1, total), value: Math.min(done, total) });
    bar.setAttribute("aria-label", "Epochs finished");
    card.appendChild(bar);
    card.appendChild(modelKvRow("Epochs", fmtNum(done) + " of " + fmtNum(total)));
    var live = run.live || {};
    var activeNow = ["preparing", "running"].indexOf(run.status) >= 0;
    if (activeNow && live.stage === "summarising" && live.batch_done && live.batches_total) {
      card.appendChild(modelKvRow("Now", "summarising the windows with the base model, step " + fmtNum(live.batch_done) +
        " of " + fmtNum(live.batches_total)));
    } else if (activeNow && live.stage === "exporting") {
      card.appendChild(modelKvRow("Now", "calibrating, scoring the test windows and writing the model file"));
    } else if (live.batch_done && live.batches_total && activeNow && live.current_epoch) {
      card.appendChild(modelKvRow("Now", "epoch " + fmtNum(live.current_epoch) + ", step " + fmtNum(live.batch_done) +
        " of " + fmtNum(live.batches_total)));
      if (live.seconds_per_step) {
        var left = (live.batches_total - live.batch_done) + Math.max(0, total - live.current_epoch) * live.batches_total;
        card.appendChild(modelKvRow("Time left, from the speed so far", trainFmtHours(left * live.seconds_per_step / 3600) +
          ", plus checking each epoch"));
      }
    }
    if (run.best_metric_value !== null && run.best_metric_value !== undefined) {
      var finished = ["completed", "cancelled", "failed"].indexOf(run.status) >= 0;
      var bestLabel = run.best_metric_name === "cmap" ? "Best validation cmAP, the mean of each species' average precision"
        : "Best validation mAP over IoU 0.50 to 0.95";
      card.appendChild(modelKvRow(bestLabel + (finished ? "" : " so far"), run.best_metric_value.toFixed(3)));
    }
    card.appendChild(modelKvRow(run.modality === "acoustic" ? "Mode and base model" : "Mode and size",
      (run.mode === "gentle" ? "Gentle" : "Full speed") + ", " + run.base_label));
    if (run.started_at) { card.appendChild(modelKvRow("Started", fmtTime(run.started_at))); }
    if (run.ended_at) { card.appendChild(modelKvRow("Ended", fmtTime(run.ended_at))); }
    if (run.stop_reason) { card.appendChild(trainNote(run.stop_reason, "form-message")); }
    var files = run.files || {};
    if (files.removed) {
      card.appendChild(modelKvRow("Files", "removed " + fmtTime(files.removed.removed_at) + ", " +
        fmtBytes(files.removed.freed_bytes) + " freed"));
    } else if (files.model) {
      card.appendChild(modelKvRow("Added as", files.model));
    } else if (files.bytes) {
      card.appendChild(modelKvRow("Files on disk", fmtBytes(files.bytes)));
    }
    var msg = el("p", { class: "form-message", text: view.messages[run.id + ":" + run.status] || "" });
    var actions = el("div", { class: "form-actions" });
    function say(text) { view.messages[run.id + ":" + run.status] = text; msg.textContent = text; }
    function act(action) {
      return apiSend("/train/runs/" + encodeURIComponent(run.id) + "/" + action, "POST")
        .then(function () { delete view.armed[run.id]; loadTrainRuns(); })
        .catch(function (e) { delete view.armed[run.id]; say(e.message); });
    }
    if (trainIsActive(run)) {
      var pause = el("button", { type: "button", class: "btn", text: "Pause" });
      if (/^Pausing/.test(view.messages[run.id + ":" + run.status] || "")) { pause.disabled = true; }
      pause.addEventListener("click", function () {
        pause.disabled = true;
        say(done > 0 ? "Pausing after the current step. Resume continues from the end of epoch " + fmtNum(done) + "."
          : "Pausing after the current step. No epoch has finished yet, so Resume starts the training from the beginning.");
        act("pause");
      });
      actions.appendChild(pause);
    }
    if (["paused", "interrupted"].indexOf(run.status) >= 0) {
      var resume = el("button", { type: "button", class: "btn btn-primary", text: "Resume" });
      resume.addEventListener("click", function () { resume.disabled = true; act("resume"); });
      actions.appendChild(resume);
    }
    if (run.status === "completed") {
      var see = el("button", { type: "button", class: "btn btn-primary", text: "See results" });
      see.addEventListener("click", function () {
        TRAIN_RESULTS.runId = run.id;
        activateSubpanel("train-results");
      });
      actions.appendChild(see);
    }
    if (["completed", "cancelled"].indexOf(run.status) < 0) {
      var cancel = el("button", { type: "button", class: "btn",
        text: view.armed[run.id] ? "Press again to cancel for good" : "Cancel" });
      cancel.addEventListener("click", function () {
        if (!view.armed[run.id]) { view.armed[run.id] = true; cancel.textContent = "Press again to cancel for good"; return; }
        cancel.disabled = true;
        act("cancel");
      });
      actions.appendChild(cancel);
    }
    if (files.removable) {
      var rmKey = run.id + ":remove";
      var remove = el("button", { type: "button", class: "btn",
        text: view.armed[rmKey] ? "Press again to remove " + fmtBytes(files.bytes) : "Remove its files" });
      remove.addEventListener("click", function () {
        if (!view.armed[rmKey]) {
          view.armed[rmKey] = true;
          remove.textContent = "Press again to remove " + fmtBytes(files.bytes);
          say("This deletes the checkpoints and the model file of this run for good. The record, the log, the figures" +
            " by epoch and any test scores are kept. It cannot be added as a model afterwards.");
          return;
        }
        remove.disabled = true;
        apiSend("/train/runs/" + encodeURIComponent(run.id) + "/remove-files", "POST")
          .then(function (r) {
            delete view.armed[rmKey];
            say("Removed. " + fmtBytes((r.removed || {}).freed_bytes || 0) + " freed.");
            loadTrainRuns();
          })
          .catch(function (e) { delete view.armed[rmKey]; remove.disabled = false; say(e.message); });
      });
      actions.appendChild(remove);
    }
    card.appendChild(actions);
    card.appendChild(msg);
    var details = el("details", { class: "train-drawer" });
    details.open = !!view.open[run.id];
    details.appendChild(el("summary", { text: "Progress by epoch and the log" }));
    var body = el("div");
    details.appendChild(body);
    if (detail) { trainPaintRunDetail(run, body, detail); }
    details.addEventListener("toggle", function () {
      view.open[run.id] = details.open;
      if (details.open && !body.hasChildNodes()) {
        body.appendChild(trainNote("Reading the run."));
        trainReadRunDetail(run).then(function (d) { clear(body); trainPaintRunDetail(run, body, d); trainRestoreLogScroll(body); })
          .catch(function (e) { setState(body, "card-note", "Could not read the run: " + e.message); });
      }
    });
    card.appendChild(details);
    return card;
  }

  function trainReadRunDetail(run) {
    return Promise.all([apiGet("/train/runs/" + encodeURIComponent(run.id)),
                        apiGet("/train/runs/" + encodeURIComponent(run.id) + "/log")])
      .then(function (res) { return { progress: res[0].progress || [], log: res[1].text || "" }; });
  }

  function trainPaintRunDetail(run, body, detail) {
    if (detail.error) { body.appendChild(trainNote("Could not read the run: " + detail.error, "card-note")); return; }
    var rows = detail.progress || [];
    if (rows.length) {
      var sound = run.modality === "acoustic";
      var table = el("table", { class: "trust-table train-table" });
      var heads = sound ? ["Epoch", "Training loss", "Validation loss", "Validation cmAP"]
        : ["Epoch", "Training loss", "mAP at IoU 0.50", "mAP 0.50 to 0.95"];
      table.appendChild(el("thead", {}, [el("tr", {}, heads.map(function (h) { return el("th", { class: "num", text: h }); }))]));
      var tb = el("tbody");
      rows.forEach(function (p) {
        function cell(v) { return el("td", { class: "num", text: v === undefined || v === null ? "" : Number(v).toFixed(4) }); }
        var cells = sound ? [cell(p.train_loss), cell(p.val_loss), cell(p.val_cmap)]
          : [cell(p.train_loss), cell(p.ema_map50 !== undefined ? p.ema_map50 : p.map50),
             cell(p.ema_map50_95 !== undefined ? p.ema_map50_95 : p.map50_95)];
        tb.appendChild(el("tr", {}, [el("td", { class: "num", text: String(p.epoch) })].concat(cells)));
      });
      table.appendChild(tb);
      body.appendChild(table);
      var noVal = rows.every(function (p) {
        return sound ? (p.val_loss == null && p.val_cmap == null)
          : ((p.ema_map50 == null && p.map50 == null) && (p.ema_map50_95 == null && p.map50_95 == null));
      });
      if (noVal) {
        body.appendChild(trainNote("The validation columns are empty because the dataset held no validation " +
          (sound ? "windows" : "images") + ", so this run had no early stopping and no score on held-out events."));
      }
    } else {
      body.appendChild(trainNote("No epoch has finished yet."));
    }
    body.appendChild(el("pre", { class: "train-log", "data-run": run.id, text: (detail.log || "").slice(-20000) }));
  }

  // ----------------------------------------------------------------------
  // 8d. Results: a finished run scored on its test set, beside the model in use
  //
  // Every chart is drawn once here as SVG from the series the server prepared,
  // coloured from the theme's colour-blind-safe series tokens. The same drawing
  // is turned into the PNG saved in the run folder, so the picture in the folder
  // is the picture on the screen. The app prints numbers and differences and
  // never ranks one model above the other.
  // ----------------------------------------------------------------------

  var TRAIN_SERIES_COLOURS = 8;
  var TRAIN_CHART_W = 640;
  var TRAIN_CHART_H = 360;
  var TRAIN_RESULTS = { runId: null, poll: null };

  function trainSeriesColour(index) {
    return "var(--series-" + ((Math.max(0, index) % TRAIN_SERIES_COLOURS) + 1) + ")";
  }

  function trainFmt(v, digits) {
    if (v === null || v === undefined || typeof v !== "number" || !isFinite(v)) { return "-"; }
    return v.toFixed(digits === undefined ? 3 : digits);
  }

  function trainSigned(v) {
    if (v === null || v === undefined || !isFinite(v)) { return "-"; }
    return (v > 0 ? "+" : "") + v.toFixed(3);
  }

  function trainNiceRange(lo, hi) {
    if (lo === null || hi === null || !isFinite(lo) || !isFinite(hi)) { return [0, 1]; }
    if (lo === hi) { return [lo - 0.5, hi + 0.5]; }
    var pad = (hi - lo) * 0.05;
    return [lo - pad, hi + pad];
  }

  // Round tick positions inside the range, about count of them, on a step of 1, 2,
  // 2.5 or 5 times a power of ten, so an axis reads 0.50, 0.60 rather than 0.59.
  function trainTicks(lo, hi, count, minStep) {
    var span = hi - lo;
    if (!(span > 0)) { return [lo]; }
    var raw = Math.max(span / Math.max(1, count), minStep || 0);
    var power = Math.pow(10, Math.floor(Math.log(raw) / Math.LN10));
    var step = [1, 2, 2.5, 5, 10].map(function (m) { return m * power; }).filter(function (v) { return v >= raw; })[0] || 10 * power;
    var out = [];
    for (var v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) { out.push(Math.round(v / step) * step); }
    return out;
  }

  function trainTickDigits(lo, hi) {
    var span = Math.abs(hi - lo);
    return span >= 5 ? 0 : span >= 0.5 ? (span >= 2 ? 1 : 2) : 3;
  }

  function trainSvgText(x, y, text, attrs) {
    var t = svgEl("text", Object.assign({ x: x, y: y, style: "fill: var(--text-2); font-size: 11px;" }, attrs || {}));
    t.textContent = text;
    return t;
  }

  function trainShort(text, max) {
    text = String(text || "");
    return text.length > max ? text.slice(0, max - 1) + "…" : text;
  }

  // A line chart of one or more series, with an optional set of markers.
  function trainLineSvg(chart, visible) {
    var W = TRAIN_CHART_W, H = TRAIN_CHART_H, L = 56, R = 16, T = 16, B = 44;
    var svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H, width: "100%", role: "img",
      "aria-label": chart.title, class: "train-chart-svg" });
    svg.appendChild(svgEl("rect", { x: 0, y: 0, width: W, height: H, style: "fill: var(--surface);" }));
    var xs = [], ys = [];
    chart.series.forEach(function (s) {
      s.points.forEach(function (p) {
        if (p[0] !== null && isFinite(p[0])) { xs.push(p[0]); }
        if (p[1] !== null && isFinite(p[1])) { ys.push(p[1]); }
      });
    });
    var xr = (chart.x.min !== null && chart.x.max !== null && chart.x.max > chart.x.min) ? [chart.x.min, chart.x.max]
      : trainNiceRange(Math.min.apply(null, xs.length ? xs : [0]), Math.max.apply(null, xs.length ? xs : [1]));
    var yr = (chart.y.min !== null && chart.y.max !== null) ? [chart.y.min, chart.y.max]
      : trainNiceRange(Math.min.apply(null, ys.length ? ys : [0]), Math.max.apply(null, ys.length ? ys : [1]));
    function px(x) { return L + (x - xr[0]) / (xr[1] - xr[0]) * (W - L - R); }
    function py(y) { return H - B - (y - yr[0]) / (yr[1] - yr[0]) * (H - T - B); }
    trainTicks(yr[0], yr[1], 5).forEach(function (v) {
      svg.appendChild(svgEl("line", { x1: L, x2: W - R, y1: py(v), y2: py(v), style: "stroke: var(--border); stroke-width: 1;" }));
      svg.appendChild(trainSvgText(L - 6, py(v) + 4, trainFmt(v, trainTickDigits(yr[0], yr[1])), { "text-anchor": "end" }));
    });
    // Whole-number data, such as epochs, gets whole-number ticks.
    var whole = xs.length > 0 && xs.every(function (x) { return Math.round(x) === x; }) && (xr[1] - xr[0]) >= 1;
    trainTicks(xr[0], xr[1], 5, whole ? 1 : 0).forEach(function (v) {
      svg.appendChild(trainSvgText(px(v), H - B + 16, trainFmt(v, whole ? 0 : trainTickDigits(xr[0], xr[1])), { "text-anchor": "middle" }));
    });
    svg.appendChild(trainSvgText(L + (W - L - R) / 2, H - 8, chart.x.label, { "text-anchor": "middle" }));
    svg.appendChild(trainSvgText(14, T + (H - T - B) / 2, chart.y.label,
      { "text-anchor": "middle", transform: "rotate(-90 14 " + (T + (H - T - B) / 2) + ")" }));
    chart.series.forEach(function (s) {
      if (!visible[s.key]) { return; }
      var d = "";
      var started = false;
      s.points.forEach(function (p) {
        if (p[0] === null || p[1] === null || !isFinite(p[0]) || !isFinite(p[1])) { started = false; return; }
        d += (started ? "L" : "M") + px(p[0]).toFixed(1) + " " + py(Math.max(yr[0], Math.min(yr[1], p[1]))).toFixed(1) + " ";
        started = true;
      });
      if (!d) { return; }
      var style = "fill: none; stroke: " + trainSeriesColour(s.index) + "; stroke-width: " + (s.role === "macro" ? 2.5 : 1.6) + ";";
      if (s.dashed) { style += " stroke-dasharray: 6 4;"; }
      svg.appendChild(svgEl("path", { d: d, style: style }));
      if (s.points.length <= 40) {
        s.points.forEach(function (p) {
          if (p[0] === null || p[1] === null) { return; }
          svg.appendChild(svgEl("circle", { cx: px(p[0]), cy: py(p[1]), r: 2.5, style: "fill: " + trainSeriesColour(s.index) + ";" }));
        });
      }
    });
    (chart.markers || []).forEach(function (m) {
      if (m.x === null || m.y === null) { return; }
      svg.appendChild(svgEl("circle", { cx: px(m.x), cy: py(m.y), r: 5, style: "fill: none; stroke: var(--text); stroke-width: 2;" }));
      svg.appendChild(trainSvgText(px(m.x) + 8, py(m.y) - 8, m.label + " " + trainFmt(m.y) + " at " + trainFmt(m.x, 2),
        { style: "fill: var(--text); font-size: 11px;" }));
    });
    return svg;
  }

  // Grouped bars, one group per class.
  function trainBarSvg(chart, visible) {
    var cats = chart.categories || [];
    var W = TRAIN_CHART_W, L = 56, R = 16, T = 16, B = 110;
    var H = TRAIN_CHART_H;
    var svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H, width: "100%", role: "img",
      "aria-label": chart.title, class: "train-chart-svg" });
    svg.appendChild(svgEl("rect", { x: 0, y: 0, width: W, height: H, style: "fill: var(--surface);" }));
    function py(y) { return H - B - y * (H - T - B); }
    trainTicks(0, 1, 5).forEach(function (v) {
      svg.appendChild(svgEl("line", { x1: L, x2: W - R, y1: py(v), y2: py(v), style: "stroke: var(--border); stroke-width: 1;" }));
      svg.appendChild(trainSvgText(L - 6, py(v) + 4, trainFmt(v, 1), { "text-anchor": "end" }));
    });
    var shown = chart.series.filter(function (s) { return visible[s.key]; });
    var group = (W - L - R) / Math.max(1, cats.length);
    var bar = Math.max(2, Math.min(28, (group - 6) / Math.max(1, shown.length)));
    cats.forEach(function (cat, i) {
      var x0 = L + i * group + (group - bar * shown.length) / 2;
      shown.forEach(function (s, j) {
        var v = s.values[i];
        if (v === null || v === undefined || v === 0) {
          svg.appendChild(trainSvgText(x0 + j * bar + bar / 2, py(0) - 4, v === 0 ? "0" : "n/a",
            { "text-anchor": "middle", style: "fill: var(--text-2); font-size: 9px;" }));
          return;
        }
        svg.appendChild(svgEl("rect", { x: x0 + j * bar, y: py(v), width: bar - 1, height: py(0) - py(v),
          style: "fill: " + trainSeriesColour(s.index) + ";" }));
      });
      var lx = L + i * group + group / 2;
      svg.appendChild(trainSvgText(lx, py(0) + 12, trainShort(cat, 22),
        { "text-anchor": "end", transform: "rotate(-40 " + lx + " " + (py(0) + 12) + ")" }));
    });
    svg.appendChild(trainSvgText(14, T + (H - T - B) / 2, chart.y.label,
      { "text-anchor": "middle", transform: "rotate(-90 14 " + (T + (H - T - B) / 2) + ")" }));
    return svg;
  }

  // A confusion matrix: each cell shaded by its share of the row, with the count.
  function trainMatrixSvg(chart) {
    var labels = chart.row_labels || [];
    var n = labels.length;
    var cell = Math.max(18, Math.min(48, Math.floor(420 / Math.max(1, n))));
    var L = 150, T = 16, B = 120;
    var W = L + n * cell + 16, H = T + n * cell + B;
    var svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H, width: "100%", role: "img",
      "aria-label": chart.title, class: "train-chart-svg" });
    svg.appendChild(svgEl("rect", { x: 0, y: 0, width: W, height: H, style: "fill: var(--surface);" }));
    for (var i = 0; i < n; i++) {
      for (var j = 0; j < n; j++) {
        var f = (chart.row_fractions[i] || [])[j];
        var count = (chart.values[i] || [])[j];
        svg.appendChild(svgEl("rect", { x: L + j * cell, y: T + i * cell, width: cell - 1, height: cell - 1,
          style: "fill: var(--series-1); fill-opacity: " + (f === null || f === undefined ? 0.04 : (0.06 + 0.94 * f)).toFixed(3) + "; stroke: var(--border);" }));
        if (count) {
          svg.appendChild(trainSvgText(L + j * cell + cell / 2, T + i * cell + cell / 2 + 4, String(count),
            { "text-anchor": "middle", style: "fill: " + (f !== null && f > 0.55 ? "var(--surface)" : "var(--text)") + "; font-size: " + (cell < 26 ? 9 : 11) + "px;" }));
        }
      }
      svg.appendChild(trainSvgText(L - 6, T + i * cell + cell / 2 + 4, trainShort(labels[i], 22), { "text-anchor": "end" }));
      var lx = L + i * cell + cell / 2, ly = T + n * cell + 10;
      svg.appendChild(trainSvgText(lx, ly, trainShort(labels[i], 22), { "text-anchor": "end", transform: "rotate(-50 " + lx + " " + ly + ")" }));
    }
    svg.appendChild(trainSvgText(8, 12, chart.row_title + " (rows)", { style: "fill: var(--text-2); font-size: 10px;" }));
    svg.appendChild(trainSvgText(W - 8, H - 6, chart.col_title + " (columns)", { "text-anchor": "end", style: "fill: var(--text-2); font-size: 10px;" }));
    return svg;
  }

  // The drawing with every theme variable replaced by its value, ready to be a file.
  function trainResolvedSvg(svg) {
    var styles = getComputedStyle(document.documentElement);
    var clone = svg.cloneNode(true);
    var all = [clone].concat(Array.prototype.slice.call(clone.querySelectorAll("*")));
    all.forEach(function (node) {
      var style = node.getAttribute("style");
      if (style && style.indexOf("var(") >= 0) {
        node.setAttribute("style", style.replace(/var\((--[a-z0-9-]+)\)/g, function (m, name) {
          return (styles.getPropertyValue(name) || "").trim() || "#888888";
        }));
      }
    });
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    clone.setAttribute("font-family", "system-ui, -apple-system, Segoe UI, Roboto, sans-serif");
    var box = svg.viewBox.baseVal;
    clone.setAttribute("width", String(box.width));
    clone.setAttribute("height", String(box.height));
    return clone;
  }

  function trainSvgToPng(svg, scale) {
    return new Promise(function (resolve, reject) {
      var clone = trainResolvedSvg(svg);
      var text = new XMLSerializer().serializeToString(clone);
      var img = new Image();
      img.onload = function () {
        var canvas = document.createElement("canvas");
        canvas.width = Math.round(Number(clone.getAttribute("width")) * scale);
        canvas.height = Math.round(Number(clone.getAttribute("height")) * scale);
        var ctx = canvas.getContext("2d");
        ctx.scale(scale, scale);
        ctx.drawImage(img, 0, 0);
        resolve(canvas.toDataURL("image/png"));
      };
      img.onerror = function () { reject(new Error("the chart could not be turned into a picture")); };
      img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(text);
    });
  }

  function trainDownload(name, href) {
    var a = el("a", { href: href, download: name });
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  function trainCsvCell(v) {
    if (v === null || v === undefined) { return ""; }
    var s = String(v);
    return /[",\n\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
  }

  function trainChartCsv(chart) {
    var lines = [chart.csv.columns.map(trainCsvCell).join(",")];
    chart.csv.rows.forEach(function (r) { lines.push(r.map(trainCsvCell).join(",")); });
    return lines.join("\r\n") + "\r\n";
  }

  // One chart with its title, help line, series toggles and the two save buttons.
  function trainChartFigure(chart, registry) {
    var fig = el("figure", { class: "train-chart", "data-chart": chart.id });
    fig.appendChild(el("figcaption", {}, [el("strong", { text: chart.title }), el("span", { class: "form-hint", text: " " + (chart.help || "") })]));
    var visible = {};
    (chart.series || []).forEach(function (s) { visible[s.key] = s.default_visible !== false; });
    var holder = el("div", { class: "train-chart-holder" });
    function draw() {
      clear(holder);
      var svg = chart.kind === "line" ? trainLineSvg(chart, visible)
        : chart.kind === "bar" ? trainBarSvg(chart, visible) : trainMatrixSvg(chart);
      holder.appendChild(svg);
      registry[chart.id] = svg;
    }
    draw();
    fig.appendChild(holder);
    if (chart.kind !== "matrix" && (chart.series || []).length) {
      var legend = el("div", { class: "train-legend" });
      chart.series.forEach(function (s) {
        var id = "lg-" + chart.id + "-" + s.key;
        var box = el("input", { type: "checkbox", id: id });
        box.checked = visible[s.key];
        box.addEventListener("change", function () { visible[s.key] = box.checked; draw(); });
        legend.appendChild(el("label", { for: id, class: "train-legend-item" }, [
          box, el("span", { class: "train-swatch" + (s.dashed ? " dashed" : ""), style: "background: " + trainSeriesColour(s.index) + ";" }),
          el("span", { text: s.label })
        ]));
      });
      fig.appendChild(legend);
    }
    if (chart.note) { fig.appendChild(el("p", { class: "form-hint", text: chart.note })); }
    var actions = el("div", { class: "form-actions" });
    var png = el("button", { type: "button", class: "btn btn-small", text: "Save PNG" });
    png.addEventListener("click", function () {
      trainSvgToPng(registry[chart.id], 2).then(function (url) { trainDownload(chart.id + ".png", url); })
        .catch(function (e) { window.alert(e.message); });
    });
    var csv = el("button", { type: "button", class: "btn btn-small", text: "Save CSV" });
    csv.addEventListener("click", function () {
      var url = URL.createObjectURL(new Blob([trainChartCsv(chart)], { type: "text/csv" }));
      trainDownload(chart.id + ".csv", url);
      setTimeout(function () { URL.revokeObjectURL(url); }, 2000);
    });
    actions.appendChild(png);
    actions.appendChild(csv);
    fig.appendChild(actions);
    return fig;
  }

  function trainSaveCharts(runId, registry, status) {
    var ids = Object.keys(registry);
    status.textContent = "Saving " + fmtNum(ids.length) + " charts to the run folder.";
    return Promise.all(ids.map(function (id) {
      return trainSvgToPng(registry[id], 2).then(function (url) { return { id: id, png: url.split(",")[1] }; });
    })).then(function (charts) {
      return apiSend("/train/runs/" + encodeURIComponent(runId) + "/charts", "POST", { charts: charts });
    }).then(function (res) {
      status.textContent = "Saved " + fmtNum(res.saved.length) + " charts to " + res.folder + ".";
    }).catch(function (e) { status.textContent = "Could not save the charts: " + e.message; });
  }

  function trainComparisonTable(rows, title) {
    var t = el("table", { class: "trust-table train-table train-compare" });
    t.appendChild(el("caption", { text: title }));
    t.appendChild(el("thead", {}, [el("tr", {}, [
      el("th", { text: "Figure" }), el("th", { class: "num", text: "Trained model" }),
      el("th", { class: "num", text: "Model in use" }), el("th", { class: "num", text: "Difference" })
    ])]));
    var b = el("tbody");
    rows.forEach(function (r) {
      b.appendChild(el("tr", {}, [
        el("td", { title: r.help || "", text: r.label }), el("td", { class: "num", text: trainFmt(r.challenger) }),
        el("td", { class: "num", text: trainFmt(r.current) }), el("td", { class: "num", text: trainSigned(r.difference) })
      ]));
    });
    t.appendChild(b);
    return t;
  }

  function trainRenderComparison(host, res) {
    var c = res.comparison;
    if (!c) { return; }
    host.appendChild(el("h4", { text: "Trained model and the model in use" }));
    var ev = res.evaluation || {};
    if (ev.current_model) {
      host.appendChild(modelKvRow("Model in use", ev.current_model.label + (ev.current_model.version ? ", " + ev.current_model.version : "")));
    }
    host.appendChild(el("p", { class: "form-hint", text: c.note || "" }));
    host.appendChild(trainComparisonTable(c.rows || [], "Every class in the test set"));
    if (c.unknown_note) { host.appendChild(el("p", { class: "form-hint", text: c.unknown_note })); }
    if ((c.not_in_current || []).length) {
      host.appendChild(el("p", {}, [badge("Not in the model in use", "warn"),
        el("span", { text: " " + c.not_in_current.join(", ") })]));
    }
    if (c.shared_rows) {
      host.appendChild(trainComparisonTable(c.shared_rows, "Only the classes both models know: " + (c.shared_classes || []).join(", ")));
    } else if (ev.current_model) {
      host.appendChild(el("p", { class: "form-hint", text: "The two models share no class, so there is no like-for-like comparison." }));
    }
    var notes = [];
    if (c.current_boxes_outside_dataset) { notes.push(fmtNum(c.current_boxes_outside_dataset) + " boxes from the model in use named species outside this dataset and were not scored."); }
    if (c.challenger_boxes_beyond_dataset) { notes.push(fmtNum(c.challenger_boxes_beyond_dataset) + " boxes from the trained model fell outside its classes and were not scored."); }
    var origin = (c.box_origin || ev.box_origin || {});
    if (origin.note) { notes.push(origin.note); }
    if (ev.scored_with) { notes.push(ev.scored_with); }
    if (notes.length) {
      var ul = el("ul", { class: "train-notes" });
      notes.forEach(function (n) { ul.appendChild(el("li", { text: n })); });
      host.appendChild(ul);
    }
  }

  function trainRenderTable(host, table, title) {
    if (!table || !(table.rows || []).length) { return; }
    host.appendChild(el("h4", { text: title }));
    var t = el("table", { class: "trust-table train-table" });
    t.appendChild(el("thead", {}, [el("tr", {}, table.columns.map(function (c, i) {
      return el("th", { class: i ? "num" : "", title: c.help || "", text: c.label });
    }))]));
    var b = el("tbody");
    table.rows.forEach(function (r) {
      b.appendChild(el("tr", { class: r.tested === false ? "muted-row" : "" }, table.columns.map(function (c, i) {
        var v = r[c.key];
        return el("td", { class: i ? "num" : "", text: i ? (typeof v === "number" && c.key.indexOf("n_") !== 0 ? trainFmt(v) : (v === null || v === undefined ? "-" : String(v))) : String(v) });
      })));
    });
    t.appendChild(b);
    host.appendChild(t);
  }

  function trainRenderCalibration(host, cal) {
    if (!cal || !(cal.rows || []).length) { return; }
    host.appendChild(el("h4", { text: "Calibrated thresholds" }));
    host.appendChild(el("p", { class: "form-hint", text: cal.note }));
    var t = el("table", { class: "trust-table train-table" });
    t.appendChild(el("thead", {}, [el("tr", {}, [el("th", { text: "Class" }), el("th", { text: "State" }),
      el("th", { class: "num", text: "Target probability" }), el("th", { class: "num", text: "Score threshold" })])]));
    var b = el("tbody");
    cal.rows.forEach(function (r) {
      b.appendChild(el("tr", {}, [el("td", { text: r.class_name }), el("td", { text: r.status_text }),
        el("td", { class: "num", text: trainFmt(r.target_probability, 2) }), el("td", { class: "num", text: trainFmt(r.threshold) })]));
    });
    t.appendChild(b);
    host.appendChild(t);
  }

  function trainRenderExamples(host, runId, examples) {
    if (!examples) { return; }
    var kinds = [["correct", "Found correctly"], ["false_alarm", "False alarm"], ["missed", "Missed"]];
    if (!kinds.some(function (k) { return (examples[k[0]] || []).length; })) { return; }
    host.appendChild(el("h4", { text: "Example test images" }));
    host.appendChild(el("p", { class: "form-hint", text: "Solid boxes are the labelled truth. Dashed boxes are the trained model's predictions at the reporting confidence." }));
    kinds.forEach(function (k) {
      var list = examples[k[0]] || [];
      if (!list.length) { return; }
      host.appendChild(el("h5", { text: k[1] }));
      var grid = el("div", { class: "train-examples" });
      list.forEach(function (x) {
        var src = API + "/train/runs/" + encodeURIComponent(runId) + "/example?file=" + encodeURIComponent(x.file);
        var fig = el("figure", { class: "train-example" });
        var img = el("img", { src: src, alt: "Test image " + x.file, loading: "lazy" });
        var overlay = svgEl("svg", { class: "train-example-boxes", preserveAspectRatio: "none" });
        img.addEventListener("load", function () {
          overlay.setAttribute("viewBox", "0 0 " + img.naturalWidth + " " + img.naturalHeight);
          function rect(b, dashed) {
            return svgEl("rect", { x: b[0], y: b[1], width: Math.max(1, b[2] - b[0]), height: Math.max(1, b[3] - b[1]),
              "vector-effect": "non-scaling-stroke",
              style: "fill: none; stroke: " + (dashed ? "var(--series-2)" : "var(--series-1)") + "; stroke-width: 2;" + (dashed ? " stroke-dasharray: 5 3;" : "") });
          }
          x.truth.forEach(function (b) { overlay.appendChild(rect(b.xyxy, false)); });
          x.predicted.forEach(function (b) { overlay.appendChild(rect(b.xyxy, true)); });
        });
        fig.appendChild(el("div", { class: "train-example-frame" }, [img, overlay]));
        var cap = x.truth.map(function (b) { return b.class; }).join(", ") || "no labelled box";
        var pred = x.predicted.map(function (b) { return b.class + " " + trainFmt(b.score, 2); }).join(", ") || "nothing";
        fig.appendChild(el("figcaption", { class: "form-hint", text: "Truth: " + cap + ". Predicted: " + pred + "." }));
        grid.appendChild(fig);
      });
      host.appendChild(grid);
    });
  }

  function trainScoreControls(host, res, onStart) {
    var block = el("div", { class: "train-score" });
    var select = el("select", { class: "form-input", "aria-label": "Model in use to compare with" });
    select.appendChild(el("option", { value: "", text: "Nothing, score the trained model alone" }));
    (res.candidates || []).forEach(function (c) {
      var opt = el("option", { value: c.id, text: c.label + (c.version ? ", " + c.version : "") + (c.exists ? "" : ", file missing") });
      if (!c.exists) { opt.disabled = true; }
      select.appendChild(opt);
    });
    var firstReady = (res.candidates || []).filter(function (c) { return c.exists; })[0];
    if (firstReady) { select.value = firstReady.id; }
    var btn = el("button", { type: "button", class: "btn btn-primary", text: res.evaluated ? "Score again" : "Score on the test set" });
    var msg = el("p", { class: "form-message", role: "status" });
    btn.addEventListener("click", function () {
      btn.disabled = true;
      msg.textContent = "Starting.";
      apiSend("/train/runs/" + encodeURIComponent(res.run.id) + "/evaluate", "POST", { current_id: select.value || null })
        .then(function () { onStart(); })
        .catch(function (e) { msg.textContent = e.message; btn.disabled = false; });
    });
    block.appendChild(el("label", { class: "form-label", text: "Compare with" }));
    block.appendChild(select);
    block.appendChild(el("div", { class: "form-actions" }, [btn]));
    block.appendChild(msg);
    host.appendChild(block);
    return { button: btn, message: msg };
  }

  function trainRenderResults(host, res) {
    clear(host);
    var run = res.run;
    host.appendChild(el("h4", { text: run.planned_model_name }));
    var ds = res.dataset || {};
    host.appendChild(modelKvRow("Dataset", ds.dataset_id || "-", "mono"));
    host.appendChild(modelKvRow("Events divided", ds.split_mode === "event" ? "by event" : ds.split_mode === "station" ? "by station" : ds.split_mode ? "by time" : "-"));
    if ((ds.untested_classes || []).length) {
      host.appendChild(modelKvRow("Untested classes", ds.untested_classes.map(function (k) {
        return (ds.class_names || {})[k] || k;
      }).join(", ")));
    }
    if (ds.test_examples === 0) {
      host.appendChild(el("p", { class: "empty-state", text: "The dataset of this run holds no test " +
        (run.modality === "acoustic" ? "windows" : "images") + ", so it cannot be scored and has no results. " +
        "A species needs at least three expert-confirmed events before one can be held out for test. " +
        "Confirm more events, build the dataset again and train a new run." }));
      var curvesOnly = el("div", { class: "train-charts" });
      var reg = {};
      (res.curves || []).forEach(function (chart) { curvesOnly.appendChild(trainChartFigure(chart, reg)); });
      host.appendChild(curvesOnly);
      return;
    }
    var job = res.job || {};
    var mine = job.run_id === run.id;
    var running = job.status === "running" && mine;
    var elsewhere = job.status === "running" && !mine;
    if (res.files_removed) {
      host.appendChild(trainNote("This run's files were removed " + fmtTime(res.files_removed.removed_at) +
        ", so its model can no longer be scored. " + (res.evaluated ? "The scores saved before are shown."
        : "It was never scored, so only its figures by epoch are kept."), "form-message"));
      if (!res.evaluated) {
        var kept = el("div", { class: "train-charts" });
        var keptReg = {};
        (res.curves || []).forEach(function (chart) { kept.appendChild(trainChartFigure(chart, keptReg)); });
        host.appendChild(kept);
        return;
      }
    }
    var controls = res.files_removed ? { button: el("button"), message: el("p") }
      : trainScoreControls(host, res, function () { loadTrainResults(); });
    if (running) {
      controls.button.disabled = true;
      controls.message.textContent = job.message || "Scoring.";
    } else if (elsewhere) {
      controls.button.disabled = true;
      controls.message.textContent = "Another run is being scored. This one can be scored when it finishes.";
    } else if (job.status === "error" && mine) {
      controls.message.textContent = "The last scoring stopped: " + job.error;
    }
    var registry = {};
    var charts = el("div", { class: "train-charts" });
    if (!res.evaluated) {
      host.appendChild(el("p", { class: "empty-state", text: running ? "Scoring the models on the test set. This page updates by itself."
        : "This run has not been scored on its test set yet. Choose what to compare it with, then press Score on the test set." }));
      (res.curves || []).forEach(function (chart) { charts.appendChild(trainChartFigure(chart, registry)); });
      host.appendChild(charts);
      return;
    }
    var bundle = res.results;
    var ev = res.evaluation || {};
    if (ev.note) { host.appendChild(trainNote(ev.note, "form-message")); }
    if (bundle) {
      host.appendChild(el("p", { class: "form-hint", text: bundle.honesty_line }));
      host.appendChild(metricRow(bundle.cards.map(function (c) {
        var card = metricCard(c.label, trainFmt(c.value));
        card.setAttribute("title", c.help);
        return card;
      })));
    }
    trainRenderComparison(host, res);
    var saveStatus = el("p", { class: "form-hint", role: "status" });
    var saveBtn = el("button", { type: "button", class: "btn", text: "Save charts to the run folder" });
    saveBtn.addEventListener("click", function () { trainSaveCharts(run.id, registry, saveStatus); });
    host.appendChild(el("h4", { text: "Charts" }));
    host.appendChild(el("div", { class: "form-actions" }, [saveBtn]));
    host.appendChild(saveStatus);
    (res.curves || []).concat(bundle ? bundle.charts : []).forEach(function (chart) {
      charts.appendChild(trainChartFigure(chart, registry));
    });
    host.appendChild(charts);
    if (bundle) {
      trainRenderTable(host, bundle.class_table, "Figures for each class");
      trainRenderCalibration(host, bundle.calibration);
    }
    trainRenderExamples(host, run.id, res.examples);
    if (!(res.charts_saved || []).length && Object.keys(registry).length) {
      trainSaveCharts(run.id, registry, saveStatus);
    }
  }

  function loadTrainResults() {
    var host = region("train-results");
    if (!host) { return; }
    if (TRAIN_RESULTS.poll) { clearTimeout(TRAIN_RESULTS.poll); TRAIN_RESULTS.poll = null; }
    if (!host.hasChildNodes()) { host.appendChild(el("p", { class: "empty-state", text: "Loading the results." })); }
    apiGet("/train/runs").then(function (data) {
      var done = (data.runs || []).filter(function (r) { return r.status === "completed"; });
      if (!done.length) {
        clear(host);
        host.appendChild(el("p", { class: "empty-state", text: "No run has finished yet. Results appear here when one does." }));
        return null;
      }
      if (!done.some(function (r) { return r.id === TRAIN_RESULTS.runId; })) { TRAIN_RESULTS.runId = done[0].id; }
      return apiGet("/train/runs/" + encodeURIComponent(TRAIN_RESULTS.runId) + "/results").then(function (res) {
        if (!trainStillShown(host)) { return; }
        var picker = el("select", { class: "form-input", "aria-label": "Finished run" });
        done.forEach(function (r) {
          picker.appendChild(el("option", { value: r.id, text: r.planned_model_name + ", " + (r.ended_at ? fmtTime(r.ended_at) : r.run_name) }));
        });
        picker.value = TRAIN_RESULTS.runId;
        picker.addEventListener("change", function () { TRAIN_RESULTS.runId = picker.value; clear(host); loadTrainResults(); });
        var body = el("div", { class: "train-results" });
        trainRenderResults(body, res);
        clear(host);
        host.appendChild(el("label", { class: "form-label", text: "Finished run" }));
        host.appendChild(picker);
        host.appendChild(body);
        if ((res.job || {}).status === "running" && (res.job || {}).run_id === res.run.id) {
          TRAIN_RESULTS.poll = setTimeout(function () { if (trainStillShown(host)) { loadTrainResults(); } }, TRAIN_POLL_MS);
        }
      });
    }).catch(function (e) {
      clear(host);
      host.appendChild(el("p", { class: "empty-state", text: "Could not read the results: " + e.message }));
    });
  }

  // ----------------------------------------------------------------------
  // 8e. Models: the registry, switching a model on and off, and sharing
  //
  // A finished run becomes a model only when a person adds it. A model is
  // switched on by writing it into one slot of the settings, kept in the local
  // settings file so the committed configuration never changes, and every switch
  // can be put back exactly. Packages are made on this computer; nothing is
  // uploaded anywhere.
  // ----------------------------------------------------------------------

  var TRAIN_SLOT_TEXT = {
    desktop_verifier: "Desktop verification model",
    desktop_screening: "Desktop screening model",
    station_acoustic: "Sound model"
  };

  function trainLicenceBadge(m) {
    if (!m.license_spdx) { return badge("Licence not confirmed", "warn"); }
    return badge(m.license_spdx, m.needs_acknowledgement ? "warn" : "ok");
  }

  function trainSlotName(s) {
    return TRAIN_SLOT_TEXT[s.slot] + (s.station_name ? ", " + s.station_name : "");
  }

  function trainAckField(data, m) {
    if (!m.needs_acknowledgement) { return null; }
    return el("input", { type: "text", class: "form-input train-ack", "aria-label": "Licence acknowledgement",
      placeholder: "Type: " + data.acknowledgement });
  }

  function trainPackageResult(host, res) {
    clear(host);
    var href = API + "/train/packages/" + encodeURIComponent(res.name);
    host.appendChild(el("p", { class: "form-hint" }, [
      el("span", { text: "Saved " + res.name + " (" + fmtBytes(res.bytes) + ") in " + res.path.replace(/[\\/][^\\/]*$/, "") + ". " }),
      el("a", { href: href, download: res.name, text: "Download it" })
    ]));
  }

  function trainModelCard(data, m) {
    var card = el("div", { class: "info-block train-model", "data-model": m.id });
    card.appendChild(el("h4", { text: m.name }));
    card.appendChild(el("div", { class: "badge-row" }, [
      badge(m.modality === "acoustic" ? "Sound" : "Images", "neutral"), trainLicenceBadge(m),
      (m.metrics && m.metrics.tested) ? badge("Tested", "ok") : badge("No test score", "warn")
    ]));
    card.appendChild(modelKvRow("Base", m.base_label));
    card.appendChild(modelKvRow("Classes", fmtNum(m.class_count)));
    card.appendChild(modelKvRow("Created", fmtTime(m.created_at)));
    card.appendChild(modelKvRow("Folder", m.folder, "mono"));
    var h = (m.metrics || {}).headline;
    if (h) {
      var figures = Object.keys(h).filter(function (k) { return k !== "kind" && typeof h[k] === "number"; })
        .map(function (k) { return humanize(k) + " " + trainFmt(h[k]); });
      card.appendChild(modelKvRow("Test figures", figures.join(", ")));
    } else if (m.metrics && m.metrics.note) {
      card.appendChild(trainNote(m.metrics.note, "form-message"));
    }
    card.appendChild(el("p", { class: "form-hint", text: m.license_note || "" }));
    if (!m.folder_exists) {
      card.appendChild(trainNote("The model file is missing from its folder, so it cannot be switched on or packaged.", "form-message"));
      return card;
    }
    var msg = el("p", { class: "form-message", role: "status" });
    var slots = (data.slots || []).filter(function (s) {
      return m.modality === "acoustic" ? s.slot === "station_acoustic" : s.slot !== "station_acoustic";
    });
    var pick = el("select", { class: "form-input", "aria-label": "Where to switch " + m.name + " on" });
    slots.forEach(function (s, i) { pick.appendChild(el("option", { value: String(i), text: trainSlotName(s) })); });
    var ack = trainAckField(data, m);
    var on = el("button", { type: "button", class: "btn btn-primary", text: "Switch on" });
    on.addEventListener("click", function () {
      var s = slots[Number(pick.value)];
      if (!s) { return; }
      on.disabled = true;
      msg.textContent = "Saving.";
      apiSend("/train/models/" + encodeURIComponent(m.id) + "/activate", "POST",
        { slot: s.slot, station_id: s.station_id, acknowledgement: ack ? ack.value : null })
        .then(function (res) { msg.textContent = res.note; loadTrainModels(); })
        .catch(function (e) { msg.textContent = e.message; on.disabled = false; });
    });
    var pkgHost = el("div");
    var pkg = el("button", { type: "button", class: "btn", text: "Make a package" });
    pkg.addEventListener("click", function () {
      pkg.disabled = true;
      msg.textContent = "Packaging.";
      apiSend("/train/models/" + encodeURIComponent(m.id) + "/package", "POST", { acknowledgement: ack ? ack.value : null })
        .then(function (res) { msg.textContent = ""; trainPackageResult(pkgHost, res); })
        .catch(function (e) { msg.textContent = e.message; })
        .then(function () { pkg.disabled = false; });
    });
    if (slots.length) {
      card.appendChild(el("label", { class: "form-label", text: "Switch on as" }));
      card.appendChild(pick);
    } else {
      card.appendChild(trainNote(m.modality === "acoustic" ? "Add a station first; a sound model is switched on for one station."
        : "There is no slot for an image model yet."));
    }
    if (ack) {
      card.appendChild(el("p", { class: "form-hint", text: "This licence limits use. Type the sentence below to switch the model on or package it." }));
      card.appendChild(ack);
    }
    var actions = el("div", { class: "form-actions" }, slots.length ? [on, pkg] : [pkg]);
    card.appendChild(actions);
    card.appendChild(msg);
    card.appendChild(pkgHost);
    return card;
  }

  function trainSlotRow(s) {
    var row = el("div", { class: "info-block train-slot" });
    row.appendChild(el("h5", { text: trainSlotName(s) }));
    var e = s.entry || {};
    row.appendChild(modelKvRow("Model", e.version || (e.path ? "version not recorded" : "none")));
    if (e.path) { row.appendChild(modelKvRow("File", e.path, "mono")); }
    var msg = el("p", { class: "form-message", role: "status" });
    var actions = el("div", { class: "form-actions" });
    if (s.revertible) {
      var back = el("button", { type: "button", class: "btn", text: "Put back the previous model" });
      back.addEventListener("click", function () {
        back.disabled = true;
        apiSend("/train/slots/revert", "POST", { slot: s.slot, station_id: s.station_id })
          .then(function () { loadTrainModels(); })
          .catch(function (err) { msg.textContent = err.message; back.disabled = false; });
      });
      actions.appendChild(back);
    }
    if (s.slot === "station_acoustic" && s.station_kind === "pi" && e.path) {
      var push = el("button", { type: "button", class: "btn", text: "Send to the field station" });
      push.addEventListener("click", function () {
        push.disabled = true;
        msg.textContent = "Sending the configuration and the model files.";
        apiSend("/stations/" + encodeURIComponent(s.station_id) + "/push-config" + query({ with_models: "true" }), "POST")
          .then(function (res) { msg.textContent = res.note || "Sending. Progress is shown in Settings for this station."; })
          .catch(function (err) { msg.textContent = err.message; push.disabled = false; });
      });
      actions.appendChild(push);
    }
    if (s.slot === "desktop_screening" && s.station_kind === "pi") {
      row.appendChild(trainNote("A field station screens with a model compiled for its accelerator (.hef). An ONNX model switched on here is used for desktop capture only; compiling is described in docs/custom-models.md."));
    }
    if (actions.childNodes.length) { row.appendChild(actions); }
    row.appendChild(msg);
    return row;
  }

  function trainDatasetExports(host, datasets) {
    if (!(datasets || []).length) { return; }
    host.appendChild(el("h4", { text: "Share a dataset" }));
    host.appendChild(el("p", { class: "form-hint", text:
      "A zip of one layout with its class list and manifest, so every label's origin travels with it. COCO with images suits Roboflow and most detection tools." }));
    datasets.forEach(function (d) {
      var row = el("div", { class: "box-row" }, [el("span", { class: "mono", text: d.dataset_id + "  " })]);
      var out = el("span", { class: "form-hint" });
      (d.modality === "audio" ? [["windows", "Sound windows"]] : [["coco", "COCO"], ["yolo_txt", "YOLO text"]]).forEach(function (l) {
        var b = el("button", { type: "button", class: "btn btn-small", text: l[1] });
        b.addEventListener("click", function () {
          b.disabled = true;
          out.textContent = " Packaging.";
          apiSend("/train/dataset/" + encodeURIComponent(d.dataset_id) + "/export/" + l[0], "POST")
            .then(function (res) { trainPackageResult(out, res); })
            .catch(function (e) { out.textContent = " " + e.message; })
            .then(function () { b.disabled = false; });
        });
        row.appendChild(b);
      });
      row.appendChild(out);
      host.appendChild(row);
    });
  }

  function loadTrainModels() {
    var host = region("train-models");
    if (!host) { return; }
    if (!host.hasChildNodes()) { host.appendChild(el("p", { class: "empty-state", text: "Loading the models." })); }
    Promise.all([apiGet("/train/models"), apiGet("/train/status").catch(function () { return {}; })]).then(function (res) {
      var data = res[0], status = res[1] || {};
      if (!trainStillShown(host)) { return; }
      clear(host);
      if ((data.unregistered_runs || []).length) {
        host.appendChild(el("h4", { text: "Finished runs not yet added" }));
        data.unregistered_runs.forEach(function (r) {
          var msg = el("span", { class: "form-hint", role: "status" });
          var add = el("button", { type: "button", class: "btn btn-primary btn-small", text: "Add as a model" });
          add.addEventListener("click", function () {
            add.disabled = true;
            msg.textContent = " Adding.";
            apiSend("/train/runs/" + encodeURIComponent(r.id) + "/register", "POST", {})
              .then(function () { loadTrainModels(); })
              .catch(function (e) { msg.textContent = " " + e.message; add.disabled = false; });
          });
          host.appendChild(el("div", { class: "box-row" }, [el("span", { text: r.planned_model_name + ", finished " + fmtTime(r.ended_at) + "  " }), add, msg]));
        });
        host.appendChild(el("p", { class: "form-hint", text: "The name is issued when the model is added, as the next version of its name." }));
      }
      host.appendChild(el("h4", { text: "Models" }));
      if (!(data.models || []).length) {
        host.appendChild(el("p", { class: "empty-state", text: "No model has been added yet. Add a finished run above." }));
      } else {
        var grid = el("div", { class: "train-models" });
        data.models.forEach(function (m) { grid.appendChild(trainModelCard(data, m)); });
        host.appendChild(grid);
      }
      host.appendChild(el("h4", { text: "Where models are switched on" }));
      host.appendChild(el("p", { class: "form-hint", text:
        "Switching a model on is saved in this computer's local settings file, so the committed settings never change. Capture on this computer uses it the next time that station's capture is started, and the desktop verification model the next time verification runs, with no need to restart Audtheia. A capture already running keeps the model it started with, so no event is split between two models. A field station uses it after the change is sent and the station restarts. Records already captured keep the model they were captured with." }));
      (data.slots || []).forEach(function (s) { host.appendChild(trainSlotRow(s)); });
      trainDatasetExports(host, status.datasets || []);
      host.appendChild(el("h4", { text: "Sharing" }));
      host.appendChild(el("p", { class: "form-hint", text:
        "iNaturalist does not take uploaded models; its identification model is trained by iNaturalist from community observations. What you can contribute there are observations with photos or sounds, from your own iNaturalist account." }));
      host.appendChild(el("p", { class: "form-hint", text:
        "A model package holds MODEL_CARD.md, which a Hugging Face model page reads, and for an image model the PyTorch checkpoint that Roboflow's custom-weights upload needs. The steps are in docs/training.md. Nothing is uploaded by Audtheia." }));
    }).catch(function (e) {
      clear(host);
      host.appendChild(el("p", { class: "empty-state", text: "Could not read the models: " + e.message }));
    });
  }

  // ----------------------------------------------------------------------
  // 9. Startup
  // ----------------------------------------------------------------------

  function start() {
    initTheme();
    initRouter();

    apiGet("/stations").then(function (list) {
      state.stations = list || [];
    }).catch(function () {
      state.stations = [];
    }).then(function () {
      refreshHealth();
      window.setInterval(refreshHealth, HEALTH_INTERVAL_MS);
      ["brain", "train"].forEach(function (owner) {
        var sub = store(subpanelStoreKey(owner));
        if (sub) { activateSubpanel(sub); }
      });
      activatePanel(store(STORE.panel) || "detections");
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", start);
  } else {
    start();
  }
})();
