// VDOS tab: frequency-unit switch for all frequency plots, and the per-atom view (click a frequency on the VDOS plot
// to show which atoms vibrate there). Uses globals from the results template: taskId, structureData (may be empty)
// and vdosStructureData (only with per-atom data).
(function () {
    'use strict';

    // ---- Frequency units ------------------------------------------------------------------------------------------
    var THZ_TO_CM1 = 33.35641;
    var C_UM_THZ = 299.792458; // wavelength in \u00b5m = C_UM_THZ / frequency in THz
    var UNITS = {
        THz: { label: 'THz', axis: 'Frequency', fmt: '.2f', digits: 2, log: false, from: function (f) { return f; } },
        cm1: {
            label: 'cm\u207b\u00b9', axis: 'Wavenumber', fmt: ',.0f', digits: 0, log: false,
            from: function (f) { return f * THZ_TO_CM1; },
        },
        um: {
            label: '\u00b5m', axis: 'Wavelength', fmt: ',.1f', digits: 1, log: true,
            from: function (f) { return f > 0 ? C_UM_THZ / f : null; },
        },
    };
    var TO_THZ = {
        THz: function (v) { return v; },
        cm1: function (v) { return v / THZ_TO_CM1; },
        um: function (v) { return C_UM_THZ / v; },
    };
    var FREQUENCY_PLOTS = ['vdos-div', 'vdos-reduced-div', 'vdos-ir-div'];
    var unit = 'THz';

    function fmtFrequency(f) {
        var def = UNITS[unit];
        var v = def.from(f);
        if (v === null) return '\u221e ' + def.label;
        return fmtNumber(v) + ' ' + def.label;
    }

    function fmtNumber(v) {
        var digits = UNITS[unit].digits;
        return v.toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits });
    }

    function fmtBand(band) {
        var a = UNITS[unit].from(band[0]), b = UNITS[unit].from(band[1]);
        if (a === null) return '\u2265 ' + fmtFrequency(band[1]);
        return fmtNumber(Math.min(a, b)) + '\u2013' + fmtNumber(Math.max(a, b)) + ' ' + UNITS[unit].label;
    }

    // Remember each plot's THz data once, then derive every unit from it.
    function original(gd) {
        if (!gd._thz) {
            gd._thz = {
                x: gd.data.map(function (t) { return t.x ? t.x.slice() : null; }),
                names: gd.data.map(function (t) { return t.name || null; }),
                shapes: JSON.parse(JSON.stringify(gd.layout.shapes || [])),
                range: gd.layout.xaxis.range ? gd.layout.xaxis.range.slice() : null,
                title: (gd.layout.xaxis.title && gd.layout.xaxis.title.text) || gd.layout.xaxis.title || 'Frequency (THz)',
            };
        }
        return gd._thz;
    }

    function convertPlot(gd) {
        if (!gd || !gd.data) return;
        var o = original(gd), def = UNITS[unit];
        var data = gd.data.map(function (t, i) {
            var trace = Object.assign({}, t);
            if (o.x[i]) trace.x = o.x[i].map(def.from);
            if (o.names[i]) {
                trace.name = o.names[i].replace(/([\d.]+) THz/, function (_, f) { return fmtFrequency(parseFloat(f)); });
            }
            return trace;
        });
        var xaxis = Object.assign({}, gd.layout.xaxis, {
            type: def.log ? 'log' : 'linear',
            title: { text: String(o.title).replace(/Frequency \(THz\)/, def.axis + ' (' + def.label + ')') },
        });
        if (o.range) {
            var lo = Math.max(o.range[0], positiveMin(o.x)), hi = o.range[1];
            xaxis.range = def.log
                ? [Math.log10(def.from(hi)), Math.log10(def.from(lo))]
                : [def.from(o.range[0]), def.from(hi)];
            xaxis.autorange = false;
        } else {
            xaxis.autorange = true;
        }
        var layout = Object.assign({}, gd.layout, { xaxis: xaxis, shapes: convertShapes(o.shapes) });
        Plotly.react(gd, data, layout);
    }

    function convertShapes(shapes) {
        var def = UNITS[unit];
        return shapes.map(function (s) {
            if (s.xref !== 'x') return s;
            // Zero frequency is an infinite wavelength: stretch the shape to the edge of the log axis.
            var x0 = def.from(s.x0), x1 = def.from(s.x1);
            return Object.assign({}, s, { x0: x0 === null ? 1e9 : x0, x1: x1 === null ? 1e9 : x1 });
        });
    }

    function positiveMin(arrays) {
        var m = Infinity;
        arrays.forEach(function (x) { (x || []).forEach(function (v) { if (v > 0 && v < m) m = v; }); });
        return m === Infinity ? 1 : m;
    }

    function setUnit(newUnit) {
        unit = UNITS[newUnit] ? newUnit : 'THz';
        FREQUENCY_PLOTS.forEach(function (id) { convertPlot(document.getElementById(id)); });
        document.querySelectorAll('[data-thz]').forEach(function (el) {
            el.textContent = fmtFrequency(parseFloat(el.getAttribute('data-thz')));
        });
        if (selected) {
            markBand(selected.band_thz);
            renderInfo(selected);
        }
        try { localStorage.setItem('vdosUnit', unit); } catch (e) { /* storage unavailable */ }
    }

    // ---- Per-atom view ----------------------------------------------------------------------------------------------
    // Spheres grow with the weight relative to the average atom of the band; below-average atoms are faint grey dots.
    var SIZE_BUCKETS = [
        { min: 0, max: 1, radius: 0.15, label: '< 1\u00d7', grey: true },
        { min: 1, max: 2, radius: 0.3, label: '1\u20132\u00d7' },
        { min: 2, max: 4, radius: 0.5, label: '2\u20134\u00d7' },
        { min: 4, max: 8, radius: 0.7, label: '4\u20138\u00d7' },
        { min: 8, max: Infinity, radius: 0.9, label: '\u2265 8\u00d7' },
    ];
    var GREY = '#b0b0b0', GREY_OPACITY = 0.5;
    var GROUPING_TITLES = { element: 'Element', oxygen: 'Oxygen species', qn: 'Q\u207f species' };

    var viewer = null;
    // 3Dmol renders one sphere opacity per model, so the half-transparent grey dots get their own copy of the structure.
    var solidModel = null, greyModel = null;
    var weights = null;
    var selected = null;
    var request = 0;

    function jmol(elem) {
        var table = ($3Dmol.elementColors && $3Dmol.elementColors.Jmol) || {};
        return table[elem] !== undefined ? table[elem] : 0x909090;
    }

    function hex(color) { return '#' + ('000000' + color.toString(16)).slice(-6); }

    function xyzData() {
        if (typeof structureData === 'string' && structureData.trim()) return structureData;
        return (typeof vdosStructureData === 'string') ? vdosStructureData : '';
    }

    function ensureViewer() {
        if (viewer) return viewer;
        var container = document.getElementById('vdos-atoms-viewer');
        var xyz = xyzData();
        if (!container || !xyz.trim()) return null;
        container.innerHTML = '';
        viewer = $3Dmol.createViewer(container, { backgroundColor: 'white' });
        solidModel = viewer.addModel(xyz, 'xyz');
        greyModel = viewer.addModel(xyz, 'xyz');
        viewer.setHoverable({}, true, function (atom, v) {
            if (atom.label || !weights) return;
            var w = weights[atom.index];
            atom.label = v.addLabel(atom.elem + ' ' + (atom.index + 1) + ': ' + w.toFixed(2) + '\u00d7 average', {
                position: atom, backgroundColor: 'black', backgroundOpacity: 0.8, fontColor: 'white', fontSize: 12,
            });
        }, function (atom) {
            if (atom.label) {
                viewer.removeLabel(atom.label);
                delete atom.label;
            }
        });
        viewer.zoomTo();
        return viewer;
    }

    function elementsInModel() {
        var seen = {};
        solidModel.selectedAtoms({}).forEach(function (a) { seen[a.elem] = true; });
        return Object.keys(seen).sort();
    }

    function colourAtoms(relative) {
        weights = relative;
        var v = ensureViewer();
        if (!v) return;
        v.setStyle({}, {});
        SIZE_BUCKETS.forEach(function (b) {
            var indices = [];
            relative.forEach(function (w, i) { if (w >= b.min && w < b.max) indices.push(i); });
            if (!indices.length) return;
            var sphere = b.grey
                ? { radius: b.radius, color: GREY, opacity: GREY_OPACITY }
                : { radius: b.radius, colorscheme: 'Jmol' };
            v.setStyle({ model: b.grey ? greyModel : solidModel, index: indices }, { sphere: sphere });
        });
        v.render();
        renderLegend();
    }

    function swatch(css, label, size) {
        var d = size || 14;
        return '<span class="legend-item"><span class="legend-swatch" style="background:' + css + '; width:' + d
            + 'px; height:' + d + 'px"></span>' + label + '</span>';
    }

    function renderLegend() {
        var legend = document.getElementById('vdos-atoms-legend');
        if (!legend || !viewer) return;
        var html = elementsInModel().map(function (e) { return swatch(hex(jmol(e)), e); }).join('');
        html += '<span class="legend-sep"></span>';
        html += SIZE_BUCKETS.map(function (b) {
            return swatch(b.grey ? GREY : '#808080', b.label, Math.round(8 + 14 * b.radius));
        }).join('') + '<span class="legend-item">of the average atom</span>';
        legend.innerHTML = html;
    }

    function pct(x) { return (100 * x).toFixed(x < 0.1 ? 1 : 0) + '%'; }

    function escapeHtml(text) {
        return String(text).replace(/[&<>"']/g, function (c) {
            return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
        });
    }

    function renderInfo(data) {
        var info = document.getElementById('vdos-atoms-info');
        var html = '<div class="property"><span class="property-label">Band:</span><span class="property-value">'
            + fmtBand(data.band_thz) + '</span></div>'
            + '<div class="property"><span class="property-label">Share of the VDOS:</span>'
            + '<span class="property-value">' + pct(data.band_weight) + '</span></div>';
        Object.keys(GROUPING_TITLES).forEach(function (grouping) {
            var shares = data.group_shares[grouping];
            if (!shares || !Object.keys(shares).length) return;
            var labels = Object.keys(shares).sort(function (a, b) { return shares[b] - shares[a]; });
            html += '<table class="vdos-atoms-table"><tr><th>' + GROUPING_TITLES[grouping]
                + '</th><th title="Share of the motion in this band">Share</th>'
                + '<th title="Mean weight per atom relative to the average atom">Per atom</th></tr>';
            labels.forEach(function (label) {
                html += '<tr><td>' + escapeHtml(label) + '</td><td>' + pct(shares[label]) + '</td><td>'
                    + data.group_means[grouping][label].toFixed(2) + '\u00d7</td></tr>';
            });
            html += '</table>';
        });
        if (data.top_atoms.length) {
            html += '<div style="margin-top: 8px; font-size: 0.9em;"><b>Most active atoms:</b> '
                + data.top_atoms.map(function (a) {
                    var tag = a.labels.length ? ' [' + a.labels.join(', ') + ']' : '';
                    return escapeHtml(a.element + ' ' + (a.index + 1) + tag) + ' ' + a.relative_weight.toFixed(1)
                        + '\u00d7';
                }).join(', ') + '</div>';
        }
        info.innerHTML = html;
    }

    function markBand(band) {
        var gd = document.getElementById('vdos-div');
        var shapes = convertShapes(original(gd).shapes.concat([{
            type: 'rect', xref: 'x', yref: 'paper', x0: band[0], x1: band[1], y0: 0, y1: 1,
            fillcolor: 'rgba(214, 39, 40, 0.15)', line: { width: 0 }, layer: 'below',
        }]));
        Plotly.relayout(gd, { shapes: shapes });
    }

    function selectFrequency(frequencyThz) {
        var info = document.getElementById('vdos-atoms-info');
        var current = ++request;
        info.innerHTML = 'Loading ' + fmtFrequency(frequencyThz) + '\u2026';
        fetch('/jobs/' + encodeURIComponent(taskId) + '/vdos/atoms?top=8&frequency_thz=' + frequencyThz)
            .then(function (r) {
                return r.json().then(function (body) {
                    if (!r.ok) throw new Error(body.detail || r.statusText);
                    return body;
                });
            })
            .then(function (data) {
                if (current !== request) return;
                selected = data;
                markBand(data.band_thz);
                colourAtoms(data.relative_weight);
                renderInfo(data);
            })
            .catch(function (err) {
                if (current === request) info.textContent = 'Could not load the per-atom VDOS: ' + err.message;
            });
    }

    // ---- VDOS tooltip: each visible curve's share of the total at the hovered frequency, largest first ----------------
    function fmtDensity(g) {
        return Math.abs(g) >= 1e-3 ? g.toFixed(4) : g.toExponential(2);
    }

    function attachTooltip(gd) {
        var tip = document.createElement('div');
        tip.className = 'vdos-tooltip';
        gd.parentElement.style.position = 'relative';
        gd.parentElement.appendChild(tip);
        gd.on('plotly_hover', function (event) {
            if (!event.points || !event.points.length) return;
            var i = event.points[0].pointIndex;
            var curves = gd.data.filter(function (t) { return t.name && t.hoverinfo === 'none' && t.visible === true; });
            var total = gd.data.filter(function (t) { return t.name === 'Total'; })[0];
            var g0 = total ? total.y[i] : null;
            var rows = curves.filter(function (t) { return t !== total; }).map(function (t) {
                return { name: t.name, color: t.line.color, g: t.y[i], share: g0 > 0 ? Math.max(t.y[i], 0) / g0 : NaN };
            }).sort(function (a, b) { return (b.share || 0) - (a.share || 0); });
            var html = '<div class="vdos-tooltip-head">' + fmtFrequency(TO_THZ[unit](event.points[0].x)) + '</div><table>';
            if (g0 !== null) {
                html += '<tr><td><span class="vdos-tooltip-swatch" style="background:black"></span>Total</td>'
                    + '<td></td><td class="vdos-tooltip-g">' + fmtDensity(g0) + '</td></tr>';
            }
            rows.forEach(function (r) {
                html += '<tr><td><span class="vdos-tooltip-swatch" style="background:' + r.color + '"></span>'
                    + escapeHtml(r.name) + '</td><td class="vdos-tooltip-share">'
                    + (isNaN(r.share) ? '\u2013' : (100 * r.share).toFixed(1) + '%') + '</td><td class="vdos-tooltip-g">'
                    + fmtDensity(r.g) + '</td></tr>';
            });
            tip.innerHTML = html + '</table><div class="vdos-tooltip-foot">share of total \u00b7 g(\u03bd) in THz\u207b\u00b9</div>';
            tip.style.display = 'block';
            var box = gd.parentElement.getBoundingClientRect();
            // Hovers triggered from code (Plotly.Fx.hover) carry no mouse event: place the tooltip mid-plot.
            var mouse = event.event && event.event.clientX !== undefined ? event.event : null;
            var x = mouse ? mouse.clientX - box.left : box.width / 2, y = mouse ? mouse.clientY - box.top : box.height / 2;
            var left = x + 16 + tip.offsetWidth > box.width ? x - 16 - tip.offsetWidth : x + 16;
            tip.style.left = Math.max(0, left) + 'px';
            tip.style.top = Math.max(0, Math.min(y - tip.offsetHeight / 2, box.height - tip.offsetHeight)) + 'px';
        });
        gd.on('plotly_unhover', function () { tip.style.display = 'none'; });
    }

    // ---- Wiring ---------------------------------------------------------------------------------------------------------
    var plot = document.getElementById('vdos-div');
    if (plot && plot.on) attachTooltip(plot);
    if (plot && plot.on && document.getElementById('vdos-atoms-viewer')) {
        plot.on('plotly_click', function (event) {
            if (event.points && event.points.length) selectFrequency(TO_THZ[unit](event.points[0].x));
        });
    }
    var unitSelect = document.getElementById('vdos-unit');
    if (unitSelect) {
        var saved = null;
        try { saved = localStorage.getItem('vdosUnit'); } catch (e) { /* storage unavailable */ }
        if (saved && UNITS[saved]) unitSelect.value = saved;
        unitSelect.addEventListener('change', function () { setUnit(unitSelect.value); });
        if (unitSelect.value !== 'THz') setUnit(unitSelect.value);
    }
})();
