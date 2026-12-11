// Per-atom view of the VDOS: click a frequency on the VDOS plot to show which atoms vibrate there.
// Uses globals from the results template: taskId, structureData (may be empty) and vdosStructureData.
(function () {
    'use strict';

    var THZ_TO_CM1 = 33.35641;
    // Spheres grow with the weight relative to the average atom of the band; below average atoms are faint dots.
    var BUCKETS = [
        { min: 0, max: 1, radius: 0.15, grey: true },
        { min: 1, max: 2, radius: 0.3 },
        { min: 2, max: 4, radius: 0.5 },
        { min: 4, max: 8, radius: 0.7 },
        { min: 8, max: Infinity, radius: 0.9 },
    ];
    var GROUPING_TITLES = { element: 'Element', oxygen: 'Oxygen species', qn: 'Q\u207f species' };

    var viewer = null;
    var weights = null;
    var request = 0;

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
        viewer.addModel(xyz, 'xyz');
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

    function colourAtoms(relative) {
        weights = relative;
        var v = ensureViewer();
        if (!v) return;
        v.setStyle({}, {});
        BUCKETS.forEach(function (b) {
            var indices = [];
            relative.forEach(function (w, i) { if (w >= b.min && w < b.max) indices.push(i); });
            if (!indices.length) return;
            var sphere = b.grey
                ? { radius: b.radius, color: '#b0b0b0', opacity: 0.5 }
                : { radius: b.radius, colorscheme: 'Jmol' };
            v.setStyle({ index: indices }, { sphere: sphere });
        });
        v.render();
    }

    function pct(x) { return (100 * x).toFixed(x < 0.1 ? 1 : 0) + '%'; }

    function escapeHtml(text) {
        return String(text).replace(/[&<>"']/g, function (c) {
            return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
        });
    }

    function renderInfo(data) {
        var info = document.getElementById('vdos-atoms-info');
        var lo = data.band_thz[0], hi = data.band_thz[1];
        var html = '<div class="property"><span class="property-label">Band:</span><span class="property-value">'
            + lo.toFixed(1) + '\u2013' + hi.toFixed(1) + ' THz (' + (lo * THZ_TO_CM1).toFixed(0) + '\u2013'
            + (hi * THZ_TO_CM1).toFixed(0) + ' cm\u207b\u00b9)</span></div>'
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
        Plotly.relayout('vdos-div', {
            shapes: [{
                type: 'rect', xref: 'x', yref: 'paper', x0: band[0], x1: band[1], y0: 0, y1: 1,
                fillcolor: 'rgba(214, 39, 40, 0.15)', line: { width: 0 }, layer: 'below',
            }],
        });
    }

    function selectFrequency(frequency) {
        var info = document.getElementById('vdos-atoms-info');
        var current = ++request;
        info.innerHTML = 'Loading ' + frequency.toFixed(2) + ' THz\u2026';
        fetch('/jobs/' + encodeURIComponent(taskId) + '/vdos/atoms?top=8&frequency_thz=' + frequency)
            .then(function (r) {
                return r.json().then(function (body) {
                    if (!r.ok) throw new Error(body.detail || r.statusText);
                    return body;
                });
            })
            .then(function (data) {
                if (current !== request) return;
                markBand(data.band_thz);
                colourAtoms(data.relative_weight);
                renderInfo(data);
            })
            .catch(function (err) {
                if (current === request) info.textContent = 'Could not load the per-atom VDOS: ' + err.message;
            });
    }

    var plot = document.getElementById('vdos-div');
    if (plot && plot.on) {
        plot.on('plotly_click', function (event) {
            if (event.points && event.points.length) selectFrequency(event.points[0].x);
        });
    }
})();
