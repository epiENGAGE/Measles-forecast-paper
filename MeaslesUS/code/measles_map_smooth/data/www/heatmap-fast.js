/* Fast color-only updates for the original R leaflet county map.
 * Geography and base tiles are created exactly once by renderLeaflet().
 * The Shiny server sends just colors + small numeric vectors per frame.
 */
(function () {
  'use strict';

  var app = {
    map: null,
    countyIds: [],
    countyNames: [],
    layers: [],
    latest: null,
    queued: false,
    legendElement: null,
    legendControl: null,
    missingWarned: false
  };

  function escapeHtml(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, function (char) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[char];
    });
  }

  function shortNumber(x, decimals) {
    var number = Number(x);
    return x == null || !isFinite(number) ? '—' : number.toFixed(decimals);
  }

  function tooltipContent(i) {
    var f = app.latest;
    var header = '<strong>' + escapeHtml(app.countyNames[i]) +
      '</strong> (FIPS ' + escapeHtml(app.countyIds[i]) + ')';
    if (!f || !f.status) return header;
    if (f.status[i] === 0) return header + '<br>No saved forecast for this county';
    if (f.status[i] === 1) {
      return header + '<br>Not eligible in this saved scenario' +
        '<br>Probability still eligible: ' + shortNumber(100 * f.eligibilities[i], 2) + '%';
    }
    return header +
      '<br>One-week event probability: ' + shortNumber(100 * f.probabilities[i], 5) + '%' +
      '<br>Probability still eligible: ' + shortNumber(100 * f.eligibilities[i], 2) + '%' +
      '<br>Nationwide eligible-county rank: ' + String(f.rank[i]);
  }

  function installLegend() {
    if (!app.map || app.legendControl) return;
    var ctl = L.control({ position: 'bottomright' });
    ctl.onAdd = function () {
      var div = L.DomUtil.create('div', 'info legend measles-fixed-legend');
      div.style.cssText = 'background:rgba(255,255,255,0.93);border-radius:5px;' +
        'box-shadow:0 1px 9px rgba(0,0,0,0.16);padding:10px 12px;' +
        'font-family:Arial,sans-serif;font-size:12px;min-width:136px;';
      app.legendElement = div;
      L.DomEvent.disableClickPropagation(div);
      L.DomEvent.disableScrollPropagation(div);
      return div;
    };
    ctl.addTo(app.map);
    app.legendControl = ctl;
  }

  function legendHtml(f) {
    if (!f) return '';
    if (f.metric === 'top10') {
      return '<strong>Nationwide risk ranking</strong>' +
        '<div style="margin-top:7px"><span style="display:inline-block;width:13px;height:13px;' +
        'background:#dc6d28;vertical-align:middle;margin-right:5px"></span>Highest-risk 10%</div>' +
        '<div style="margin-top:4px"><span style="display:inline-block;width:13px;height:13px;' +
        'background:#e7ecef;vertical-align:middle;margin-right:5px"></span>Other eligible counties</div>';
    }
    if (f.metric === 'probability') {
      // Match the fixed 0%-10%+ scale in app.R; the top swatch also covers >10%.
      return '<strong style="white-space:nowrap">Weekly event probability (%)</strong>' +
        '<div style="display:flex;align-items:stretch;margin-top:7px;gap:7px">' +
        '<div style="width:19px;height:162px;background:linear-gradient(to bottom,' +
        '#822657,#cf3d36,#ee813f,#f8c45b,#fff0a6)"></div>' +
        '<div style="height:162px;display:flex;flex-direction:column;justify-content:space-between">' +
        ['10%+', '8%', '6%', '4%', '2%', '0%'].map(function (v) {
          return '<div style="height:27px;white-space:nowrap">' + v + '</div>';
        }).join('') + '</div></div>';
    }
    var maxValue = Number(f.maxValue);
    if (!isFinite(maxValue) || maxValue < 0) maxValue = 0;
    var probability = false;
    var heading = 'Risk percentile';
    var ticks = '';
    for (var i = 0; i <= 5; i++) {
      var value = (maxValue * i / 5);
      var digits = probability && maxValue < 0.1 ? 3 :
                   probability && maxValue < 1 ? 2 :
                   probability && maxValue < 10 ? 1 : 0;
      ticks += '<div style="height:27px;white-space:nowrap">' + value.toFixed(digits) + '</div>';
    }
    return '<strong style="white-space:nowrap">' + heading + '</strong>' +
      '<div style="display:flex;align-items:stretch;margin-top:7px;gap:7px">' +
      '<div style="width:19px;height:162px;background:linear-gradient(to bottom,' +
      '#fff0a6,#f8c45b,#ee813f,#cf3d36,#822657)"></div>' +
      '<div style="height:162px;display:flex;flex-direction:column;justify-content:space-between">' +
      ticks + '</div></div>';
  }

  function paint() {
    if (!app.map || !app.latest || !app.layers.length) return;
    var frame = app.latest;
    if (!frame.colors || frame.colors.length !== app.layers.length) {
      console.error('Measles heatmap: county/color count mismatch.');
      return;
    }
    for (var i = 0; i < app.layers.length; i++) {
      var layer = app.layers[i];
      if (layer && typeof layer.setStyle === 'function') {
        // No removeLayer(), clearShapes(), GeoJSON reload, or addPolygons().
        layer.setStyle({ fillColor: frame.colors[i] });
      }
    }
    if (app.legendElement) app.legendElement.innerHTML = legendHtml(frame);
  }

  function schedulePaint() {
    if (app.queued) return;
    app.queued = true;
    (window.requestAnimationFrame || function (callback) { return window.setTimeout(callback, 0); })(function () {
      app.queued = false;
      paint();
    });
  }

  app.mount = function (id, map, countyData) {
    app.map = map;
    app.countyIds = countyData.fips || [];
    app.countyNames = countyData.names || [];
    app.layers = [];
    if (!map.layerManager || typeof map.layerManager.getLayer !== 'function') {
      console.error('Measles heatmap: Leaflet layer manager unavailable.');
      return;
    }
    var missing = 0;
    for (var i = 0; i < app.countyIds.length; i++) {
      var layer = map.layerManager.getLayer('shape', String(app.countyIds[i]));
      app.layers.push(layer || null);
      if (!layer) {
        missing++;
        continue;
      }
      if (!layer._measlesTooltipInstalled) {
        (function (shape, index) {
          // R installs the original native tooltip once. Only change its
          // contents when the user hovers a county, not on every frame.
          shape.on('mouseover', function () {
            var html = tooltipContent(index);
            if (typeof shape.setTooltipContent === 'function' && shape.getTooltip()) {
              shape.setTooltipContent(html);
            } else if (typeof shape.bindTooltip === 'function') {
              shape.bindTooltip(html);
              shape.openTooltip();
            }
          });
        })(layer, i);
        layer._measlesTooltipInstalled = true;
      }
    }
    if (missing && !app.missingWarned) {
      console.warn('Measles heatmap: ' + missing + ' county shapes not indexed.');
      app.missingWarned = true;
    }
    installLegend();
    schedulePaint();
  };

  app.receive = function (frame) {
    // Store only the latest frame; while Play advances, obsolete frames
    // don't queue up and render after a newer selected week.
    app.latest = frame;
    schedulePaint();
  };

  window.MeaslesFastMap = app;
  (function registerHandler() {
    if (window.Shiny && typeof window.Shiny.addCustomMessageHandler === 'function') {
      window.Shiny.addCustomMessageHandler('measles-fast-colors', function (frame) {
        app.receive(frame);
      });
    } else {
      window.setTimeout(registerHandler, 30);
    }
  })();
})();
