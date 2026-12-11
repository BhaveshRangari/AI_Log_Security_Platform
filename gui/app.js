/* app.js -- the screens of the Log Security console. No libraries: it works without internet. */
(function () {
  'use strict';

  var view = document.getElementById('view');
  var S = { employees: [], truth: null, reveal: false, token: 0 };
  var CUR = null;                       // the employee page that is currently open

  var SRC_LABEL = { login: 'Login', usb: 'USB', web: 'Web', file: 'File', email: 'Email' };
  var SRC_ORDER = ['login', 'usb', 'web', 'file', 'email'];
  var DEV_LABEL = {
    n_events: 'Total events', after_hours_events: 'After-hours events', first_hour: 'First activity',
    last_hour: 'Last activity', usb_events: 'USB events', web_events: 'Web visits', file_events: 'File accesses',
    email_events: 'Emails', external_emails: 'Outside emails', suspicious_web: 'Suspicious site visits', distinct_pcs: 'Different PCs'
  };
  var PART_ORDER = ['Summary', 'Evidence', 'Why it matters', 'Caveat'];

  /* ---------- small helpers ---------- */
  function h(tag, attrs) {
    var el = document.createElement(tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        var v = attrs[k];
        if (v === null || v === undefined || v === false) return;
        if (k === 'class') el.className = v;
        else if (k.indexOf('on') === 0 && typeof v === 'function') el.addEventListener(k.slice(2), v);
        else el.setAttribute(k, v === true ? '' : String(v));
      });
    }
    var kids = Array.prototype.slice.call(arguments, 2);
    (function add(list) {
      list.forEach(function (kid) {
        if (kid === null || kid === undefined || kid === false) return;
        if (Array.isArray(kid)) { add(kid); return; }
        el.appendChild(kid instanceof Node ? kid : document.createTextNode(String(kid)));
      });
    })(kids);
    return el;
  }

  function svgEl(tag, attrs) {
    var el = document.createElementNS('http://www.w3.org/2000/svg', tag);
    Object.keys(attrs || {}).forEach(function (k) { el.setAttribute(k, String(attrs[k])); });
    for (var i = 2; i < arguments.length; i++) if (arguments[i]) el.appendChild(arguments[i]);
    return el;
  }

  function api(path) {
    return fetch(path).then(function (r) {
      return r.json().catch(function () { return { error: 'The server sent an unreadable answer.' }; })
        .then(function (j) { if (!r.ok) throw new Error(j.error || r.statusText); return j; });
    });
  }

  function fmtDate(iso) {
    return new Date(iso + 'T00:00:00').toLocaleDateString('en-GB', { day: '2-digit', month: 'short', year: 'numeric' });
  }
  function fmtShort(iso) {
    return new Date(iso + 'T00:00:00').toLocaleDateString('en-GB', { day: '2-digit', month: 'short' });
  }
  function n0(x) { return Number(x).toLocaleString('en-US'); }
  function hhmm(v) {
    var t = Math.round(Number(v) * 60);
    return String(Math.floor(t / 60)).padStart(2, '0') + ':' + String(t % 60).padStart(2, '0');
  }
  function go(user, date) { location.hash = '#/investigate/' + encodeURIComponent(user) + (date ? '/' + date : ''); }

  var toastTimer = null;
  function toast(text) {
    var t = document.getElementById('toast');
    t.textContent = text;
    t.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(function () { t.classList.remove('show'); }, 3200);
  }

  function loadingBlock(text) { return h('div', { class: 'loading' }, h('div', { class: 'spinner' }), text || 'Loading\u2026'); }
  function errorBlock(msg) {
    return h('div', { class: 'page' }, h('div', { class: 'error' },
      h('b', null, 'Something went wrong. '), msg,
      h('div', { style: 'margin-top:10px' }, h('button', { class: 'btn', type: 'button', onclick: function () { route(); } }, 'Try again'))));
  }

  function pageHead(kicker, title, sub, right) {
    return h('div', { class: 'page-head' },
      h('div', null, h('div', { class: 'kicker' }, kicker), h('h1', null, title), sub ? h('p', null, sub) : null),
      right || null);
  }
  function panel(title, note, body) {
    return h('section', { class: 'panel' },
      h('div', { class: 'p-head' }, h('h3', null, title), note ? h('span', null, note) : null),
      h('div', { class: 'p-body' }, body));
  }
  function pips(conf) {
    var lvl = { High: 3, Medium: 2, Low: 1 }[conf] || 1;
    return h('span', { class: 'pips c-' + conf, title: conf + ' confidence' },
      [1, 2, 3].map(function (i) { return h('i', { class: i <= lvl ? 'on' : '' }); }));
  }
  function truthBadge(user) {
    if (!S.reveal || !S.truth || !S.truth.available) return null;
    var sc = S.truth.insiders[user];
    if (sc === undefined) return h('span', { class: 'badge' }, 'Not in the answer key');
    return h('span', { class: 'badge insider' }, 'Known insider' + (sc ? ' \u00b7 scenario ' + sc : ''));
  }

  /* ---------- the search box (employee finder) ---------- */
  function finder(autofocus) {
    var input = h('input', { type: 'text', list: 'emp-list', placeholder: 'Employee ID, e.g. ' + (S.employees[0] ? S.employees[0].id : 'AAM0658'), 'aria-label': 'Employee ID', autocomplete: 'off' });
    var msg = h('div', { class: 'msg' });
    function submit() {
      var id = input.value.trim().toUpperCase();
      if (!id) return;
      if (S.employees.some(function (e) { return e.id === id; })) go(id);
      else msg.textContent = 'No employee called ' + id + ' in this dataset. Pick one from the list.';
    }
    input.addEventListener('keydown', function (e) { if (e.key === 'Enter') submit(); });
    var box = h('div', { class: 'finder' }, input, h('button', { class: 'btn', type: 'button', onclick: submit }, 'Investigate'), msg);
    if (autofocus) setTimeout(function () { input.focus(); }, 0);
    return box;
  }

  /* =====================================================================
     OVERVIEW
     ===================================================================== */
  function kpi(label, value, note, tone) {
    return h('div', { class: 'kpi ' + (tone || '') }, h('div', { class: 'v' }, value), h('div', { class: 'l' }, label), note ? h('div', { class: 'note' }, note) : null);
  }

  function pipelineStrip() {
    var stages = [
      ['01', 'Ingest', 'Five log files cleaned into one standard shape'],
      ['02', 'Correlate', 'Every event of one employee in one table'],
      ['03', 'Timeline', 'Sorted in time and numbered, so the order is clear'],
      ['04', 'Risk', 'Checklist rules plus an Isolation Forest, two separate opinions'],
      ['05', 'Explain', 'A local language model tells the story, and every fact is checked against the logs']
    ];
    return panel('How a day gets from raw logs to an explanation', null,
      h('div', { class: 'pipeline', style: 'margin: -14px -18px -18px' }, stages.map(function (s, i) {
        return h('div', { class: 'stage' + (i === 4 ? ' moat' : '') },
          h('div', { class: 'no' }, s[0]), h('b', null, s[1]), h('span', null, s[2]), i === 4 ? h('em', null, 'our explanation layer') : null);
      })));
  }

  function watchlist(rows) {
    var maxBoth = Math.max.apply(null, rows.map(function (r) { return r.both; }).concat([1]));
    var body = rows.map(function (r, i) {
      function open() { go(r.id); }
      return h('tr', { tabindex: '0', onclick: open, onkeydown: function (e) { if (e.key === 'Enter') open(); } },
        h('td', { class: 'rank' }, String(i + 1).padStart(2, '0')),
        h('td', { class: 'who' }, h('b', null, r.id), h('small', null, [r.name, r.role].filter(Boolean).join(' \u00b7 ') || 'No profile data')),
        h('td', null, h('div', { class: 'bar-cell' }, h('div', { class: 'bar' + (r.both ? '' : ' zero'), style: 'width:' + Math.round(r.both / maxBoth * 120) + 'px' }), h('span', { class: 'num' }, r.both))),
        h('td', { class: 'num' }, r.one),
        h('td', { class: 'num mono' }, r.peak.toFixed(3)),
        h('td', null, truthBadge(r.id)));
    });
    return panel('Watchlist', 'ranked by days flagged by both signals', rows.length ? h('div', { style: 'margin: -14px -18px -18px; overflow:auto' },
      h('table', { class: 'watch' },
        h('thead', null, h('tr', null, h('th', null, '#'), h('th', null, 'Employee'), h('th', null, 'Days flagged by both'), h('th', { class: 'num' }, 'One signal'), h('th', { class: 'num' }, 'Peak anomaly'), h('th', null, ''))),
        h('tbody', null, body))) : h('div', { class: 'empty' }, 'No employees to show.'));
  }

  function pageOverview(token) {
    return api('/api/overview').then(function (o) {
      if (token !== S.token) return;
      var k = o.kpi;
      view.replaceChildren(h('div', { class: 'page' },
        pageHead('Overview', 'Which days deserve a human look, and why', 'The system watches every employee-day, raises a flag when two independent signals agree, and then explains in plain words what happened.'),
        h('div', { class: 'kpis' },
          kpi('Employees monitored', n0(k.employees)),
          kpi('Employee-days analysed', n0(k.days)),
          kpi('Flagged by both signals', n0(k.both), 'rules High and anomaly model', 'hot'),
          kpi('Flagged by one signal', n0(k.one))),
        pipelineStrip(),
        watchlist(o.watchlist)));
    });
  }

  /* =====================================================================
     INVESTIGATE
     ===================================================================== */
  function pickBest(days) {
    var rank = { High: 2, Medium: 1, Low: 0 };
    var best = days[0];
    days.forEach(function (d) {
      if (rank[d.c] > rank[best.c] || (rank[d.c] === rank[best.c] && d.s > best.s)) best = d;
    });
    return best.d;
  }

  function buildChart(days, truthDates, onPick) {
    var W = 1000, H = 200, padL = 40, padR = 12, padT = 16, padB = 26;
    var plotW = W - padL - padR, plotH = H - padT - padB;
    function t(d) { return new Date(d + 'T00:00:00').getTime(); }
    var t0 = t(days[0].d), t1 = t(days[days.length - 1].d), span = Math.max(t1 - t0, 86400000);
    function x(d) { return padL + (t(d) - t0) / span * plotW; }
    var maxN = Math.max.apply(null, days.map(function (d) { return d.n; }).concat([1]));
    var barW = Math.max(1.6, Math.min(9, plotW / days.length * 0.75));

    var svg = svgEl('svg', { viewBox: '0 0 ' + W + ' ' + H, class: 'chart', role: 'img', 'aria-label': 'Daily event counts coloured by confidence' });
    [0, 0.5, 1].forEach(function (f) {
      var y = padT + plotH - f * plotH;
      svg.appendChild(svgEl('line', { x1: padL, x2: W - padR, y1: y, y2: y, class: 'grid' }));
      var lab = svgEl('text', { x: padL - 6, y: y + 3, 'text-anchor': 'end', class: 'axis' });
      lab.textContent = Math.round(maxN * f);
      svg.appendChild(lab);
    });

    // month labels on the bottom axis
    var first = new Date(t0), cursor = new Date(first.getFullYear(), first.getMonth() + 1, 1), months = [];
    while (cursor.getTime() <= t1) { months.push(new Date(cursor.getTime())); cursor.setMonth(cursor.getMonth() + 1); }
    var every = Math.max(1, Math.ceil(months.length / 8));
    months.forEach(function (m, i) {
      if (i % every) return;
      var px = padL + (m.getTime() - t0) / span * plotW;
      var lab = svgEl('text', { x: px, y: H - 8, 'text-anchor': 'middle', class: 'axis' });
      lab.textContent = m.toLocaleDateString('en-GB', { month: 'short', year: '2-digit' });
      svg.appendChild(lab);
    });

    days.forEach(function (d) {
      var bh = Math.max(1.5, d.n / maxN * plotH);
      svg.appendChild(svgEl('rect', { x: x(d.d) - barW / 2, y: padT + plotH - bh, width: barW, height: bh, class: 'bar c-' + d.c }));
    });
    (truthDates || []).forEach(function (d) {
      if (t(d) < t0 || t(d) > t1) return;
      var cx = x(d), cy = padT - 6;
      svg.appendChild(svgEl('polygon', { points: [cx, cy - 5, cx + 5, cy, cx, cy + 5, cx - 5, cy].join(' '), class: 'truth' }));
    });
    var sel = svgEl('line', { x1: -10, x2: -10, y1: padT - 4, y2: padT + plotH, class: 'sel' });
    svg.appendChild(sel);

    var tip = h('div', { class: 'tip' });
    var wrap = h('div', { class: 'chart-wrap' }, svg, tip);

    function nearest(ev) {
      var r = svg.getBoundingClientRect();
      var sx = (ev.clientX - r.left) / r.width * W, best = null, bd = 1e9;
      days.forEach(function (d) { var dd = Math.abs(x(d.d) - sx); if (dd < bd) { bd = dd; best = d; } });
      return { day: best, px: x(best.d) / W * r.width };
    }
    svg.addEventListener('mousemove', function (ev) {
      var n = nearest(ev), d = n.day;
      tip.textContent = fmtDate(d.d) + ' \u00b7 ' + d.n + ' events \u00b7 ' + d.c + (d.a ? ' \u00b7 model: unusual' : '');
      tip.style.left = n.px + 'px'; tip.style.top = '40px'; tip.style.display = 'block';
    });
    svg.addEventListener('mouseleave', function () { tip.style.display = 'none'; });
    svg.addEventListener('click', function (ev) { onPick(nearest(ev).day.d); });

    return {
      el: wrap,
      mark: function (date) {
        var px = x(date);
        sel.setAttribute('x1', px); sel.setAttribute('x2', px);
      }
    };
  }

  function flaggedChips(days, onPick) {
    var rank = { High: 2, Medium: 1, Low: 0 };
    var list = days.filter(function (d) { return d.c !== 'Low'; });
    list.sort(function (a, b) { return rank[b.c] - rank[a.c] || b.s - a.s; });
    list = list.slice(0, 14);
    var chips = list.map(function (d) {
      return h('button', { type: 'button', class: 'daychip c-' + d.c, 'data-d': d.d, onclick: function () { onPick(d.d); } },
        h('span', { class: 'dot' }), fmtDate(d.d), h('span', { class: 'muted' }, d.c));
    });
    return { el: h('div', { class: 'daychips' }, chips.length ? chips : h('span', { class: 'muted' }, 'This employee has no flagged days.')), chips: chips };
  }

  function pageInvestigateHome(token) {
    var top = S.employees.slice(0, 8);
    view.replaceChildren(h('div', { class: 'page' },
      pageHead('Investigate', 'Pick an employee', 'Type an ID, or start with the employees who have the most flagged days.'),
      panel('Find an employee', S.employees.length + ' in the dataset', finder(true)),
      panel('Start with the riskiest', null, h('div', { class: 'daychips', style: 'margin-top:0' }, top.map(function (e) {
        return h('button', { type: 'button', class: 'daychip c-' + (e.both ? 'High' : e.one ? 'Medium' : 'Low'), onclick: function () { go(e.id); } },
          h('span', { class: 'dot' }), h('b', { class: 'mono' }, e.id), h('span', { class: 'muted' }, e.both + ' days both'));
      })))));
    return Promise.resolve();
  }

  function pageInvestigate(r, token) {
    if (!r.user) return pageInvestigateHome(token);
    if (CUR && CUR.user === r.user && CUR.root.isConnected) return selectDay(r.date, token);

    return api('/api/employee/' + encodeURIComponent(r.user)).then(function (data) {
      if (token !== S.token) return;
      var info = data.info, days = data.days;
      var truthDates = (S.reveal && S.truth && S.truth.days[info.id]) || [];

      var dayArea = h('div', { id: 'dayArea' });
      var chart = buildChart(days, truthDates, function (d) { go(info.id, d); });
      var fl = flaggedChips(days, function (d) { go(info.id, d); });

      var legend = h('div', { class: 'legend' },
        h('span', null, h('i', { style: 'background:var(--hot)' }), 'High: rules and anomaly model agree'),
        h('span', null, h('i', { style: 'background:var(--med)' }), 'Medium: one signal'),
        h('span', null, h('i', { style: 'background:var(--low)' }), 'Low'),
        truthDates.length ? h('span', null, h('i', { class: 'diamond' }), 'Day in the answer key') : null);

      var root = h('div', { class: 'page' },
        h('div', { class: 'emp-head' },
          h('div', null,
            h('div', { class: 'kicker', style: 'font:11px var(--mono);letter-spacing:.14em;text-transform:uppercase;color:var(--accent);margin-bottom:8px' }, 'Investigate'),
            h('h1', null, info.id),
            h('div', { class: 'sub' }, [info.name, info.role, info.department].filter(Boolean).join(' \u00b7 ') || 'No profile data', truthBadge(info.id))),
          h('div', { class: 'emp-stats' },
            h('div', null, h('b', null, n0(info.days)), h('span', null, 'days observed')),
            h('div', null, h('b', null, n0(info.both)), h('span', null, 'flagged by both')),
            h('div', null, h('b', null, n0(info.anomalies)), h('span', null, 'unusual to the model'))),
          finder(false)),
        panel('Activity', 'events per day, click a bar to open that day', [chart.el, legend, fl.el]),
        dayArea);

      CUR = { user: info.id, root: root, dayArea: dayArea, chart: chart, chips: fl.chips, days: days, dayToken: 0, date: null };
      view.replaceChildren(root);
      return selectDay(r.date, token);
    });
  }

  function markSelected(date) {
    CUR.chart.mark(date);
    CUR.chips.forEach(function (c) { c.classList.toggle('active', c.getAttribute('data-d') === date); });
  }

  function selectDay(date, token) {
    var known = CUR.days.some(function (d) { return d.d === date; });
    if (!date || !known) {
      date = pickBest(CUR.days);
      history.replaceState(null, '', '#/investigate/' + encodeURIComponent(CUR.user) + '/' + date);
    }
    if (CUR.date === date && CUR.dayArea.childNodes.length) return Promise.resolve();
    CUR.date = date;
    markSelected(date);
    var myToken = ++CUR.dayToken;
    var user = CUR.user;
    CUR.dayArea.replaceChildren(loadingBlock('Reading the logs of ' + fmtDate(date) + '\u2026'));

    var explainP = api('/api/explain/' + encodeURIComponent(user) + '/' + date);
    explainP.catch(function () { /* shown inside the card later */ });
    return api('/api/day/' + encodeURIComponent(user) + '/' + date).then(function (day) {
      if (myToken !== CUR.dayToken || token !== S.token) return;
      renderDay(user, date, day, explainP, myToken);
    }).catch(function (e) {
      if (myToken !== CUR.dayToken) return;
      CUR.date = null;
      CUR.dayArea.replaceChildren(h('div', { class: 'error' }, h('b', null, 'Could not open this day. '), e.message));
    });
  }

  /* ---------- the explanation card (the heart of the project) ---------- */
  function explainCard(packet) {
    var head = h('div', { class: 'ex-head' }, h('h3', null, 'Explanation'), h('span', { class: 'badge wait' }, 'writing\u2026'));
    var body = h('div', { class: 'ex-body' }, h('div', { class: 'skel' }, h('i'), h('i'), h('i'), h('i')));
    return {
      el: h('section', { class: 'panel explain' }, head, body),
      fill: function (res) {
        head.replaceChildren(h('h3', null, 'Explanation'),
          h('span', { class: 'badge' }, res.backend_used),
          res.verified ? h('span', { class: 'badge ok' }, '\u2713 verified against the logs')
            : h('span', { class: 'badge warn' }, 'not fully verified'));
        var parts = PART_ORDER.filter(function (p) { return res.parts && res.parts[p]; }).map(function (p, i) {
          return h('div', { class: 'part' + (i === 0 ? ' lead' : '') }, h('h4', null, p), h('p', null, res.parts[p]));
        });
        var kids = parts.length ? parts : [h('p', null, res.text)];
        if (res.note) kids.push(h('div', { class: 'ex-note' }, res.note));
        if (res.unsupported && res.unsupported.length) kids.push(h('div', { class: 'ex-note' }, 'Not found in the evidence: ' + res.unsupported.join(', ')));
        kids.push(h('details', { class: 'raw' }, h('summary', null, 'What the model was given (the evidence packet)'), h('pre', null, JSON.stringify(packet, null, 2))));
        body.replaceChildren.apply(body, kids);          // replaceChildren does not flatten arrays, so we pass them one by one
      },
      fail: function (msg) {
        head.replaceChildren(h('h3', null, 'Explanation'), h('span', { class: 'badge warn' }, 'unavailable'));
        body.replaceChildren(h('p', { class: 'muted' }, 'The explanation could not be produced: ' + msg));
      }
    };
  }

  function signalsPanel(p) {
    var f = p.flags;
    var rows = [
      h('div', { class: 'sig-row' }, h('span', { class: 'k' }, 'Confidence'), h('span', { class: 'val' }, pips(f.confidence), h('span', { class: 'lvl-text ' + f.confidence }, f.confidence))),
      h('div', { class: 'sig-row' }, h('span', { class: 'k' }, 'Rules'), h('span', { class: 'val' }, h('span', { class: 'lvl-text ' + f.rule_level }, f.rule_level), h('span', { class: 'muted mono' }, f.rule_score + '/100'))),
      h('div', { class: 'sig-row' }, h('span', { class: 'k' }, 'Anomaly model'), h('span', { class: 'val' }, h('span', { class: f.forest_anomaly ? 'lvl-text High' : 'muted' }, f.forest_anomaly ? 'Unusual' : 'Normal'), h('span', { class: 'muted mono' }, f.forest_score.toFixed(3))))
    ];

    var devs;
    if (p.own_baseline_days < 10) devs = h('p', { class: 'muted' }, 'Too little history (' + p.own_baseline_days + ' other days) to compare with his own normal.');
    else if (!p.deviations.length) devs = h('p', { class: 'muted' }, 'Nothing differs much from his own usual day.');
    else devs = p.deviations.map(function (d) {
      var hours = d.name === 'first_hour' || d.name === 'last_hour';
      var today = hours ? hhmm(d.today) : d.today, usual = d.own_median === null ? 'n/a' : (hours ? hhmm(d.own_median) : d.own_median);
      var width = Math.min(100, Math.round(18 * Math.sqrt(Math.abs(d.vs_self))));
      return h('div', { class: 'dev' },
        h('div', { class: 'line' }, h('span', null, DEV_LABEL[d.name] || d.name), h('span', null, today + ' vs usual ' + usual)),
        h('div', { class: 'track' }, h('i', { style: 'width:' + width + '%' })));
    });

    var counts = SRC_ORDER.map(function (s) { return h('div', null, h('b', null, p.counts[s] || 0), h('span', null, SRC_LABEL[s])); });

    return h('section', { class: 'panel' },
      h('div', { class: 'p-head' }, h('h3', null, 'Signals'), h('span', null, 'two independent opinions')),
      h('div', { class: 'p-body' },
        rows,
        h('div', { class: 'sub-h' }, 'Rules that fired'),
        f.rule_reasons.length ? f.rule_reasons.map(function (r) { return h('span', { class: 'chip rule' }, r); }) : h('p', { class: 'muted', style: 'margin:0' }, 'None'),
        h('div', { class: 'sub-h' }, 'Compared with his own normal'), devs,
        h('div', { class: 'sub-h' }, 'Events by source'), h('div', { class: 'counts' }, counts)));
  }

  function timelinePanel(day) {
    var events = day.events, active = {}, onlyRisk = false;
    var perSource = {};
    events.forEach(function (e) { perSource[e.src] = (perSource[e.src] || 0) + 1; active[e.src] = true; });
    var tbody = h('tbody'), note = h('span', null);

    function row(e) {
      return h('tr', { class: 'lvl-' + e.lvl },
        h('td', { class: 't' }, e.t),
        h('td', null, h('span', { class: 'src ' + e.src }, SRC_LABEL[e.src] || e.src)),
        h('td', { class: 'det' }, e.type + (e.det ? ' \u00b7 ' + e.det : ''),
          e.ext ? h('span', { class: 'why' }, 'flagged as sent outside the company') : null,
          e.why.length ? h('span', { class: 'why' }, e.why.join('; ')) : null),
        h('td', { class: 'num' }, e.score > 0 ? h('span', { class: 'risk ' + e.lvl }, '+' + e.score) : h('span', { class: 'risk Low' }, '0')));
    }
    function draw() {
      var shown = events.filter(function (e) { return active[e.src] && (!onlyRisk || e.score > 0); });
      tbody.replaceChildren.apply(tbody, shown.map(row));
      note.textContent = shown.length + ' shown' + (day.total_events > events.length ? ' \u00b7 first ' + events.length + ' of ' + day.total_events + ' events loaded' : '');
    }
    var chips = SRC_ORDER.filter(function (s) { return perSource[s]; }).map(function (s) {
      var c = h('button', { type: 'button', class: 'fchip on' }, SRC_LABEL[s] + ' ' + perSource[s]);
      c.addEventListener('click', function () { active[s] = !active[s]; c.classList.toggle('on', active[s]); draw(); });
      return c;
    });
    var risky = h('button', { type: 'button', class: 'fchip' }, 'Only events that scored risk');
    risky.addEventListener('click', function () { onlyRisk = !onlyRisk; risky.classList.toggle('on', onlyRisk); draw(); });
    draw();

    return h('section', { class: 'panel' },
      h('div', { class: 'p-head' }, h('h3', null, 'Reconstructed timeline'), note),
      h('div', { class: 'filters' }, chips, risky),
      h('div', { class: 'tl-scroll' }, h('table', { class: 'tl' },
        h('thead', null, h('tr', null, h('th', null, 'Time'), h('th', null, 'Source'), h('th', null, 'Event'), h('th', { class: 'num' }, 'Risk points'))),
        tbody)));
  }

  function renderDay(user, date, day, explainP, myToken) {
    var card = explainCard(day.packet);
    CUR.dayArea.replaceChildren(
      h('div', { class: 'day-title' }, h('h2', null, fmtDate(date)),
        h('span', { class: 'muted' }, 'Event numbers ' + (day.events.length ? day.events[0].id + ' to ' + day.events[day.events.length - 1].id : 'none') + ' in the timeline')),
      h('div', { class: 'cols' }, card.el, signalsPanel(day.packet)),
      timelinePanel(day));
    explainP.then(function (res) {
      if (myToken !== CUR.dayToken) return;
      card.fill(res);
      refreshStatus();
    }).catch(function (e) {
      if (myToken !== CUR.dayToken) return;
      card.fail(e.message);
    });
  }

  /* =====================================================================
     VALIDATION and ABOUT
     ===================================================================== */
  function pageValidation(token) {
    return api('/api/validation').then(function (v) {
      if (token !== S.token) return;
      var content = v.text
        ? h('pre', { class: 'report' }, v.text)
        : h('div', { class: 'empty' }, 'No coverage report found yet. Run  python evaluate_subset.py  once, then reload this page.');
      view.replaceChildren(h('div', { class: 'page' },
        pageHead('Validation', 'How well does it find the malicious days?', 'The official CERT answer key is used here to grade the tool. The tool itself never sees it.'),
        panel('Coverage report', 'from reports/coverage_summary.txt', content),
        panel('How to read it', null, h('div', { class: 'prose' },
          h('p', null, 'A is the project design: a day is flagged only when the rules say High and the anomaly model agrees. B uses softer rules. C uses the anomaly model alone.'),
          h('p', null, 'At the employee level, K is how many flagged days it takes to flag a person. A higher K means fewer false alarms and fewer people caught.'),
          h('p', null, 'The anomaly model was trained on the same population it is graded on (no labels were used), and malicious users are a larger share of this demo than of the full dataset, so real-life precision would be lower.')))));
    });
  }

  function pageAbout() {
    view.replaceChildren(h('div', { class: 'page' },
      pageHead('About', 'What this system does, and what it does not', null),
      panel('The idea', null, h('div', { class: 'prose' },
        h('p', null, 'Security tools collect millions of log lines. Analysts still have to work out what happened. This project closes that gap: it finds the days worth a look, rebuilds the sequence of events, and writes a short explanation that points at the actual evidence.'),
        h('h3', null, 'Two independent signals'),
        h('p', null, 'A checklist of rules (after-hours work, USB use, suspicious sites, outside email) is fully explainable but only finds what we thought of. An Isolation Forest, trained without labels, finds days unlike the rest but cannot say why. A day is flagged with High confidence when both agree.'),
        h('h3', null, 'The explanation layer'),
        h('p', null, 'A small language model fine-tuned for this task runs on the local machine, so log data never leaves it. It receives a compact evidence packet, not the raw logs. Every number, time, website and employee ID in its answer is checked against that packet. If the check fails, or the model is not running, a rule-based writer produces the text instead.'))),
      panel('Honest limits', null, h('div', { class: 'prose' }, h('ul', null,
        h('li', null, 'A flag is a pattern worth reviewing, not proof of intent. The explanations describe behaviour and never accuse.'),
        h('li', null, 'The Isolation Forest cannot say which feature made a day unusual. The "compared with his own normal" bars are context, not the model\u2019s reasoning.'),
        h('li', null, 'Detection is weaker for some insider scenarios; the Validation page shows the numbers per scenario.'),
        h('li', null, 'The data is the synthetic CERT r4.2 dataset. Results on real company logs would differ.'),
        h('li', null, 'The outside-email rule can fire on a recipient that is not shown in the log text (for example cc or bcc). The explanation says so instead of guessing.'))))));
    return Promise.resolve();
  }

  /* =====================================================================
     router, status, theme
     ===================================================================== */
  function parseHash() {
    var parts = location.hash.replace(/^#\/?/, '').split('/').filter(Boolean);
    return { page: parts[0] || 'overview', user: parts[1] ? decodeURIComponent(parts[1]).toUpperCase() : null, date: parts[2] || null };
  }

  function route() {
    var r = parseHash();
    var token = ++S.token;
    Array.prototype.forEach.call(document.querySelectorAll('#nav a'), function (a) { a.classList.toggle('on', a.getAttribute('data-r') === r.page); });
    var sameEmployee = r.page === 'investigate' && r.user && CUR && CUR.user === r.user && CUR.root.isConnected;
    if (!sameEmployee) { view.replaceChildren(loadingBlock()); window.scrollTo(0, 0); }

    var job;
    if (r.page === 'overview') job = pageOverview(token);
    else if (r.page === 'investigate') job = pageInvestigate(r, token);
    else if (r.page === 'validation') job = pageValidation(token);
    else if (r.page === 'about') job = pageAbout();
    else { location.hash = '#/overview'; return; }
    job.catch(function (e) { if (token === S.token) view.replaceChildren(errorBlock(e.message)); });
  }

  function refreshStatus() {
    api('/api/status').then(function (s) {
      var el = document.getElementById('engine');
      var e = s.explain;
      if (e.local_ready) { el.className = 'engine ready'; el.textContent = 'Explainer: local model "' + e.model + '" is running'; }
      else { el.className = 'engine fallback'; el.textContent = 'Explainer: rule-based writer (local model not running)'; }
    }).catch(function () { /* the next call will try again */ });
  }

  document.getElementById('reveal').addEventListener('change', function (ev) {
    S.reveal = ev.target.checked;
    var ready = S.truth ? Promise.resolve() : api('/api/truth').then(function (t) { S.truth = t; }).catch(function () { S.truth = { available: false, insiders: {}, days: {} }; });
    ready.then(function () {
      if (S.reveal && !S.truth.available) toast('The answer-key files were not found in data/demo.');
      CUR = null;
      route();
    });
  });

  document.getElementById('theme').addEventListener('click', function () {
    var root = document.documentElement;
    var next = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    root.setAttribute('data-theme', next);
    try { localStorage.setItem('theme', next); } catch (e) { /* private mode: ignore */ }
  });
  try { var saved = localStorage.getItem('theme'); if (saved) document.documentElement.setAttribute('data-theme', saved); } catch (e) { /* ignore */ }

  window.addEventListener('hashchange', route);

  api('/api/employees').then(function (list) {
    S.employees = list;
    var dl = document.getElementById('emp-list');
    list.forEach(function (e) { dl.appendChild(h('option', { value: e.id }, e.role || '')); });
  }).catch(function () { /* the pages show their own errors */ }).then(function () {
    refreshStatus();
    route();
  });
})();
