#!/usr/bin/env python3
"""Componenti HTML riutilizzabili per rendere i blocchi della guida."""
import html as _h
import re


def esc(t):
    return _h.escape(str(t), quote=False)


# ---------------------------------------------------------------- primitivi

def panel(inner, cls='', cap=None):
    c = f' {cls}' if cls else ''
    f = f'<div class="cap">{cap}</div>' if cap else ''
    return f'<div class="panel{c}">{inner}{f}</div>'


def vectable(rows, head=None, hi=None, cls=''):
    """Tabella di vettori/numeri: prima colonna etichetta, resto numeri."""
    hi = hi or set()
    o = [f'<table class="vt {cls}">']
    if head:
        o.append('<thead><tr>' + ''.join(
            f'<th{" class=num" if k else ""}>{esc(c)}</th>'
            for k, c in enumerate(head)) + '</tr></thead>')
    o.append('<tbody>')
    for i, r in enumerate(rows):
        rc = ' class="hi"' if i in hi else ''
        o.append(f'<tr{rc}>' + ''.join(
            f'<td{" class=num" if k else " class=lab"}>{c}</td>'
            for k, c in enumerate(r)) + '</tr>')
    o.append('</tbody></table>')
    return ''.join(o)


def bars(rows, maxv=None, unit='', cls=''):
    """rows = [(label, value, extra_html_or_None)]"""
    vals = [r[1] for r in rows]
    mx = maxv or (max(vals) if vals else 1)
    o = [f'<div class="bars {cls}">']
    for r in rows:
        lab, v = r[0], r[1]
        extra = r[2] if len(r) > 2 else ''
        w = 100 * v / mx if mx else 0
        o.append(
            f'<div class="bar-row"><span class="bl">{lab}</span>'
            f'<span class="btrack"><span class="bfill" style="width:{w:.1f}%"></span></span>'
            f'<span class="bv">{v:.3f}{unit}</span>{extra}</div>')
    o.append('</div>')
    return ''.join(o)


def flow(items, cls=''):
    """Catena orizzontale con frecce. items = [(testo, sub, classe)]"""
    o = [f'<div class="flow {cls}">']
    for k, it in enumerate(items):
        t = it[0]
        sub = it[1] if len(it) > 1 else None
        c = it[2] if len(it) > 2 else ''
        if k:
            o.append('<span class="fa">&rarr;</span>')
        s = f'<span class="fs">{sub}</span>' if sub else ''
        o.append(f'<span class="fb {c}"><span class="ft">{t}</span>{s}</span>')
    o.append('</div>')
    return ''.join(o)


def steps(items, cls=''):
    """Catena verticale numerata con frecce."""
    o = [f'<div class="vflow {cls}">']
    for k, it in enumerate(items):
        t = it[0]
        sub = it[1] if len(it) > 1 else None
        c = it[2] if len(it) > 2 else ''
        if k:
            o.append('<div class="va">&darr;</div>')
        s = f'<div class="vs">{sub}</div>' if sub else ''
        o.append(f'<div class="vb {c}"><div class="vt">{t}</div>{s}</div>')
    o.append('</div>')
    return ''.join(o)


def matrix(rows, cols, cells, cap=None, note=None):
    """Matrice con intestazioni. cells[i][j] = (testo, classe)."""
    o = ['<table class="mx">']
    o.append('<thead><tr><th></th>' +
             ''.join(f'<th>{esc(c)}</th>' for c in cols) + '</tr></thead><tbody>')
    for i, rname in enumerate(rows):
        o.append(f'<tr><th class="rh">{esc(rname)}</th>')
        for j in range(len(cols)):
            txt, cl = cells[i][j]
            o.append(f'<td class="mc {cl}">{txt}</td>')
        o.append('</tr>')
    o.append('</tbody></table>')
    r = ''.join(o)
    if note:
        r += f'<div class="mnote">{note}</div>'
    return r


def kv(pairs, cls=''):
    """Lista chiave→valore allineata."""
    o = [f'<div class="kv {cls}">']
    for k, v in pairs:
        o.append(f'<div class="kvr"><span class="kvk">{k}</span>'
                 f'<span class="kvv">{v}</span></div>')
    o.append('</div>')
    return ''.join(o)


def calc(lines, cls=''):
    """Calcolo passo-passo: ogni riga (espressione, risultato)."""
    o = [f'<table class="calc {cls}"><tbody>']
    for ln in lines:
        if isinstance(ln, str):
            o.append(f'<tr><td colspan="2" class="cnote">{ln}</td></tr>')
        else:
            expr, res = ln[0], ln[1]
            cl = ln[2] if len(ln) > 2 else ''
            o.append(f'<tr class="{cl}"><td class="cex">{expr}</td>'
                     f'<td class="cres">{res}</td></tr>')
    o.append('</tbody></table>')
    return ''.join(o)


def stack(layers, cls=''):
    """Pila di riquadri (per shapes/tensori)."""
    o = [f'<div class="tstack {cls}">']
    for L in layers:
        name = L[0]
        shape = L[1] if len(L) > 1 else ''
        note = L[2] if len(L) > 2 else ''
        c = L[3] if len(L) > 3 else ''
        o.append(f'<div class="tsr {c}"><span class="tsn">{name}</span>'
                 f'<span class="tss">{shape}</span>'
                 f'<span class="tsx">{note}</span></div>')
    o.append('</div>')
    return ''.join(o)


def legend(items):
    o = ['<div class="legend">']
    for lab, cl in items:
        o.append(f'<span class="lgi"><span class="lgs {cl}"></span>{lab}</span>')
    o.append('</div>')
    return ''.join(o)


CSS = """
/* ---------- pannelli ---------- */
.panel{background:var(--card);border:1px solid var(--line);border-radius:10px;
  padding:16px 18px;margin:1.5em 0}
.panel .cap{margin-top:12px;padding-top:10px;border-top:1px solid var(--line);
  font-size:.83rem;color:var(--mut);font-family:system-ui,sans-serif;line-height:1.5}
/* ---------- tabelle di vettori ---------- */
table.vt{border-collapse:collapse;width:100%;
  font:12.5px/1.5 ui-monospace,"SF Mono",Menlo,monospace;margin:0}
table.vt th{background:transparent;border-bottom:1px solid var(--line);
  padding:5px 9px;font-size:11px;font-weight:600;color:var(--mut);
  font-family:system-ui,sans-serif;letter-spacing:.02em;text-align:left}
table.vt th.num,table.vt td.num{text-align:right;font-variant-numeric:tabular-nums}
table.vt td{padding:4px 9px;border-bottom:1px solid var(--line)}
table.vt td.lab{color:var(--acc);font-weight:600;white-space:nowrap}
table.vt tbody tr:last-child td{border-bottom:none}
table.vt tr.hi td{background:var(--acc-bg)}
table.vt tr.hi td.lab{color:var(--ink)}
/* ---------- barre ---------- */
.bars{font-family:system-ui,sans-serif;font-size:12.5px}
.bar-row{display:flex;align-items:center;gap:9px;margin:3px 0}
.bl{width:82px;flex:none;text-align:right;color:var(--acc);font-weight:600;
  font-family:ui-monospace,Menlo,monospace;font-size:12px}
.btrack{flex:1;height:15px;background:var(--dim-bg);border-radius:3px;overflow:hidden}
.bfill{display:block;height:100%;background:var(--acc);border-radius:3px}
.bv{width:56px;flex:none;text-align:right;font-variant-numeric:tabular-nums;
  font-family:ui-monospace,Menlo,monospace;font-size:11.5px;color:var(--mut)}
.bnote{margin-left:8px;font-size:11px;color:var(--mut);font-style:italic}
/* ---------- flow orizzontale ---------- */
.flow{display:flex;align-items:center;flex-wrap:wrap;gap:5px;
  font-family:system-ui,sans-serif;justify-content:center}
.fb{display:inline-flex;flex-direction:column;align-items:center;
  padding:7px 13px;border-radius:7px;border:1.5px solid var(--line);
  background:var(--dim-bg);min-width:60px}
.fb.acc{background:var(--acc-bg);border-color:var(--acc)}
.fb.warm{background:var(--warm-bg);border-color:var(--warm)}
.fb.soft{background:var(--soft-bg);border-color:var(--soft)}
.ft{font-size:13px;font-weight:600;white-space:nowrap}
.fs{font-size:10.5px;color:var(--mut);margin-top:2px;white-space:nowrap}
.fa{color:var(--mut);font-size:16px;flex:none}
/* ---------- flow verticale ---------- */
.vflow{display:flex;flex-direction:column;align-items:center;
  font-family:system-ui,sans-serif;gap:0}
.vb{padding:8px 16px;border-radius:7px;border:1.5px solid var(--line);
  background:var(--dim-bg);text-align:center;min-width:220px}
.vb.acc{background:var(--acc-bg);border-color:var(--acc)}
.vb.warm{background:var(--warm-bg);border-color:var(--warm)}
.vb.soft{background:var(--soft-bg);border-color:var(--soft)}
.vb.dash{border-style:dashed;background:transparent}
.vt{font-size:13px;font-weight:600}
.vs{font-size:10.5px;color:var(--mut);margin-top:2px}
.va{color:var(--mut);font-size:15px;line-height:1.1;margin:3px 0}
/* ---------- matrice ---------- */
table.mx{border-collapse:collapse;margin:0 auto;
  font:12px/1 ui-monospace,Menlo,monospace}
table.mx th{padding:5px 8px;font-size:11px;font-weight:600;color:var(--mut);
  font-family:system-ui,sans-serif;background:transparent;border:none}
table.mx th.rh{text-align:right;color:var(--acc);
  font-family:ui-monospace,Menlo,monospace;font-size:11.5px}
table.mx td.mc{padding:6px 10px;text-align:center;border:1px solid var(--line);
  font-variant-numeric:tabular-nums;min-width:52px}
td.mc.on{background:var(--acc-bg)}
td.mc.off{background:transparent;color:var(--line)}
td.mc.diag{background:var(--acc-bg);font-weight:700}
td.mc.pick{background:var(--warm-bg);color:var(--warm);font-weight:700}
.mnote{text-align:center;font-size:11px;color:var(--mut);margin-top:9px;
  font-family:system-ui,sans-serif}
/* ---------- key/value ---------- */
.kv{font:12.5px/1.6 ui-monospace,Menlo,monospace}
.kvr{display:flex;justify-content:space-between;gap:16px;padding:3px 0;
  border-bottom:1px dotted var(--line)}
.kvr:last-child{border-bottom:none}
.kvk{color:var(--mut)}
.kvv{font-variant-numeric:tabular-nums;text-align:right;white-space:nowrap}
/* ---------- calcoli ---------- */
table.calc{border-collapse:collapse;width:100%;
  font:12.5px/1.6 ui-monospace,Menlo,monospace}
table.calc td{padding:3px 0;vertical-align:baseline}
td.cex{color:var(--mut);padding-right:16px}
td.cres{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;
  font-weight:600}
tr.hl td.cres{color:var(--acc)}
tr.hl td.cex{color:var(--ink)}
td.cnote{padding:7px 0 3px;color:var(--mut);font-family:system-ui,sans-serif;
  font-size:11.5px;font-style:italic;border-top:1px solid var(--line)}
table.calc tr:first-child td.cnote{border-top:none;padding-top:0}
/* ---------- stack tensori ---------- */
.tstack{display:flex;flex-direction:column;gap:2px;font-family:system-ui,sans-serif}
.tsr{display:flex;align-items:center;gap:12px;padding:6px 12px;border-radius:5px;
  background:var(--dim-bg);border-left:3px solid var(--line)}
.tsr.acc{background:var(--acc-bg);border-left-color:var(--acc)}
.tsr.warm{background:var(--warm-bg);border-left-color:var(--warm)}
.tsr.soft{background:var(--soft-bg);border-left-color:var(--soft)}
.tsn{flex:1;font-size:12.5px;font-weight:600}
.tss{font:11.5px ui-monospace,Menlo,monospace;color:var(--soft);
  min-width:88px;text-align:right}
.tsx{font-size:10.5px;color:var(--mut);min-width:120px;text-align:right}
/* ---------- legenda ---------- */
.legend{display:flex;gap:18px;flex-wrap:wrap;justify-content:center;
  margin-top:12px;font-size:11px;color:var(--mut);font-family:system-ui,sans-serif}
.lgi{display:inline-flex;align-items:center;gap:6px}
.lgs{width:15px;height:9px;border-radius:2px;border:1px solid var(--line);
  display:inline-block}
.lgs.acc{background:var(--acc-bg);border-color:var(--acc)}
.lgs.warm{background:var(--warm-bg);border-color:var(--warm)}
.lgs.dim{background:var(--dim-bg)}
@media(max-width:640px){
  .bl{width:64px}.bv{width:48px}
  .tsx{display:none}
  table.mx{font-size:10.5px}
  table.mx td.mc{padding:4px 6px;min-width:40px}
  .flow{gap:3px}.fb{padding:5px 9px}
}
"""
