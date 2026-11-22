"""Fill the benchmark Setup and Results sections of main.tex from results/bench.

Tables and plot data are read from the files written by aggregate.py, so every number in
the tables and figures comes from the run files. Tokens in the template:
  <<TAB:name>>         body of results/bench/name.tex
  <<CURVE:env:method>> 'x y' rows of the validation learning curve (mean over seeds)
  <<SWEEP:env:method>> 'x y' rows of the loss sweep (mean over seeds)
  <<FTAB:dir:name>>    table 'name' from the sibling results directory 'dir' (follow-up studies)

Usage: python make_sections.py ../../../main.tex ../../../results/bench template.tex
Replaces the line '%%BENCH_SETUP_AND_RESULTS%%' (or the two placeholders
'%%BENCH_SETUP%%' / '%%BENCH_RESULTS%%') with the rendered template.
"""
import os
import re
import sys

main_tex, res, tpl = sys.argv[1], sys.argv[2], sys.argv[3]


def _cells(name):
    out = []
    for ln in open(os.path.join(res, name + ".tex"), encoding="utf-8").read().split("\n"):
        ln = ln.strip()
        if ln and ln != r"\midrule":
            out.append([c.strip() for c in ln.rstrip("\\").strip().split(" & ")])
    return out


def joint(kind):
    """Merge the TJ and PP versions of a table side by side, keyed by the leading column(s)."""
    nkey = 2 if kind == "modes" else 1
    tj, pp = _cells(f"tab_{kind}_tj"), _cells(f"tab_{kind}_pp")
    npp = len(pp[0]) - nkey
    ppd = {tuple(r[:nkey]): r[nkey:] for r in pp}
    lines = []
    groups = {"clean": "Clean", "comp": "Compound", "held": "Held-out"}
    for r in tj:
        k = tuple(r[:nkey])
        row = r + ppd.get(k, ["--"] * npp)
        if kind == "modes":
            row[1] = groups.get(row[1], row[1])
        lines.append(" & ".join(row) + r" \\")
    return "\n".join(lines)


def compact(s):
    """Test cells: '$p$=0.012, $g$=+1.3' -> '0.012; +1.3' (format explained in the caption)."""
    return re.sub(r"\$p\$=([0-9.]+), \$g\$=([+-]?[0-9.]+)", r"\1; \2", s)


def _rule(s):
    """Separate the baselines from RiCoR and the bounds, as in the generated main tables."""
    return s.replace("\n" + r"\method{} & ", "\n" + r"\midrule" + "\n" + r"\method{} & ", 1)


def tab(name):
    if name == "tab_tests_tj_nocvar":  # columns: succ x4, comp cost, comp cvar, held cost, held cvar
        return compact("\n".join(" & ".join(r[:5] + [r[5], r[7]]) + r" \\" for r in _cells("tab_tests_tj")))
    if name == "tab_tests_pp":
        return compact(open(os.path.join(res, name + ".tex"), encoding="utf-8").read().rstrip("\n"))
    if name == "tab_main_tj_succ":
        return "\n".join(" & ".join(r[:5]) + r" \\" for r in _cells("tab_main_tj"))
    if name == "tab_main_tj_cost":
        return "\n".join(" & ".join(r[:1] + r[5:9]) + r" \\" for r in _cells("tab_main_tj"))
    if name == "tab_conv_pp_pad":
        return "\n".join(" & ".join(r + ["--"] * 3) + r" \\" for r in _cells("tab_conv_pp"))
    if name == "tab_main_pp_conv":  # follow-up: convergence count + capture rate per group
        conv = {r[0]: r[1] for r in _cells("tab_conv_pp")}
        return _rule("\n".join(" & ".join([r[0], conv[r[0]]] + r[1:5]) + r" \\" for r in _cells("tab_main_pp")))
    if name == "tab_tj_followup":  # follow-up: means only, with multiplier and training CVaR
        conv = {r[0]: r for r in _cells("tab_conv_tj")}
        out = []
        for r in _cells("tab_main_tj"):
            cv = conv[r[0]]
            means = [re.match(r"\\ci\{([^}]*)\}", c).group(1) for c in r[1:5] + [r[5], r[7]]]
            out.append(" & ".join([r[0], cv[1], cv[4], cv[6]] + means) + r" \\")
        return _rule("\n".join(out))
    if name.endswith("_joint"):
        return joint(name[4:-6])
    return open(os.path.join(res, name + ".tex"), encoding="utf-8").read().rstrip("\n")


def rows(fn, xi=0, yi=1):
    out = []
    for ln in open(os.path.join(res, fn), encoding="utf-8").read().split("\n")[1:]:
        if ln.strip():
            v = ln.split()
            out.append(f"{v[xi]} {v[yi]}")
    return "x y\n" + "\n".join(out)


def other(d, name):
    """Table from a sibling results directory (follow-up studies), e.g. <<FTAB:bench_pp_long:tab_tests_pp>>."""
    global res
    keep = res
    res = os.path.join(os.path.dirname(os.path.normpath(keep)), d)
    try:
        return tab(name)
    finally:
        res = keep


def render(t):
    t = re.sub(r"<<FTAB:([a-z_0-9]+):([a-z_0-9]+)>>", lambda m: other(m.group(1), m.group(2)), t)
    t = re.sub(r"<<TAB:([a-z_]+)>>", lambda m: tab(m.group(1)), t)
    t = re.sub(r"<<CURVE:([a-z]+):([a-z_]+)>>", lambda m: rows(f"curve_{m.group(1)}_{m.group(2)}.dat"), t)
    t = re.sub(r"<<SWEEP:([a-z]+):([a-z_]+)>>", lambda m: rows(f"sweep_{m.group(1)}_{m.group(2)}.dat"), t)
    assert "<<" not in t, t[t.index("<<"):t.index("<<") + 60]
    return t


body = render(open(tpl, encoding="utf-8").read()).rstrip("\n")
src = open(main_tex, encoding="utf-8").read()
if "%%BENCH_SETUP_AND_RESULTS%%" in src:
    src = src.replace("%%BENCH_SETUP_AND_RESULTS%%", body)
elif "%%BENCH_SETUP%%\n\n%%BENCH_RESULTS%%" in src:
    src = src.replace("%%BENCH_SETUP%%\n\n%%BENCH_RESULTS%%", body)
else:  # re-render: replace the previously generated block
    a = src.index("\\section{Experimental Setup}\n\\label{sec:bsetup}")
    b = src.index("\\section{Discussion}")
    src = src[:a] + body + "\n\n" + src[b:]
open(main_tex, "w", encoding="utf-8").write(src)
print("ok", len(body.split("\n")), "lines")
