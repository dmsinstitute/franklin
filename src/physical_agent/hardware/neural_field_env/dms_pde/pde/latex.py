"""LaTeX and ASCII → restricted PDE arithmetic.

Not a TeX engine. Common analysis notation is rewritten into the whitelist
language (``lap``, ``**``, ``matmul``, field names). Unknown macros are
refused rather than executed.
"""

from __future__ import annotations

import re

from ...types import FieldEnvError

_GREEK = {
    "alpha": "alpha",
    "beta": "beta",
    "gamma": "gamma",
    "delta": "delta",
    "epsilon": "epsilon",
    "varepsilon": "epsilon",
    "zeta": "zeta",
    "eta": "eta",
    "theta": "theta",
    "iota": "iota",
    "kappa": "kappa",
    "lambda": "lam",
    "mu": "mu",
    "nu": "nu",
    "xi": "xi",
    "pi": "pi",
    "rho": "rho",
    "sigma": "sigma",
    "tau": "tau",
    "phi": "phi",
    "varphi": "phi",
    "chi": "chi",
    "psi": "psi",
    "omega": "omega",
    "Gamma": "Gamma",
    "Theta": "Theta",
    "Lambda": "Lam",
    "Sigma": "Sigma",
    "Phi": "Phi",
    "Psi": "Psi",
    "Omega": "Omega",
}

_FUNS = (
    "tanh", "sinh", "cosh", "exp", "log", "ln", "sin", "cos", "tan",
    "abs", "sqrt", "max", "min", "clip", "relu", "sigmoid", "sign",
    "outer", "roll", "matmul", "lap",
)

_FUNC_RENAME = {"ln": "log", "max": "maximum", "min": "minimum"}

_FORBIDDEN_MACROS = (
    "input", "include", "write", "open", "catcode", "csname",
    "import", "eval", "def", "let", "special",
)

_MAX_FRAC = 40


def _replace_frac(src: str) -> str:
    key = r"\frac"
    i = src.find(key)
    if i < 0:
        return src
    rest = src[i + len(key):].lstrip()
    if not rest.startswith("{"):
        raise FieldEnvError("pde_latex", r"\frac needs two {..}{..} groups")
    a, n1 = _brace_group(rest)
    rest2 = rest[n1:].lstrip()
    if not rest2.startswith("{"):
        raise FieldEnvError("pde_latex", r"\frac needs a denominator {..}")
    b, n2 = _brace_group(rest2)
    return src[:i] + f"(({a})/({b}))" + rest2[n2:]


def _brace_group(src: str) -> tuple[str, int]:
    if not src.startswith("{"):
        raise FieldEnvError("pde_latex", "expected {group}")
    depth = 0
    for i, ch in enumerate(src):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[1:i], i + 1
    raise FieldEnvError("pde_latex", "unbalanced { }")


def _strip_env(src: str) -> str:
    s = src.replace("\r\n", "\n").replace("\r", "\n")
    for wrap in ("$$", "$", r"\[", r"\]", r"\(", r"\)"):
        s = s.replace(wrap, "")
    s = re.sub(r"\\begin\{[^}]+\}", "", s)
    s = re.sub(r"\\end\{[^}]+\}", "", s)
    s = s.replace("&", "")
    s = s.replace(r"\\", "\n")
    return s


def _unicode_to_tex(src: str) -> str:
    s = src
    s = s.replace("∂_t", r"\partial_t").replace("∂t", r"\partial_t")
    s = s.replace("∂²", r"\partial^{2}").replace("∇²", r"\nabla^2")
    s = s.replace("∇^2", r"\nabla^2").replace("∇", r"\nabla")
    return s


def _normalize_dt(text: str) -> str:
    text = _unicode_to_tex(text)
    text = re.sub(
        r"\\frac\{\s*\\partial\s*\^\s*\{?2\}?\s*([a-zA-Z][a-zA-Z0-9_]*)\s*\}\{\s*\\partial\s*t\s*\^\s*\{?2\}?\s*\}",
        r"\\partial_t^{2} \1",
        text,
    )
    text = re.sub(
        r"\\frac\{\s*\\partial\s*([a-zA-Z][a-zA-Z0-9_]*)\s*\}\{\s*\\partial\s*t\s*\}",
        r"\\partial_t \1",
        text,
    )
    text = re.sub(
        r"d\s*\^\s*\{?2\}?\s*([a-zA-Z][a-zA-Z0-9_]*)\s*/\s*d\s*t\s*\^\s*\{?2\}?",
        r"\\partial_t^{2} \1",
        text,
    )
    return text


def latex_rhs_to_ascii(src: str, *, allowed_calls: frozenset[str]) -> str:
    s = src.strip()
    low = s.lower()
    for bad in _FORBIDDEN_MACROS:
        if re.search(r"\\" + bad + r"(?![a-zA-Z])", low):
            raise FieldEnvError("pde_latex_forbidden", f"LaTeX macro \\{bad} is not allowed")
    s = re.sub(r"\\(left|right|big|Big|bigg|Bigg)\b", "", s)
    s = re.sub(r"\\[,:;! ]", "", s)
    s = s.replace(r"\cdot", "*").replace(r"\times", "*").replace(r"\ast", "*")
    s = s.replace(r"\div", "/")
    s = s.replace(r"\circ", "*")
    for _ in range(_MAX_FRAC):
        nxt = _replace_frac(s)
        if nxt == s:
            break
        s = nxt
    else:
        raise FieldEnvError("pde_latex", r"too many \frac groups")
    s = re.sub(r"\\sqrt\s*\{([^{}]+)\}", r"sqrt(\1)", s)
    s = re.sub(r"\\sqrt\s+([a-zA-Z][a-zA-Z0-9]*)", r"sqrt(\1)", s)
    s = re.sub(r"([a-zA-Z][a-zA-Z0-9]*)\s*\^\s*\{?\s*\\?top\s*\}?", r"\1.T", s)
    s = re.sub(r"([a-zA-Z][a-zA-Z0-9]*)\s*\^\s*\{?\s*T\s*\}?", r"\1.T", s)
    s = re.sub(r"\\nabla\s*\^\s*\{?2\}?\s*\{?([a-zA-Z][a-zA-Z0-9]*)\}?", r"lap(\1)", s)
    s = re.sub(r"\\Delta\s*\{?([a-zA-Z][a-zA-Z0-9]*)\}?", r"lap(\1)", s)
    s = re.sub(r"\\nabla\s*\{?([a-zA-Z][a-zA-Z0-9]*)\}?", r"d_dx(\1)", s)
    s = re.sub(r"\\mathrm\{lap\}", "lap", s)
    s = re.sub(r"\\operatorname\{([^}]+)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]+)\}", r"\1", s)
    for f in _FUNS:
        s = re.sub(r"\\" + f + r"(?![a-zA-Z])", f, s)
    for g, name in _GREEK.items():
        s = re.sub(r"\\" + g + r"(?![a-zA-Z])", name, s)
    s = re.sub(
        r"\\(tilde|hat|bar|dot|ddot|vec|mathbf|boldsymbol|mathit|textrm)\{([^}]+)\}",
        r"\2",
        s,
    )
    leftover = re.findall(r"\\([a-zA-Z]+)", s)
    if leftover:
        raise FieldEnvError(
            "pde_latex_unknown",
            "unknown LaTeX: " + ", ".join("\\" + x for x in leftover[:8]),
            recovery=[r"use \nabla^2, \partial_t, \frac, \tanh, greek letters"],
        )
    s = s.replace("in_face", "INFACE").replace("out_face", "OUTFACE")
    s = re.sub(r"([a-zA-Z])_\{([a-zA-Z0-9]+)\}", r"\1\2", s)
    s = re.sub(r"([a-zA-Z])_([a-zA-Z0-9]+)", r"\1\2", s)
    s = s.replace("INFACE", "in_face").replace("OUTFACE", "out_face")
    s = re.sub(r"\^\{([0-9.+-]+)\}", r"**\1", s)
    s = re.sub(r"\^([0-9.]+)", r"**\1", s)
    s = s.replace("{", "(").replace("}", ")")
    for old, new in _FUNC_RENAME.items():
        s = re.sub(rf"\b{old}\b", new, s)
    calls = set(allowed_calls) | set(_FUNS) | set(_FUNC_RENAME.values())

    def _call_or_mul(match: re.Match[str]) -> str:
        name = match.group(1)
        if name in calls:
            return f"{name}("
        return f"{name}*("

    s = re.sub(r"\b([a-zA-Z][a-zA-Z0-9]*)\s+\(", _call_or_mul, s)
    for f in sorted(calls, key=len, reverse=True):
        s = re.sub(rf"\b{re.escape(f)}\s+(?!\()([a-zA-Z][a-zA-Z0-9]*)", rf"{f}(\1)", s)
    s = re.sub(r"(\d)\s*([a-zA-Z(])", r"\1*\2", s)
    s = re.sub(r"\)\s*([a-zA-Z(])", r")*\1", s)
    s = re.sub(r"([a-zA-Z0-9)])\s+(\d)", r"\1*\2", s)
    s = re.sub(r"([a-zA-Z0-9)])\s+([a-zA-Z(])", r"\1*\2", s)
    return re.sub(r"\s+", " ", s).strip()


def _lhs_field(lhs: str) -> tuple[str, int]:
    s = _normalize_dt(lhs.strip())
    order = 1
    if re.search(r"\\partial_t\s*\^\s*\{?2\}", s) or re.search(r"\\partial\s*\^\s*\{?2\}", s):
        order = 2
    if "dtt(" in s or re.search(r"/dt\s*(\*\*|\^)\s*2", s):
        order = 2
    compact = re.sub(r"\s+", "", s)
    compact = re.sub(r"\\partial_t\^\{?2\}?", "", compact)
    compact = re.sub(r"\\partial_\{?t\}?", "", compact)
    compact = re.sub(r"\\partialt", "", compact)
    compact = re.sub(r"dt\(", "", compact)
    compact = compact.replace(")", "")
    compact = re.sub(r"/dt", "", compact)
    compact = re.sub(r"^d(?=[a-zA-Z])", "", compact)
    compact = re.sub(r"\\dot\{?", "", compact)
    compact = compact.replace("{", "").replace("}", "").replace("\\", "")
    compact = re.sub(r"_t$", "", compact)
    compact = re.sub(r"_\{([a-zA-Z0-9]+)\}", r"\1", compact)
    compact = re.sub(r"_([a-zA-Z0-9]+)", r"\1", compact)
    m = re.search(r"[a-zA-Z][a-zA-Z0-9]*", compact)
    if not m:
        raise FieldEnvError("pde_lhs", f"could not read a field on the left of: {lhs!r}")
    name = m.group(0)
    if name in {"partial", "frac", "dt"}:
        raise FieldEnvError("pde_lhs", f"could not read a field on the left of: {lhs!r}")
    return name, order


def _replace_dt_in_rhs(rhs: str, name: str, vel: str) -> str:
    ident = re.escape(name)
    rhs = re.sub(
        r"\\frac\{\s*\\partial\s+" + ident + r"\s*\}\{\s*\\partial\s*t\s*\}",
        vel,
        rhs,
    )
    rhs = re.sub(r"\\partial_t\s*" + ident + r"\b", vel, rhs)
    rhs = re.sub(r"\\partial_\{t\}\s*" + ident + r"\b", vel, rhs)
    rhs = re.sub(r"d" + ident + r"/dt", vel, rhs)
    rhs = re.sub(ident + r"_t\b", vel, rhs)
    return rhs


def parse_system(source: str, *, allowed_calls: frozenset[str]) -> dict[str, str]:
    """Return field → ASCII RHS. Second-order time terms become an auxiliary vel field."""

    if isinstance(source, list):
        source = "\n".join(str(x) for x in source)
    text = _normalize_dt(_strip_env(str(source)))
    if len(text) > 12000:
        raise FieldEnvError("pde_expr_too_long", "system source is too long")
    eqs: dict[str, str] = {}
    lines = [ln.strip() for ln in text.split("\n") if ln.strip() and not ln.strip().startswith("%")]
    if not lines:
        raise FieldEnvError("pde_system_empty", "no equations in the system")
    if len(lines) > 20:
        raise FieldEnvError("pde_system_too_big", "at most 20 equations")
    for line in lines:
        line = line.rstrip("\\").strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line and ":" in line:
            left, right = line.split(":", 1)
        elif "=" in line:
            left, right = line.split("=", 1)
        else:
            raise FieldEnvError("pde_system", f"each equation needs '=': {line!r}")
        name, order = _lhs_field(left)
        rhs_src = right
        if order == 2:
            vel = f"vel{name}"
            rhs_src = _replace_dt_in_rhs(rhs_src, name, vel)
            rhs = latex_rhs_to_ascii(rhs_src, allowed_calls=allowed_calls)
            if not rhs:
                raise FieldEnvError("pde_system", f"empty right-hand side for {name}")
            eqs[name] = vel
            eqs[vel] = rhs
        else:
            rhs = latex_rhs_to_ascii(rhs_src, allowed_calls=allowed_calls)
            if not rhs:
                raise FieldEnvError("pde_system", f"empty right-hand side for {name}")
            eqs[name] = rhs
    if len(eqs) > 12:
        raise FieldEnvError("pde_system_too_big", "at most 12 fields")
    return eqs
