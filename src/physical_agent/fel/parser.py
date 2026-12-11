"""The ``.fel`` surface syntax: parse a design file into the Core IR.

This is what makes FEL a language rather than a Python API with opinions. The
grammar follows the specification's examples exactly — ``component`` blocks with
typed ports, ``let`` bindings carrying units, ``require`` with an evidence
clause, ``assume``, ``frame`` and ``transform``, ``connect``, ``optimize`` — and
every diagnostic carries a line and column, because a language whose errors do
not point at source is a serialisation format.

Written as a hand-rolled recursive-descent parser over a small tokenizer rather
than through a parser generator. The grammar is block-structured and shallow,
the error messages matter more than the grammar's elegance, and a generated
parser's diagnostics are the first thing to go.
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterator

from .model import (
    Assumption,
    Component,
    CompilerProgram,
    Connection,
    Design,
    EvidenceRef,
    Frame,
    Instance,
    Objective,
    Parameter,
    Port,
    Requirement,
    Transform,
    Value,
)
from .units import Quantity, UnitError

_TOKEN = re.compile(
    r"""
    (?P<comment>\#[^\n]*)
  | (?P<string>"(?:\\.|[^"\\])*")
  | (?P<newline>\n)
  | (?P<space>[ \t\r]+)
  | (?P<number>[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)
  | (?P<punct>->|\+-|±|~|<=|>=|==|[{}\[\](),:=<>*/^.+-])
  | (?P<word>[A-Za-z_][A-Za-z_0-9]*)
    """,
    re.VERBOSE,
)

KEYWORDS = {
    "component", "parameter", "port", "let", "require", "assume", "frame",
    "transform", "connect", "instance", "optimize", "minimize", "maximize",
    "weight", "evidence", "by", "under", "in", "design", "model", "translation",
    "rotation", "acoustic", "electrical", "thermal", "mechanical", "fluid",
    "optical", "digital", "category", "demands", "equation", "compile",
    "compiler", "specification", "bindings", "note",
}


class FelSyntaxError(SyntaxError):
    """A parse failure that knows where it happened."""


def _join(words: list[str]) -> str:
    """Reassemble tokens into readable source.

    Tokens are joined with spaces except around `.`, so a dotted reference
    comes back as `r1.b.voltage` rather than `r1 . b . voltage`. Both parse
    identically; only one is readable in a report.
    """

    text = ""
    for index, word in enumerate(words):
        if index == 0:
            text = word
        elif word == "." or text.endswith("."):
            text += word
        else:
            text += f" {word}"
    return text


class Token:
    __slots__ = ("kind", "text", "line", "column")

    def __init__(self, kind: str, text: str, line: int, column: int) -> None:
        self.kind, self.text, self.line, self.column = kind, text, line, column

    def __repr__(self) -> str:  # pragma: no cover
        return f"{self.kind}:{self.text!r}@{self.line}:{self.column}"


def tokenize(source: str) -> list[Token]:
    tokens: list[Token] = []
    line, column, index = 1, 1, 0
    while index < len(source):
        match = _TOKEN.match(source, index)
        if match is None:
            raise FelSyntaxError(
                f"line {line} column {column}: cannot read {source[index]!r}"
            )
        kind = match.lastgroup or ""
        text = match.group()
        if kind == "newline":
            line, column = line + 1, 1
            index = match.end()
            continue
        if kind not in {"space", "comment"}:
            tokens.append(Token(kind, text, line, column))
        column += len(text)
        index = match.end()
    tokens.append(Token("eof", "", line, column))
    return tokens


class Parser:
    def __init__(self, source: str, filename: str = "<fel>") -> None:
        self.tokens = tokenize(source)
        self.position = 0
        self.filename = filename

    # -- primitives ----------------------------------------------------- #

    @property
    def current(self) -> Token:
        return self.tokens[self.position]

    def at(self, text: str) -> bool:
        return self.current.text == text

    def advance(self) -> Token:
        token = self.current
        self.position += 1
        return token

    def expect(self, text: str) -> Token:
        if self.current.text != text:
            self.fail(f"expected {text!r}, found {self.current.text!r}")
        return self.advance()

    def expect_word(self) -> str:
        if self.current.kind != "word":
            self.fail(f"expected a name, found {self.current.text!r}")
        return self.advance().text

    def expect_string(self) -> str:
        if self.current.kind != "string":
            self.fail(f"expected a quoted string, found {self.current.text!r}")
        return json.loads(self.advance().text)

    def fail(self, message: str) -> Any:
        token = self.current
        raise FelSyntaxError(
            f"{self.filename}:{token.line}:{token.column}: {message}"
        )

    # -- values --------------------------------------------------------- #

    def parse_quantity_text(self) -> str:
        """Read ``500 kHz``, ``2.0 mm``, ``-3 m/s^2`` as source text.

        Kept as text and handed to the unit parser rather than re-implemented
        here, so the language and the dimensional core cannot disagree about
        what ``m/s^2`` means.
        """

        if self.current.kind != "number":
            self.fail(f"expected a number, found {self.current.text!r}")
        magnitude = self.advance().text
        return f"{magnitude} {self.parse_unit_text()}".strip()

    def parse_unit_text(self) -> str:
        """Read a compound unit like ``K/W``, ``N*m/A`` or ``m/s^2``.

        Shared by the scalar and interval forms. Reading only a single word —
        as an earlier version did — silently truncates ``K/W`` to ``K``, which
        then fails dimensional checking somewhere far from the cause.
        """

        unit: list[str] = []
        while True:
            token = self.current
            if token.kind == "word" and token.text not in KEYWORDS:
                if unit and unit[-1] not in {"*", "/", "^"}:
                    break  # two adjacent words: the second is not part of this
                unit.append(self.advance().text)
                continue
            if token.kind == "punct" and token.text in {"*", "/", "^"} and unit:
                unit.append(self.advance().text)
                continue
            if token.kind == "number" and unit and unit[-1] in {"^", "/"}:
                unit.append(self.advance().text)
                continue
            break
        return "".join(unit)

    def parse_value(self) -> Value:
        """An exact quantity, a tolerance, an interval or a distribution."""

        # interval: in [lo, hi] unit
        if self.at("in"):
            self.advance()
            self.expect("[")
            low_text = self.parse_quantity_text()
            self.expect(",")
            high_text = self.parse_quantity_text()
            self.expect("]")
            unit = self.parse_unit_text()
            low = Quantity.parse(f"{low_text} {unit}".strip())
            high = Quantity.parse(f"{high_text} {unit}".strip())
            return Value(kind="interval", si_value=(low.si_value + high.si_value) / 2,
                         unit=unit, dimension=low.dimension.symbol(),
                         lower=low.si_value, upper=high.si_value)

        # distribution: ~ Normal(mean, sigma)
        if self.at("~"):
            self.advance()
            name = self.expect_word()
            self.expect("(")
            arguments: list[Quantity] = []
            while not self.at(")"):
                arguments.append(Quantity.parse(self.parse_quantity_text()))
                if self.at(","):
                    self.advance()
            self.expect(")")
            return Value(
                kind="distribution", si_value=arguments[0].si_value if arguments else 0.0,
                dimension=arguments[0].dimension.symbol() if arguments else "1",
                distribution=name,
                parameters={f"p{i}": q.si_value for i, q in enumerate(arguments)},
            )

        text = self.parse_quantity_text()
        try:
            quantity = Quantity.parse(text)
        except UnitError as exc:
            self.fail(str(exc))

        # tolerance: 2.0 mm ± 0.05 mm
        if self.at("±") or self.at("+-"):
            self.advance()
            tolerance_text = self.parse_quantity_text()
            tolerance = Quantity.parse(tolerance_text)
            if tolerance.dimension != quantity.dimension:
                self.fail(
                    f"tolerance is {tolerance.dimension.symbol()} but the value "
                    f"is {quantity.dimension.symbol()}"
                )
            return Value(kind="tolerance", si_value=quantity.si_value,
                         unit=text.split(" ", 1)[-1],
                         dimension=quantity.dimension.symbol(),
                         plus_minus=tolerance.si_value)

        return Value(kind="exact", si_value=quantity.si_value,
                     unit=text.split(" ", 1)[-1] if " " in text else "",
                     dimension=quantity.dimension.symbol())

    # -- blocks --------------------------------------------------------- #

    def parse(self) -> Design:
        name = "design"
        if self.at("design"):
            self.advance()
            name = self.expect_word()
        design = Design(name=name)
        while self.current.kind != "eof":
            if self.at("component"):
                design.components.append(self.parse_component())
            elif self.at("instance"):
                design.instances.append(self.parse_instance())
            elif self.at("connect"):
                design.connections.append(self.parse_connect())
            elif self.at("frame"):
                self.advance()
                design.frames.append(Frame(name=self.expect_word()))
            elif self.at("transform"):
                design.transforms.append(self.parse_transform())
            elif self.at("assume"):
                design.assumptions.append(self.parse_assume())
            elif self.at("require"):
                design.requirements.append(self.parse_require())
            elif self.at("optimize"):
                design.objectives.extend(self.parse_optimize())
            elif self.at("compile"):
                design.compiler_programs.append(self.parse_compiler_program())
            elif self.at("let"):
                # A top-level binding is a dimensional check and nothing more;
                # it exists so a file can declare and check derived constants.
                self.advance()
                self.expect_word()
                if self.at(":"):
                    self.advance()
                    self.expect_word()
                self.expect("=")
                self.parse_value()
            else:
                self.fail(f"unexpected {self.current.text!r}")
        return design

    def parse_compiler_program(self) -> CompilerProgram:
        """Read one typed physical-compiler request without copying its schema."""

        self.expect("compile")
        identifier = self.expect_word()
        self.expect("{")
        compiler = ""
        specification: dict[str, Any] | None = None
        bindings: dict[str, str] = {}
        note = ""
        while not self.at("}"):
            key = self.expect_word()
            self.expect("=")
            if key not in {"compiler", "specification", "bindings", "note"}:
                self.fail(f"unknown compiler-program field {key!r}")
            value = self.expect_string()
            if key == "compiler":
                compiler = value
            elif key == "specification":
                try:
                    decoded = json.loads(value)
                except json.JSONDecodeError as error:
                    self.fail(f"compiler specification is not JSON: {error.msg}")
                if not isinstance(decoded, dict):
                    self.fail("compiler specification must be a JSON object")
                specification = decoded
            elif key == "bindings":
                try:
                    decoded = json.loads(value)
                except json.JSONDecodeError as error:
                    self.fail(f"compiler bindings are not JSON: {error.msg}")
                if not isinstance(decoded, dict) or not all(
                    isinstance(left, str) and isinstance(right, str)
                    for left, right in decoded.items()
                ):
                    self.fail("compiler bindings must be a JSON string-to-string object")
                bindings = decoded
            else:
                note = value
        self.expect("}")
        if not compiler:
            self.fail("compiler program needs compiler = \"...\"")
        if specification is None:
            self.fail("compiler program needs specification = \"{...}\"")
        return CompilerProgram(
            identifier=identifier,
            compiler=compiler,
            specification=specification,
            requirement_bindings=bindings,
            note=note,
        )

    def parse_component(self) -> Component:
        self.expect("component")
        component = Component(name=self.expect_word())
        self.expect("{")
        while not self.at("}"):
            if self.at("parameter"):
                self.advance()
                parameter_name = self.expect_word()
                quantity = "Dimensionless"
                if self.at(":"):
                    self.advance()
                    quantity = self.expect_word()
                value = None
                if self.at("="):
                    self.advance()
                    value = self.parse_value()
                elif self.at("in") or self.at("~"):
                    # `x: Dimensionless in [0.4, 0.7]` reads better than an `=`
                    # would, and an interval is a constraint rather than a
                    # binding, so the language keeps the distinction visible.
                    value = self.parse_value()
                component.parameters.append(Parameter(
                    name=parameter_name, quantity=quantity, value=value))
            elif self.current.text in {
                "acoustic", "electrical", "thermal", "mechanical", "fluid",
                "optical", "digital",
            }:
                domain = self.advance().text
                self.expect("port")
                component.ports.append(Port(name=self.expect_word(),
                                            domain=domain))  # type: ignore[arg-type]
            elif self.at("equation"):
                # A constitutive law, taken to the end of its line. The text is
                # handed to the expression parser rather than re-tokenised here,
                # so the language has exactly one notion of what an expression
                # is.
                self.advance()
                line = self.current.line
                words: list[str] = []
                while (self.current.kind != "eof"
                       and self.current.line == line
                       and not self.at("}")):
                    words.append(self.advance().text)
                component.equations.append(_join(words))
            elif self.at("port"):
                self.fail("a port needs a domain, e.g. `electrical port drive`")
            else:
                self.fail(f"unexpected {self.current.text!r} in component")
        self.expect("}")
        return component

    def parse_instance(self) -> Instance:
        self.expect("instance")
        name = self.expect_word()
        self.expect(":")
        return Instance(name=name, component=self.expect_word())

    def parse_connect(self) -> Connection:
        self.expect("connect")
        endpoints: list[str] = []
        while True:
            instance = self.expect_word()
            self.expect(".")
            endpoints.append(f"{instance}.{self.expect_word()}")
            if not self.at(","):
                break
            self.advance()
        return Connection(name="_".join(endpoints).replace(".", "_"),
                          endpoints=endpoints)

    def parse_transform(self) -> Transform:
        self.expect("transform")
        source = self.expect_word()
        self.expect("->")
        target = self.expect_word()
        transform = Transform(source=source, target=target)
        self.expect("{")
        while not self.at("}"):
            key = self.expect_word()
            self.expect("=")
            if key == "translation":
                self.expect("[")
                values: list[float] = []
                while not self.at("]"):
                    values.append(float(self.advance().text))
                    if self.at(","):
                        self.advance()
                self.expect("]")
                unit = self.expect_word() if self.current.kind == "word" else "m"
                scale = Quantity.parse(f"1 {unit}").si_value
                transform.translation_m = tuple(v * scale for v in values[:3])
            elif key == "rotation":
                self.expect_word()
                self.expect("(")
                values = []
                while not self.at(")"):
                    if self.current.kind == "number":
                        values.append(float(self.advance().text))
                    else:
                        self.advance()
                    if self.at(","):
                        self.advance()
                self.expect(")")
                if len(values) >= 4:
                    transform.rotation_quaternion = tuple(values[:4])
            else:
                self.fail(f"unknown transform field {key!r}")
        self.expect("}")
        return transform

    def parse_assume(self) -> Assumption:
        self.expect("assume")
        start = self.position
        name = self.expect_word()
        # The name labels the assumption; the statement is what follows it.
        # Keeping the name inside the statement makes every generated citation
        # read "ambient_35c ambient_35c the drive operates ...".
        words: list[str] = []
        while self.current.kind != "eof" and self.current.text not in {
            "assume", "require", "component", "connect", "frame", "transform",
            "instance", "optimize", "let", "compile",
        }:
            words.append(self.advance().text)
            if self.current.line != self.tokens[start].line:
                break
        return Assumption(name=name, statement=_join(words))

    def parse_require(self) -> Requirement:
        self.expect("require")
        first_line = self.current.line

        # `require name: <statement>` names the requirement explicitly. Without
        # the colon the name is taken from the first word of the statement,
        # which reads well when the subject is a single quantity and not at all
        # when it is an expression like `r1.b.voltage`.
        explicit = ""
        if (self.current.kind == "word"
                and self.tokens[self.position + 1].text == ":"):
            explicit = self.advance().text
            self.advance()

        words: list[str] = []
        while (self.current.kind != "eof"
               and self.current.line == first_line
               and self.current.text not in {"evidence", "under", "category",
                                             "demands"}):
            words.append(self.advance().text)
        statement = _join(words)
        name = explicit or (words[0] if words else "requirement")

        category = "functional"
        demands = "simulated"
        evidence: EvidenceRef | None = None

        while self.current.text in {"evidence", "under", "category", "demands"}:
            keyword = self.advance().text
            if keyword == "category":
                category = self.expect_word()
            elif keyword == "demands":
                demands = self.expect_word()
            elif keyword == "evidence":
                assurance = self.expect_word()
                source = ""
                if self.at("by"):
                    self.advance()
                    source = self.expect_word()
                evidence = EvidenceRef(assurance=assurance,  # type: ignore[arg-type]
                                       source=source)
            elif keyword == "under":
                self.expect("[")
                names: list[str] = []
                while not self.at("]"):
                    names.append(self.expect_word())
                    if self.at(","):
                        self.advance()
                self.expect("]")
                if evidence is None:
                    evidence = EvidenceRef(assurance="assumed")
                evidence.under = {item: 1 for item in names}

        # Safety demands are enforced by the model, not here, so a bad file
        # produces the model's own explanation rather than a parser message
        # that would have to duplicate the reasoning.
        return Requirement(name=name, statement=statement,
                           category=category,  # type: ignore[arg-type]
                           demands=demands,  # type: ignore[arg-type]
                           evidence=evidence)

    def parse_optimize(self) -> list[Objective]:
        self.expect("optimize")
        self.expect("{")
        objectives: list[Objective] = []
        while not self.at("}"):
            sense = self.advance().text
            if sense not in {"minimize", "maximize"}:
                self.fail(f"expected minimize or maximize, found {sense!r}")
            # An objective is an expression, not a bare name: `minimize
            # m.mass + g.mass` is the common case and a single identifier is
            # only the simplest instance of it.
            line = self.current.line
            words: list[str] = []
            while (self.current.kind != "eof" and self.current.line == line
                   and not self.at("}") and not self.at("weight")):
                words.append(self.advance().text)
            name = _join(words)
            if not name:
                self.fail("an objective needs an expression")
            weight = 1.0
            if self.at("weight"):
                self.advance()
                weight = float(self.advance().text)
            objectives.append(Objective(name=name, sense=sense,  # type: ignore[arg-type]
                                        weight=weight))
        self.expect("}")
        return objectives


def parse_fel(source: str, filename: str = "<fel>") -> Design:
    """Parse ``.fel`` source into the Core IR."""

    return Parser(source, filename).parse()


def parse_file(path: Any) -> Design:
    from pathlib import Path

    target = Path(path)
    return parse_fel(target.read_text(), str(target))
