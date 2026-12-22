"""Diagnostic (NOT official) classification of JSONSchemaBench predictions: why does a prediction fail json_validity or schema_compliance?

Separation rule: nothing in this module produces, repairs or replaces an official score. The official metrics are the upstream lm-eval 0.4.10 functions
(`controlled_experiment/jsb_eval/upstream_lm_eval_0.4.10/metrics.py`); `official_validity` / `official_compliance` below call them on the untouched prediction text. The classifiers only
LABEL failures. A prediction is never repaired: every parse here is read-only, and a label that cannot be established confidently is `unclassified`.

Invalid-JSON taxonomy (`classify_invalid_json`): ONE primary label per prediction (mutually exclusive, first matching rule of this order) plus independent flags (multilabel):
  empty_or_whitespace         the response has no non-whitespace character
  non_json_text               after an optional markdown fence marker the text does not start like a JSON value (prose, a list marker, ...)
  extra_closing_delimiters    a complete first JSON value followed only by closing brackets/braces/commas
  multiple_json_values        a complete first JSON value followed by further complete JSON values
  trailing_text               a complete first JSON value followed by other non-whitespace text
  incomplete                  the parser ran out of input inside a JSON value (unclosed bracket/string, missing value): an INCOMPLETE output (potentially truncated); not proof of truncation
  malformed_syntax            a syntax error before the end of the text (single quotes, trailing comma, missing comma, bad escape, control character, mismatched delimiter, ...)
  unclassified                none of the rules applies with confidence
Flags: has_fence (a ``` marker anywhere), starts_with_fence, unclosed_fence, ends_at_length_limit (inferred, see below), starts_with_prose, contains_blank_line_free (always true here, see note).
Note: the generation stop string is "\\n\\n", so text after the first blank line is never observed; `trailing_text` can only be text on the same paragraph and `incomplete` can also be a response that was
cut by the stop string inside a pretty-printed value. This module cannot tell the two causes apart [U].

Schema-violation taxonomy (`classify_schema_violation`): for predictions that are valid JSON but fail schema_compliance. `primary` = class of the error `jsonschema.exceptions.best_match` selects
(one label); `classes` = every class among ALL validation errors (multilabel). Classes: missing_required, wrong_type, enum_or_const, additional_properties, array_constraints, string_constraints,
numeric_constraints, object_constraints, composition, false_schema, format, other. Special cases: `schema_invalid` (the official metric returns False because the schema itself is invalid under Draft 2020-12),
`unresolvable_reference` (a $ref the offline validator cannot resolve: the official metric also returns False), `validation_exception` (any other exception: ambiguous).
"""
import importlib.util
import json
import logging
import os

HERE = os.path.dirname(os.path.abspath(__file__))
UPSTREAM = os.path.join(HERE, "..", "jsb_eval", "upstream_lm_eval_0.4.10", "metrics.py")

INVALID_PRIMARY = ("empty_or_whitespace", "non_json_text", "extra_closing_delimiters", "multiple_json_values", "trailing_text", "incomplete", "malformed_syntax", "unclassified")
VIOLATION_CLASSES = ("missing_required", "wrong_type", "enum_or_const", "additional_properties", "array_constraints", "string_constraints", "numeric_constraints", "object_constraints",
                     "composition", "false_schema", "format", "other")
SPECIAL = ("schema_invalid", "unresolvable_reference", "validation_exception")
KEYWORD_CLASS = {"required": "missing_required", "type": "wrong_type", "enum": "enum_or_const", "const": "enum_or_const",
                 "additionalProperties": "additional_properties", "unevaluatedProperties": "additional_properties", "patternProperties": "additional_properties", "propertyNames": "additional_properties",
                 "minItems": "array_constraints", "maxItems": "array_constraints", "uniqueItems": "array_constraints", "contains": "array_constraints", "minContains": "array_constraints",
                 "maxContains": "array_constraints", "items": "array_constraints", "prefixItems": "array_constraints", "unevaluatedItems": "array_constraints",
                 "minLength": "string_constraints", "maxLength": "string_constraints", "pattern": "string_constraints", "format": "format",
                 "minimum": "numeric_constraints", "maximum": "numeric_constraints", "exclusiveMinimum": "numeric_constraints", "exclusiveMaximum": "numeric_constraints", "multipleOf": "numeric_constraints",
                 "minProperties": "object_constraints", "maxProperties": "object_constraints", "dependentRequired": "object_constraints", "dependentSchemas": "object_constraints",
                 "oneOf": "composition", "anyOf": "composition", "allOf": "composition", "not": "composition", "if": "composition", "then": "composition", "else": "composition"}


def load_upstream():
    """The frozen upstream metric module (byte-identical copy of lm-eval 0.4.10's)."""
    spec = importlib.util.spec_from_file_location("jsb_upstream_metrics", UPSTREAM)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    logging.getLogger("jsb_upstream_metrics").setLevel(logging.CRITICAL)
    return mod


def official_text(pred):
    """The exact string the official metrics parse (note: `strip("json")` strips the CHARACTERS j, s, o, n from both ends)."""
    return pred.strip().strip("```").strip("json")


def official_validity(U, pred):
    try:
        return bool(U.json_validity([""], [pred]))
    except RecursionError:      # the upstream function does not catch it; a pathologically nested output is not valid JSON for any practical parser
        return False


def official_compliance(U, schema_text, pred):
    try:
        return bool(U.schema_compliance([schema_text], [pred]))
    except RecursionError:
        return False


def _skip_fence(text):
    t = text.lstrip()
    fenced = t.startswith("```")
    if fenced:
        t = t[3:]
        if t[:4].lower() == "json":
            t = t[4:]
    return t.lstrip(), fenced


def _only_closers(s):
    return bool(s) and all(c in "}]," or c.isspace() for c in s)


def classify_invalid_json(pred, inferred_finish=None):
    """Returns {"primary": label, "flags": [..], "detail": str}. Read-only: never repairs and never returns a modified prediction."""
    flags = []
    if not isinstance(pred, str) or not pred.strip():
        return {"primary": "empty_or_whitespace", "flags": flags, "detail": "empty"}
    if "```" in pred:
        flags.append("has_fence")
    body, fenced = _skip_fence(pred)
    if fenced:
        flags.append("starts_with_fence")
        if pred.rstrip().count("```") % 2 == 1:
            flags.append("unclosed_fence")
    if inferred_finish == "length":
        flags.append("ends_at_length_limit")
    if not body:
        return {"primary": "empty_or_whitespace", "flags": flags, "detail": "only a fence marker"}
    if body[0] not in '{["-0123456789tfn':
        flags.append("starts_with_prose")
        return {"primary": "non_json_text", "flags": flags, "detail": "does not start like JSON"}
    dec = json.JSONDecoder()
    try:
        _, end = dec.raw_decode(body)
    except RecursionError:
        flags.append("degenerate_nesting")
        return {"primary": "unclassified", "flags": flags, "detail": "nesting deeper than the parser recursion limit (typically a degenerate repetition loop)"}
    except json.JSONDecodeError as e:
        if e.msg.startswith("Unterminated string") or e.pos >= len(body.rstrip()):
            return {"primary": "incomplete", "flags": flags, "detail": f"{e.msg} (ran out of input)"}
        return {"primary": "malformed_syntax", "flags": flags, "detail": e.msg}
    rest = body[end:].strip()
    if not rest:
        return {"primary": "unclassified", "flags": flags, "detail": "a complete JSON value that the official parser still rejects (official strip quirk?)"}
    if rest.strip("`").strip() == "" or rest.startswith("```"):
        r2 = rest[3:].strip() if rest.startswith("```") else ""
        if not r2:
            return {"primary": "unclassified", "flags": flags, "detail": "complete value followed only by a closing fence"}
    if _only_closers(rest):
        return {"primary": "extra_closing_delimiters", "flags": flags, "detail": "closers after a complete value"}
    pos, n_extra, ok = end, 0, True
    while True:
        while pos < len(body) and (body[pos].isspace() or body[pos] == ","):
            pos += 1
        if pos >= len(body):
            break
        if body[pos] not in '{["-0123456789tfn':
            ok = False
            break
        try:
            _, pos = dec.raw_decode(body, pos)
            n_extra += 1
        except (json.JSONDecodeError, RecursionError):
            ok = False
            break
    if ok and n_extra:
        return {"primary": "multiple_json_values", "flags": flags, "detail": f"{n_extra} further JSON value(s)"}
    return {"primary": "trailing_text", "flags": flags, "detail": "text after a complete value"}


def best_error(errors):
    from jsonschema import exceptions
    return exceptions.best_match(errors)


def classify_schema_violation(U, schema_text, pred):
    """For a prediction that is valid JSON but fails schema_compliance. Returns {"primary", "classes": [...], "n_errors"} or a special label."""
    from jsonschema import Draft202012Validator
    try:
        schema = json.loads(schema_text.strip())
    except ValueError:
        return {"primary": "validation_exception", "classes": [], "n_errors": 0}
    if not U.is_json_schema_valid(schema):
        return {"primary": "schema_invalid", "classes": [], "n_errors": 0}
    try:
        inst = json.loads(official_text(pred).strip())
    except (ValueError, RecursionError):
        return {"primary": "validation_exception", "classes": [], "n_errors": 0}
    try:
        v = Draft202012Validator(schema, format_checker=U.format_checker)
        errs = list(v.iter_errors(inst))
    except Exception as e:      # noqa: BLE001  unresolvable $ref and similar; the official metric also treats any exception as a failure
        name = type(e).__name__
        return {"primary": "unresolvable_reference" if ("Unresolvable" in name or "Resolution" in name or "Retrieval" in name) else "validation_exception", "classes": [], "n_errors": 0}
    if not errs:
        return {"primary": "validation_exception", "classes": [], "n_errors": 0}      # official said False but no error here: environment difference, reported as ambiguous
    classes = []
    for e in errs:
        c = "false_schema" if e.validator is None else KEYWORD_CLASS.get(e.validator, "other")
        classes.append(c)
    b = best_error(errs)
    pc = "false_schema" if b.validator is None else KEYWORD_CLASS.get(b.validator, "other")
    return {"primary": pc, "classes": sorted(set(classes)), "n_errors": len(errs)}
