"""Safe static AST evaluator for Frappe setup, custom_field, property_setter, and hooks files."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

from indexer.permission_auditor import _is_test_path

_MAX_SIM_STEPS = 5000
_NOISE_FLOW_RE = re.compile(
    r"(?:^|/)(?:install|setup|demo|seed_[^/]*|.*_demo)\.py$|(?:^|/)(?:patches|fixtures)/",
    re.I,
)


def is_runtime_flow_source(rel_path: str) -> bool:
    """Return True when a module path represents runtime logic rather than tests/seeds/patches."""
    if not rel_path:
        return True
    if _is_test_path(rel_path):
        return False
    return _NOISE_FLOW_RE.search(rel_path.replace("\\", "/")) is None


class FrappeStaticEvaluator:
    """Evaluate module-level literals, imports, simple loops, and container mutations via AST."""

    def __init__(
        self,
        *,
        app_root: Path | None = None,
        app_name: str = "",
        max_steps: int = _MAX_SIM_STEPS,
    ) -> None:
        self.app_root = app_root.resolve() if app_root is not None else None
        self.app_name = app_name
        self.max_steps = max_steps
        self._steps = 0
        self._mod_cache: dict[Path, dict[str, Any]] = {}
        self._local_funcs: dict[str, ast.FunctionDef] = {}

    def evaluate_module(self, tree: ast.Module, *, resolve_imports: bool = True) -> dict[str, Any]:
        """Collect module globals after resolving intra-app imports and bounded loop blocks."""
        env: dict[str, Any] = {}
        self._steps = 0
        self._local_funcs = {s.name: s for s in tree.body if isinstance(s, ast.FunctionDef)}
        if resolve_imports and self.app_root is not None:
            for stmt in tree.body:
                if isinstance(stmt, ast.ImportFrom):
                    self._resolve_import_from(stmt, env)
        self._exec_block(tree.body, env)
        return env

    def eval_expr(self, node: ast.AST | None, env: dict[str, Any]) -> Any:
        """Safely evaluate constants, containers, simple operators, and benign helper calls."""
        if node is None:
            return None
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return env.get(node.id)
        if isinstance(node, ast.List):
            return self._eval_sequence(node.elts, env, as_tuple=False)
        if isinstance(node, ast.Tuple):
            return self._eval_sequence(node.elts, env, as_tuple=True)
        if isinstance(node, ast.Set):
            return self._eval_sequence(node.elts, env, as_tuple=False)
        if isinstance(node, ast.Dict):
            return self._eval_dict(node, env)
        if isinstance(node, ast.UnaryOp):
            return self._eval_unary(node, env)
        if isinstance(node, ast.BinOp):
            return self._eval_binop(node, env)
        if isinstance(node, ast.BoolOp):
            return self._eval_boolop(node, env)
        if isinstance(node, ast.Compare):
            return self._eval_compare(node, env)
        if isinstance(node, ast.IfExp):
            cond = self.eval_expr(node.test, env)
            return self.eval_expr(node.body if cond else node.orelse, env)
        if isinstance(node, ast.Subscript):
            return self._eval_subscript(node, env)
        if isinstance(node, ast.ListComp):
            return self._eval_listcomp(node, env)
        if isinstance(node, ast.DictComp):
            return self._eval_dictcomp(node, env)
        if isinstance(node, ast.Call):
            return self._eval_call(node, env)
        return None

    def _exec_block(self, stmts: list[ast.stmt], env: dict[str, Any]) -> None:
        for stmt in stmts:
            if self._steps >= self.max_steps:
                return
            self._steps += 1
            if isinstance(stmt, ast.Assign):
                self._exec_assign(stmt, env)
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                val = self.eval_expr(stmt.value, env)
                if val is not None:
                    env[stmt.target.id] = val
            elif isinstance(stmt, ast.AugAssign):
                self._exec_aug_assign(stmt, env)
            elif isinstance(stmt, ast.For):
                self._exec_for(stmt, env)
            elif isinstance(stmt, ast.If):
                self._exec_if(stmt, env)
            elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                self._eval_call(stmt.value, env)

    def _exec_assign(self, stmt: ast.Assign, env: dict[str, Any]) -> None:
        val = self.eval_expr(stmt.value, env)
        if val is None:
            return
        for tgt in stmt.targets:
            if isinstance(tgt, ast.Name):
                env[tgt.id] = val
            elif isinstance(tgt, ast.Subscript):
                container = self.eval_expr(tgt.value, env)
                key = self.eval_expr(tgt.slice, env)
                if isinstance(container, dict) and key is not None:
                    try:
                        container[key] = val
                    except TypeError:
                        pass

    def _eval_sequence(
        self, elts: list[ast.expr], env: dict[str, Any], *, as_tuple: bool
    ) -> list[Any] | tuple[Any, ...]:
        out: list[Any] = []
        for e in elts:
            if isinstance(e, ast.Starred):
                seq = self.eval_expr(e.value, env)
                if isinstance(seq, (list, tuple, set, frozenset)):
                    out.extend(seq)
            else:
                out.append(self.eval_expr(e, env))
        return tuple(out) if as_tuple else out

    def _exec_aug_assign(self, stmt: ast.AugAssign, env: dict[str, Any]) -> None:
        if not isinstance(stmt.target, ast.Name) or not isinstance(stmt.op, ast.Add):
            return
        cur = env.get(stmt.target.id)
        rhs = self.eval_expr(stmt.value, env)
        if isinstance(cur, list) and isinstance(rhs, (list, tuple)):
            cur.extend(rhs)
        elif isinstance(cur, tuple) and isinstance(rhs, tuple):
            env[stmt.target.id] = cur + rhs
        elif isinstance(cur, str) and isinstance(rhs, str):
            env[stmt.target.id] = cur + rhs

    def _exec_for(self, stmt: ast.For, env: dict[str, Any]) -> None:
        seq = self.eval_expr(stmt.iter, env)
        if not isinstance(seq, (list, tuple, dict, set)):
            return
        items = list(seq)
        for item in items:
            if self._steps >= self.max_steps:
                return
            if not _bind_loop_target(stmt.target, item, env):
                continue
            self._exec_block(stmt.body, env)

    def _exec_if(self, stmt: ast.If, env: dict[str, Any]) -> None:
        cond = self.eval_expr(stmt.test, env)
        if cond is None:
            return
        self._exec_block(stmt.body if cond else stmt.orelse, env)

    def _eval_dict(self, node: ast.Dict, env: dict[str, Any]) -> dict[Any, Any]:
        out: dict[Any, Any] = {}
        for k, v in zip(node.keys, node.values, strict=True):
            if k is None:
                spread = self.eval_expr(v, env)
                if isinstance(spread, dict):
                    out.update(spread)
                continue
            kv = self.eval_expr(k, env)
            if kv is not None:
                try:
                    out[kv] = self.eval_expr(v, env)
                except TypeError:
                    pass
        return out

    def _eval_unary(self, node: ast.UnaryOp, env: dict[str, Any]) -> Any:
        val = self.eval_expr(node.operand, env)
        if isinstance(node.op, ast.Not):
            return not bool(val)
        if isinstance(val, (int, float)):
            if isinstance(node.op, ast.USub):
                return -val
            if isinstance(node.op, ast.UAdd):
                return +val
        return None

    def _eval_binop(self, node: ast.BinOp, env: dict[str, Any]) -> Any:
        left = self.eval_expr(node.left, env)
        right = self.eval_expr(node.right, env)
        if isinstance(node.op, ast.Add):
            if isinstance(left, list) and isinstance(right, list):
                return left + right
            if isinstance(left, tuple) and isinstance(right, tuple):
                return left + right
            if isinstance(left, str) and isinstance(right, str):
                return left + right
        return None

    def _eval_boolop(self, node: ast.BoolOp, env: dict[str, Any]) -> Any:
        vals = [self.eval_expr(v, env) for v in node.values]
        if isinstance(node.op, ast.And):
            for v in vals:
                if not v:
                    return v
            return vals[-1] if vals else True
        if isinstance(node.op, ast.Or):
            for v in vals:
                if v:
                    return v
            return vals[-1] if vals else False
        return None

    def _eval_compare(self, node: ast.Compare, env: dict[str, Any]) -> bool | None:
        if len(node.ops) != 1 or len(node.comparators) != 1:
            return None
        left = self.eval_expr(node.left, env)
        right = self.eval_expr(node.comparators[0], env)
        op = node.ops[0]
        if isinstance(op, ast.Eq):
            return bool(left == right)
        if isinstance(op, ast.NotEq):
            return bool(left != right)
        if isinstance(op, ast.In) and isinstance(right, (list, tuple, dict, set, str)):
            try:
                return left in right
            except TypeError:
                return False
        if isinstance(op, ast.NotIn) and isinstance(right, (list, tuple, dict, set, str)):
            try:
                return left not in right
            except TypeError:
                return True
        return None

    def _eval_subscript(self, node: ast.Subscript, env: dict[str, Any]) -> Any:
        container = self.eval_expr(node.value, env)
        key = self.eval_expr(node.slice, env)
        if isinstance(container, dict) and key is not None:
            return container.get(key)
        if isinstance(container, (list, tuple)) and isinstance(key, int):
            if -len(container) <= key < len(container):
                return container[key]
        return None

    def _eval_listcomp(self, node: ast.ListComp, env: dict[str, Any]) -> list[Any] | None:
        if len(node.generators) != 1:
            return None
        gen = node.generators[0]
        seq = self.eval_expr(gen.iter, env)
        if not isinstance(seq, (list, tuple, set, dict)):
            return None
        local = dict(env)
        out: list[Any] = []
        for item in seq:
            if not _bind_loop_target(gen.target, item, local):
                continue
            if all(bool(self.eval_expr(cond, local)) for cond in gen.ifs):
                out.append(self.eval_expr(node.elt, local))
        return out

    def _eval_dictcomp(self, node: ast.DictComp, env: dict[str, Any]) -> dict[Any, Any] | None:
        if len(node.generators) != 1:
            return None
        gen = node.generators[0]
        seq = self.eval_expr(gen.iter, env)
        if not isinstance(seq, (list, tuple, set, dict)):
            return None
        local = dict(env)
        out: dict[Any, Any] = {}
        for item in seq:
            if not _bind_loop_target(gen.target, item, local):
                continue
            if all(bool(self.eval_expr(cond, local)) for cond in gen.ifs):
                k = self.eval_expr(node.key, local)
                v = self.eval_expr(node.value, local)
                if k is not None:
                    out[k] = v
        return out

    def _eval_pure_helper(
        self,
        fn: ast.FunctionDef,
        args: list[Any],
        keywords: list[ast.keyword],
        env: dict[str, Any],
    ) -> Any:
        # Guard against deep/recursive calls or helpers querying frappe DB directly
        if self._steps >= self.max_steps or len(fn.body) > 40:
            return None
        local = dict(env)
        params = fn.args.args
        defaults = fn.args.defaults
        d_offset = len(params) - len(defaults)
        for idx, p in enumerate(params):
            if idx < len(args):
                local[p.arg] = args[idx]
            elif idx >= d_offset:
                local[p.arg] = self.eval_expr(defaults[idx - d_offset], env)
        for kw in keywords:
            if kw.arg:
                local[kw.arg] = self.eval_expr(kw.value, env)
        for stmt in fn.body:
            if self._steps >= self.max_steps:
                return None
            if isinstance(stmt, ast.Return):
                return self.eval_expr(stmt.value, local)
            self._exec_block([stmt], local)
        return None

    def _eval_call(self, call: ast.Call, env: dict[str, Any]) -> Any:
        if isinstance(call.func, ast.Name):
            fn = call.func.id
            args = [self.eval_expr(a, env) for a in call.args]
            if fn == "isinstance" and len(args) == 2:
                tgt = call.args[1]
                if isinstance(tgt, ast.Name) and tgt.id == "str":
                    return isinstance(args[0], str)
                if isinstance(tgt, ast.Name) and tgt.id == "dict":
                    return isinstance(args[0], dict)
                if isinstance(tgt, ast.Name) and tgt.id in ("list", "tuple"):
                    return isinstance(args[0], (list, tuple))
            elif fn in ("list", "tuple", "sorted", "set", "frozenset") and len(args) == 1:
                if isinstance(args[0], (list, tuple, dict, set, frozenset)):
                    if fn in ("list", "set", "frozenset"):
                        return list(args[0])
                    if fn == "tuple":
                        return tuple(args[0])
                    try:
                        return sorted(args[0])
                    except TypeError:
                        return list(args[0])
            elif fn == "_" and args and isinstance(args[0], str):
                return args[0]
            elif fn in self._local_funcs:
                return self._eval_pure_helper(self._local_funcs[fn], args, call.keywords, env)
            return None

        if isinstance(call.func, ast.Attribute):
            attr = call.func.attr
            recv_node = call.func.value
            if (
                isinstance(recv_node, ast.Constant)
                and isinstance(recv_node.value, str)
                and attr == "join"
            ):
                if len(call.args) == 1:
                    seq = self.eval_expr(call.args[0], env)
                    if isinstance(seq, (list, tuple, set)):
                        return recv_node.value.join(str(x) for x in seq if isinstance(x, str))
                return None
            if isinstance(recv_node, ast.Name) and recv_node.id == "dict" and attr == "fromkeys":
                if call.args:
                    keys = self.eval_expr(call.args[0], env)
                    fill = self.eval_expr(call.args[1], env) if len(call.args) > 1 else None
                    if isinstance(keys, (list, tuple, set)):
                        return dict.fromkeys(keys, fill)
                return None

            recv = self.eval_expr(recv_node, env)
            if isinstance(recv, dict):
                if attr == "items":
                    return list(recv.items())
                if attr == "keys":
                    return list(recv.keys())
                if attr == "values":
                    return list(recv.values())
                if attr == "get" and call.args:
                    k = self.eval_expr(call.args[0], env)
                    dflt = self.eval_expr(call.args[1], env) if len(call.args) > 1 else None
                    return recv.get(k, dflt) if k is not None else dflt
                if attr == "setdefault" and len(call.args) >= 1:
                    k = self.eval_expr(call.args[0], env)
                    dflt = self.eval_expr(call.args[1], env) if len(call.args) > 1 else None
                    if k is not None:
                        try:
                            return recv.setdefault(k, dflt)
                        except TypeError:
                            return None
                if attr == "update" and len(call.args) == 1:
                    other = self.eval_expr(call.args[0], env)
                    if isinstance(other, dict):
                        recv.update(other)
                    return None
            elif isinstance(recv, list):
                if attr == "append" and len(call.args) == 1:
                    v = self.eval_expr(call.args[0], env)
                    if v is not None:
                        recv.append(v)
                    return None
                if attr == "extend" and len(call.args) == 1:
                    other = self.eval_expr(call.args[0], env)
                    if isinstance(other, (list, tuple)):
                        recv.extend(other)
                    return None
                if attr == "insert" and len(call.args) == 2:
                    idx = self.eval_expr(call.args[0], env)
                    v = self.eval_expr(call.args[1], env)
                    if isinstance(idx, int) and v is not None:
                        recv.insert(idx, v)
                    return None
                if attr == "index" and len(call.args) == 1:
                    v = self.eval_expr(call.args[0], env)
                    if v in recv:
                        return recv.index(v)
                    return None
        return None

    def _resolve_import_from(self, stmt: ast.ImportFrom, env: dict[str, Any]) -> None:
        if self.app_root is None or not stmt.module:
            return
        parts = [p for p in stmt.module.split(".") if p]
        if not parts:
            return
        candidates: list[Path] = [self.app_root.joinpath(*parts).with_suffix(".py")]
        if self.app_name and parts[0] != self.app_name:
            candidates.append(self.app_root.joinpath(self.app_name, *parts).with_suffix(".py"))
        target: Path | None = next((p for p in candidates if p.is_file()), None)
        if target is None:
            return
        mod_env = self._mod_cache.get(target)
        if mod_env is None:
            try:
                text = target.read_text(encoding="utf-8", errors="replace")
                sub_tree = ast.parse(text, filename=str(target))
            except (OSError, SyntaxError, ValueError):
                self._mod_cache[target] = {}
                return
            # Single-hop only: do not recurse infinitely across modules
            sub_eval = FrappeStaticEvaluator(app_root=self.app_root, app_name=self.app_name)
            mod_env = sub_eval.evaluate_module(sub_tree, resolve_imports=False)
            self._mod_cache[target] = mod_env

        for alias in stmt.names:
            name = alias.name
            if name in mod_env:
                env[alias.asname or name] = mod_env[name]


def _bind_loop_target(target: ast.AST, value: Any, env: dict[str, Any]) -> bool:
    if isinstance(target, ast.Name):
        env[target.id] = value
        return True
    if isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (list, tuple)):
        if len(target.elts) != len(value):
            return False
        for sub_t, sub_v in zip(target.elts, value, strict=True):
            if not _bind_loop_target(sub_t, sub_v, env):
                return False
        return True
    return False
