"""Static Frappe business-process extractor built on AST and DependencyAppIndex."""

from __future__ import annotations

import ast
import json
import os
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

from indexer.frappe_deps import (
    _SKIP_DIRS,
    DependencyAppIndex,
    DocTypeMeta,
    ResolvedApp,
    _scan_app_metadata,
)
from indexer.process_mining import (
    NEW_SENTINEL,
    PAYMENT_REF_TARGETS,
    SEEDED_LINK_SPECS,
    SEEDED_SETTING_GATES,
    STANDARD_FRAPPE_APPS,
    ProcessGraph,
    ProcessNode,
    ProcessTransition,
    SettingGate,
    WorkflowSpec,
    WorkflowTransitionRule,
    transition_fingerprint,
)

_WORKFLOW_COND_RE = re.compile(
    r"""^\s*doc\.([A-Za-z_][A-Za-z0-9_]*)\s*(==|!=|>=|<=|>|<|in)\s*(.+?)\s*$"""
)

_LANE_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Sales", ("sales", "customer", "quotation", "selling")),
    ("Purchasing", ("purchase", "supplier", "buying", "procurement")),
    ("Inventory", ("stock", "warehouse", "inventory", "material", "delivery")),
    ("Accounts", ("accounts", "billing", "invoice", "payment", "finance")),
    ("Manufacturing", ("manufacturing", "production", "bom", "work order")),
    ("HR & Payroll", ("hr", "payroll", "employee", "leave", "expense", "attendance")),
    ("Logistics / Fuel", ("tanker", "fuel", "fleet", "transport", "dispatch")),
    ("Maintenance", ("maintenance", "service", "calibration")),
    ("System / Admin", ("system manager", "administrator")),
)


class FrappeProcessExtractor:
    """Extract ProcessGraph (nodes, transitions, workflows, gates, cycles) statically."""

    def __init__(
        self,
        repo_root: Path,
        dep_index: DependencyAppIndex | None = None,
        *,
        include_dependency_flows: bool = True,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.dep_index = dep_index or _build_standalone_index(self.repo_root)
        self.include_dependency_flows = include_dependency_flows
        self.graph = ProcessGraph(
            custom_app_names=[a.name for a in self.dep_index.apps if a.is_custom],
            dependency_app_names=[a.name for a in self.dep_index.apps if not a.is_custom],
        )
        self._class_to_doctype: dict[str, str] = {}
        self._hook_handler_to_doctypes: dict[str, list[tuple[str, str]]] = {}
        self._overridden_methods: dict[str, str] = {}
        self._overridden_classes: dict[str, str] = {}
        self._workflows_by_doctype: dict[str, WorkflowSpec] = {}
        self._custom_fn_creates: dict[str, set[str]] = {}

    def extract(self) -> ProcessGraph:
        """Run all static extraction passes and return populated ProcessGraph."""
        self._scan_workflows()
        self.graph.workflows = dict(self._workflows_by_doctype)
        self._register_doctype_nodes()
        self._index_hooks_and_overrides()
        self._scan_python_flows()
        self._scan_dashboards()
        self._scan_schema_returns_and_amends()
        self._attach_setting_gates()
        self.graph.discover_cycles()
        return self.graph

    def _scan_workflows(self) -> None:
        """Extract Workflows from JSON fixtures and Python setup specs."""
        for app in self.dep_index.apps:
            root = Path(app.root)
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [
                    d for d in dirnames if d not in _SKIP_DIRS and (app.is_custom or d != "tests")
                ]
                for fname in filenames:
                    fpath = Path(dirpath) / fname
                    if fname.endswith(".json"):
                        self._parse_workflow_json(fpath)
                    elif fname.endswith(".py") and app.is_custom:
                        self._parse_workflow_python(fpath, app_root=root, app_name=app.name)

    def _parse_workflow_json(self, fpath: Path) -> None:
        try:
            raw = json.loads(fpath.read_text(encoding="utf-8", errors="replace"))
        except (OSError, json.JSONDecodeError):
            return
        records = raw if isinstance(raw, list) else ([raw] if isinstance(raw, dict) else [])
        for rec in records:
            if not isinstance(rec, dict) or rec.get("doctype") != "Workflow":
                continue
            if rec.get("is_active") == 0:
                continue
            dt = str(rec.get("document_type", "") or "").strip()
            if not dt:
                continue
            states, st_docstatus, st_updates = _parse_workflow_states_meta(rec.get("states"))
            rules: list[WorkflowTransitionRule] = []
            for tr in rec.get("transitions") or []:
                if not isinstance(tr, dict):
                    continue
                cond = str(tr.get("condition", "") or "").strip()
                parsed_f, parsed_op, parsed_v = _parse_workflow_condition(cond)
                allowed_list = _normalize_role_list(tr.get("allowed"))
                rules.append(
                    WorkflowTransitionRule(
                        state=str(tr.get("state", "") or "").strip(),
                        action=str(tr.get("action", "") or "").strip(),
                        next_state=str(tr.get("next_state", "") or "").strip(),
                        allowed_role=", ".join(allowed_list),
                        condition=cond,
                        machine_checkable=parsed_f is not None,
                        parsed_field=parsed_f,
                        parsed_op=parsed_op,
                        parsed_value=parsed_v,
                        allowed_roles=allowed_list,
                    )
                )
            self._workflows_by_doctype[dt] = WorkflowSpec(
                name=str(rec.get("workflow_name", "") or rec.get("name", dt)),
                doctype=dt,
                states=states,
                transitions=rules,
                state_docstatus=st_docstatus,
                state_update_fields=st_updates,
            )

    def _parse_workflow_python(
        self,
        py_path: Path,
        *,
        app_root: Path | None = None,
        app_name: str = "",
    ) -> None:
        try:
            text = py_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return
        if "transition" not in text.lower() and "workflow" not in text.lower():
            return
        tree = _safe_parse(text, py_path)
        if tree is None:
            return
        from indexer.frappe_static_eval import FrappeStaticEvaluator

        evaluator = FrappeStaticEvaluator(app_root=app_root, app_name=app_name)
        env: dict[str, Any] = evaluator.evaluate_module(tree)

        # 0) Dict-list workflow definitions (e.g. WORKFLOW_DEFINITIONS = [{"doctype": ...}])
        self._parse_dict_workflow_specs(tree, env, evaluator)

        # 1) Multi-workflow tuple-spec pattern inside setup functions or module globals:
        #    specs = (("Workflow Name", "DocType", "state_field", STATES, TRANSITIONS), ...)
        local_vals: list[Any] = list(env.values())
        for fn_node in tree.body:
            if not isinstance(fn_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            fn_env = dict(env)
            for sub in ast.walk(fn_node):
                if isinstance(sub, ast.Assign) and len(sub.targets) == 1:
                    if isinstance(sub.targets[0], ast.Name):
                        val = evaluator.eval_expr(sub.value, fn_env)
                        if val is not None:
                            fn_env[sub.targets[0].id] = val
                            local_vals.append(val)
                elif (
                    isinstance(sub, ast.AnnAssign)
                    and isinstance(sub.target, ast.Name)
                    and sub.value is not None
                ):
                    val = evaluator.eval_expr(sub.value, fn_env)
                    if val is not None:
                        fn_env[sub.target.id] = val
                        local_vals.append(val)
                elif isinstance(sub, ast.Call) and len(sub.args) >= 5:
                    arg_tuple = tuple(evaluator.eval_expr(a, fn_env) for a in sub.args[:5])
                    local_vals.append([arg_tuple])

        for candidate in local_vals:
            if not isinstance(candidate, (list, tuple)):
                continue
            for item in candidate:
                if not isinstance(item, (list, tuple)) or len(item) < 5:
                    continue
                wf_name, dt_name, _state_field, states_seq, trans_seq = item[:5]
                if (
                    not isinstance(wf_name, str)
                    or not isinstance(dt_name, str)
                    or not isinstance(trans_seq, (list, tuple))
                    or not trans_seq
                ):
                    continue
                parsed_states, st_docstatus, st_updates = _parse_workflow_states_meta(states_seq)
                parsed_rules: list[WorkflowTransitionRule] = []
                for tr in trans_seq:
                    if isinstance(tr, dict):
                        cond = str(tr.get("condition", "") or "").strip()
                        pf, pop, pv = _parse_workflow_condition(cond)
                        allowed_list = _normalize_role_list(tr.get("allowed"))
                        parsed_rules.append(
                            WorkflowTransitionRule(
                                state=str(tr.get("state", "") or ""),
                                action=str(tr.get("action", "") or ""),
                                next_state=str(tr.get("next_state", "") or ""),
                                allowed_role=", ".join(allowed_list),
                                condition=cond,
                                machine_checkable=pf is not None,
                                parsed_field=pf,
                                parsed_op=pop,
                                parsed_value=pv,
                                allowed_roles=allowed_list,
                            )
                        )
                    elif isinstance(tr, (list, tuple)) and len(tr) >= 4:
                        st_from, action_lbl, st_to, allowed_raw = tr[:4]
                        if not (isinstance(st_from, str) and isinstance(action_lbl, str)):
                            continue
                        allowed_list = _normalize_role_list(allowed_raw)
                        allowed_str = ", ".join(allowed_list)
                        cond = str(tr[4] or "").strip() if len(tr) > 4 else ""
                        pf, pop, pv = _parse_workflow_condition(cond)
                        parsed_rules.append(
                            WorkflowTransitionRule(
                                state=st_from,
                                action=action_lbl,
                                next_state=str(st_to or ""),
                                allowed_role=allowed_str,
                                condition=cond,
                                machine_checkable=pf is not None,
                                parsed_field=pf,
                                parsed_op=pop,
                                parsed_value=pv,
                                allowed_roles=allowed_list,
                            )
                        )
                if parsed_rules:
                    self._workflows_by_doctype[dt_name] = WorkflowSpec(
                        name=wf_name,
                        doctype=dt_name,
                        states=parsed_states,
                        transitions=parsed_rules,
                        state_docstatus=st_docstatus,
                        state_update_fields=st_updates,
                    )

        # 2) Legacy single-DocType dict-list pattern: `SPEC_TRANSITIONS = [...]`
        doc_type = _find_doc_type_hint(tree, env)
        raw_trans = None
        raw_states = None
        for name, val in env.items():
            low = name.lower()
            if "transition" in low and isinstance(val, list):
                raw_trans = val
            elif "state" in low and isinstance(val, list):
                raw_states = val
        if not doc_type or not raw_trans:
            return
        rules: list[WorkflowTransitionRule] = []
        for item in raw_trans:
            if not isinstance(item, dict):
                continue
            cond = str(item.get("condition", "") or "").strip()
            pf, pop, pv = _parse_workflow_condition(cond)
            rules.append(
                WorkflowTransitionRule(
                    state=str(item.get("state", "") or ""),
                    action=str(item.get("action", "") or ""),
                    next_state=str(item.get("next_state", "") or ""),
                    allowed_role=str(item.get("allowed", "") or ""),
                    condition=cond,
                    machine_checkable=pf is not None,
                    parsed_field=pf,
                    parsed_op=pop,
                    parsed_value=pv,
                )
            )
        if not rules:
            return
        states, st_docstatus, st_updates = _parse_workflow_states_meta(raw_states)
        self._workflows_by_doctype.setdefault(
            doc_type,
            WorkflowSpec(
                name=f"{doc_type} Workflow",
                doctype=doc_type,
                states=states,
                transitions=rules,
                state_docstatus=st_docstatus,
                state_update_fields=st_updates,
            ),
        )

    def _parse_dict_workflow_specs(
        self,
        tree: ast.Module,
        env: dict[str, Any],
        evaluator: Any,
    ) -> None:
        """Extract programmatic Workflow specs stored as lists of configuration dicts."""
        approved_default = str(env.get("APPROVED") or "Approved")
        cancelled_state = str(env.get("CANCELLED") or "Cancelled")
        template_edges = _collect_template_transition_calls(tree, env, evaluator)

        for val in env.values():
            if not isinstance(val, (list, tuple)) or not val:
                continue
            for item in val:
                if not isinstance(item, dict):
                    continue
                dt_name = str(item.get("doctype") or item.get("document_type") or "").strip()
                wf_name = str(item.get("workflow_name") or item.get("name") or "").strip()
                if not (dt_name and wf_name):
                    continue
                if "approvers" not in item and "transitions" not in item and "states" not in item:
                    continue

                approved_state = str(item.get("approved_state") or approved_default).strip()
                explicit_states, explicit_ds, explicit_upd = _parse_workflow_states_meta(
                    item.get("states")
                )
                extra_states = [
                    str(s).strip()
                    for s in (item.get("extra_states") or [])
                    if isinstance(s, str) and s.strip()
                ]
                states = explicit_states or list(
                    dict.fromkeys(
                        ["Draft", approved_state, *extra_states, "Rejected", cancelled_state]
                    )
                )
                st_docstatus = explicit_ds or {
                    "Draft": 0,
                    approved_state: 1,
                    "Rejected": 0,
                    cancelled_state: 2,
                }

                rules = _parse_explicit_dict_transitions(item.get("transitions"))
                if not rules:
                    rules = _synthesize_approval_transitions(
                        item=item,
                        approved_state=approved_state,
                        template_edges=template_edges,
                    )
                if rules:
                    self._workflows_by_doctype[dt_name] = WorkflowSpec(
                        name=wf_name,
                        doctype=dt_name,
                        states=states,
                        transitions=rules,
                        requesters=_normalize_role_list(item.get("requesters")),
                        direct_approvers=_normalize_role_list(item.get("direct")),
                        approvers=_normalize_role_list(item.get("approvers")),
                        state_docstatus=st_docstatus,
                        state_update_fields=explicit_upd,
                    )

    def _register_doctype_nodes(self) -> None:
        for dt_name, meta in self.dep_index.doctypes.items():
            cls_name = _doctype_to_class_name(dt_name)
            if cls_name:
                self._class_to_doctype[cls_name] = dt_name
            if meta.istable:
                continue
            roles = sorted({p.role for p in meta.permissions if p.permlevel == 0 and p.role})
            lane, lane_source = _assign_lane(dt_name, roles, meta.module)
            is_custom = self._is_custom_app_name(meta.app)
            wf = self._workflows_by_doctype.get(dt_name)
            self.graph.add_node(
                ProcessNode(
                    node_id=dt_name,
                    label=dt_name,
                    doctype=dt_name,
                    lane=lane,
                    lane_source=lane_source,
                    roles=roles,
                    is_custom=is_custom,
                    is_submittable=meta.is_submittable,
                    workflow=wf,
                    app=meta.app,
                )
            )
            if wf is not None:
                self._add_workflow_rework_edges(dt_name, wf, app=meta.app, is_custom=is_custom)

    def _add_workflow_rework_edges(
        self,
        dt_name: str,
        wf: WorkflowSpec,
        *,
        app: str,
        is_custom: bool,
    ) -> None:
        state_idx = {s: idx for idx, s in enumerate(wf.states)}
        for rule in wf.transitions:
            is_backward = (
                rule.state in state_idx
                and rule.next_state in state_idx
                and state_idx[rule.next_state] < state_idx[rule.state]
            )
            is_reject = any(
                tok in rule.action.lower() for tok in ("return", "reject", "rework", "revise")
            )
            if is_backward or is_reject:
                method = f"Workflow:{wf.name}.{rule.action}"
                self._emit_transition(
                    from_node=dt_name,
                    to_node=dt_name,
                    kind="Rework",
                    method=method,
                    app=app,
                    source_file=f"Workflow:{wf.name}",
                    source_line=1,
                    condition_text=f"{rule.state} -> {rule.next_state} ({rule.allowed_role})",
                    is_custom_app=is_custom,
                )

    def _index_hooks_and_overrides(self) -> None:
        for _app_name, bindings in self.dep_index.hooks_by_app.items():
            for dt, events in bindings.doc_events.items():
                if dt == "*":
                    continue
                for ev, handlers in events.items():
                    for dotted in handlers:
                        self._hook_handler_to_doctypes.setdefault(dotted, []).append((dt, ev))
            for orig, override in bindings.override_whitelisted_methods.items():
                self._overridden_methods[orig] = override
            for dt, cls_path in bindings.override_doctype_class.items():
                self._overridden_classes[dt] = cls_path
                cls_short = cls_path.rsplit(".", 1)[-1]
                self._class_to_doctype[cls_short] = dt
            for dt, cls_paths in bindings.extend_doctype_class.items():
                for cls_path in cls_paths:
                    self._overridden_classes.setdefault(dt, cls_path)
                    cls_short = cls_path.rsplit(".", 1)[-1]
                    self._class_to_doctype[cls_short] = dt

    def _scan_python_flows(self) -> None:
        self._register_helper_class_links()
        self._collect_custom_helper_creations()
        for app in self.dep_index.apps:
            if not app.is_custom and not self.include_dependency_flows:
                continue
            cache_file = self._proc_cache_file(app)
            if not app.is_custom and cache_file is not None and cache_file.is_file():
                if self._load_cached_app_transitions(cache_file, app):
                    continue

            before_count = len(self.graph.transitions)
            app_root = Path(app.root)
            is_custom = self._is_custom_app_name(app.name)
            for py_path in _iter_python_files(app_root, is_custom=app.is_custom):
                try:
                    text = py_path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                if "get_mapped_doc" not in text and "new_doc" not in text and "get_doc" not in text:
                    continue
                tree = _safe_parse(text, py_path)
                if tree is None:
                    continue
                rel = _safe_rel(py_path, app_root)
                mod_dotted = rel.removesuffix(".py").replace("/", ".")

                if "get_mapped_doc" in text:
                    self._extract_mappers_in_module(
                        tree,
                        app=app,
                        rel_path=rel,
                        mod_dotted=mod_dotted,
                        is_custom=is_custom,
                    )
                if "new_doc" in text or "get_doc" in text:
                    self._extract_handbuilt_in_module(
                        tree,
                        app=app,
                        rel_path=rel,
                        mod_dotted=mod_dotted,
                        is_custom=is_custom,
                    )
            if not app.is_custom and cache_file is not None:
                self._save_cached_app_transitions(cache_file, self.graph.transitions[before_count:])

    def _proc_cache_file(self, app: ResolvedApp) -> Path | None:
        if not self.dep_index.cache_dir or not app.commit_sha:
            return None
        return (
            Path(self.dep_index.cache_dir)
            / "dep_index"
            / f"{app.name}-proc-v2-{app.commit_sha[:12]}.json"
        )

    def _collect_custom_helper_creations(self) -> None:
        """Build 2-pass intra-app helper index mapping function names -> created DocTypes."""
        direct: dict[str, set[str]] = {}
        calls_out: dict[str, set[str]] = {}
        for app in self.dep_index.apps:
            if not app.is_custom:
                continue
            for py_path in _iter_python_files(Path(app.root), is_custom=True):
                try:
                    text = py_path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                if "def " not in text:
                    continue
                tree = _safe_parse(text, py_path)
                if tree is None:
                    continue
                for _cls, fn_node in _iter_function_scopes(tree):
                    fn_name = fn_node.name
                    if not fn_name or fn_name.startswith("__"):
                        continue
                    for call in _iter_calls(fn_node):
                        tgt, _ = _extract_doc_creation_target(tree, fn_node, call)
                        if tgt and tgt != "?":
                            direct.setdefault(fn_name, set()).add(tgt)
                        callee = _call_short_name(call.func)
                        if callee and callee != fn_name:
                            calls_out.setdefault(fn_name, set()).add(callee)
        resolved = {k: set(v) for k, v in direct.items()}
        for _ in range(3):
            changed = False
            for caller, callees in calls_out.items():
                for callee in callees:
                    if callee in resolved:
                        bucket = resolved.setdefault(caller, set())
                        before = len(bucket)
                        bucket.update(resolved[callee])
                        if len(bucket) > before:
                            changed = True
            if not changed:
                break
        self._custom_fn_creates = {k: v for k, v in resolved.items() if v}

    def _register_helper_class_links(self) -> None:
        """Propagate source DocType when a DocType controller instantiates HelperClass(self)."""
        for dt_name, meta in self.dep_index.doctypes.items():
            if not meta.controller_file:
                continue
            ctrl_path = Path(meta.controller_file)
            if not ctrl_path.is_file():
                continue
            try:
                tree = ast.parse(
                    ctrl_path.read_text(encoding="utf-8", errors="replace"),
                    filename=str(ctrl_path),
                )
            except (OSError, SyntaxError, ValueError):
                continue
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and node.args
                    and isinstance(node.args[0], ast.Name)
                    and node.args[0].id == "self"
                ):
                    short = _call_short_name(node.func)
                    if short and short[0].isupper():
                        self._class_to_doctype.setdefault(short, dt_name)

    def _load_cached_app_transitions(self, cache_file: Path, app: ResolvedApp) -> bool:
        try:
            raw_list = json.loads(cache_file.read_text(encoding="utf-8", errors="replace"))
        except (OSError, json.JSONDecodeError):
            return False
        if not isinstance(raw_list, list):
            return False
        is_custom = self._is_custom_app_name(app.name)
        for item in raw_list:
            if not isinstance(item, dict):
                continue
            try:
                tr = ProcessTransition(**item)
            except TypeError:
                continue
            tr.overridden_by = self._overridden_methods.get(tr.method)
            self._ensure_node_exists(tr.from_node, is_custom=is_custom, app=app.name)
            self._ensure_node_exists(tr.to_node, is_custom=is_custom, app=app.name)
            self.graph.add_transition(tr)
        return True

    @staticmethod
    def _save_cached_app_transitions(
        cache_file: Path, transitions: list[ProcessTransition]
    ) -> None:
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps([asdict(t) for t in transitions]), encoding="utf-8")
        except OSError:
            pass

    def _extract_mappers_in_module(
        self,
        tree: ast.Module,
        *,
        app: ResolvedApp,
        rel_path: str,
        mod_dotted: str,
        is_custom: bool,
    ) -> None:
        fn_defs = _collect_module_functions(tree)
        for scope_cls, fn_node in _iter_function_scopes(tree):
            dotted = (
                f"{mod_dotted}.{scope_cls}.{fn_node.name}"
                if scope_cls
                else f"{mod_dotted}.{fn_node.name}"
            )
            mapper_vars = _collect_mapper_var_dicts(fn_node)
            for call in _iter_calls(fn_node):
                if _call_short_name(call.func) != "get_mapped_doc":
                    continue
                self._record_mapped_doc_call(
                    call=call,
                    fn_node=fn_node,
                    fn_defs=fn_defs,
                    mapper_vars=mapper_vars,
                    dotted=dotted,
                    app_name=app.name,
                    rel_path=rel_path,
                    is_custom=is_custom,
                )

    def _record_mapped_doc_call(
        self,
        *,
        call: ast.Call,
        fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
        fn_defs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
        mapper_vars: dict[str, dict[str, Any]],
        dotted: str,
        app_name: str,
        rel_path: str,
        is_custom: bool,
    ) -> None:
        from_arg = _pos_or_kw(call, 0, "from_doctype")
        from_dt = _literal_str(from_arg)
        is_dynamic = from_dt is None
        from_node = from_dt or _default_param_str(fn_node, from_arg) or "?"

        map_arg = _pos_or_kw(call, 2, "table_maps")
        map_dict = _resolve_mapper_dict(map_arg, mapper_vars)

        target_dt, link_child, link_field, req_sub, partial = _inspect_mapper_dict(
            map_dict,
            source_dt=from_node,
            doctypes=self.dep_index.doctypes,
        )
        if not partial and _ast_dict_has_non_null_condition(map_arg):
            partial = True

        postproc_arg = _pos_or_kw(call, 4, "postprocess")
        if isinstance(postproc_arg, ast.Name) and postproc_arg.id in fn_defs:
            pp_link, pp_partial = _inspect_postprocess(
                fn_defs[postproc_arg.id],
                target_dt=target_dt,
                source_dt=from_node,
                doctypes=self.dep_index.doctypes,
            )
            if pp_link and not link_field:
                link_field = pp_link
            if pp_partial:
                partial = True

        to_node = target_dt or "?"
        if to_node == "?":
            is_dynamic = True
        self._ensure_node_exists(from_node, is_custom=is_custom, app=app_name)
        self._ensure_node_exists(to_node, is_custom=is_custom, app=app_name)

        self._emit_transition(
            from_node=from_node,
            to_node=to_node,
            kind="Mapper",
            method=dotted,
            app=app_name,
            source_file=rel_path,
            source_line=call.lineno,
            link_child_doctype=link_child,
            link_field=link_field,
            requires_submitted=req_sub,
            partial_allowed=partial,
            is_dynamic=is_dynamic,
            is_custom_app=is_custom,
            overridden_by=self._overridden_methods.get(dotted),
        )

    def _extract_handbuilt_in_module(
        self,
        tree: ast.Module,
        *,
        app: ResolvedApp,
        rel_path: str,
        mod_dotted: str,
        is_custom: bool,
    ) -> None:
        fn_defs = _collect_module_functions(tree)
        helper_sources: dict[str, str] = {}
        # 1-hop helper source propagation inside the same module.
        for cls_name, fn_node in _iter_function_scopes(tree):
            src_dt = self._infer_scope_source_doctype(cls_name, fn_node, rel_path, mod_dotted)
            for call in _iter_calls(fn_node):
                if isinstance(call.func, ast.Name) and call.func.id in fn_defs and src_dt:
                    helper_sources.setdefault(call.func.id, src_dt)

        for cls_name, fn_node in _iter_function_scopes(tree):
            dotted = (
                f"{mod_dotted}.{cls_name}.{fn_node.name}"
                if cls_name
                else f"{mod_dotted}.{fn_node.name}"
            )
            hook_sources = self._hook_handler_to_doctypes.get(dotted, [])
            is_wl = _has_whitelist_decorator(fn_node)
            scope_src = self._infer_scope_source_doctype(cls_name, fn_node, rel_path, mod_dotted)
            if not scope_src and not cls_name and fn_node.name in helper_sources:
                scope_src = helper_sources[fn_node.name]
            get_doc_sources = _collect_get_doc_sources(fn_node)
            var_links = _collect_var_appends_and_sets(fn_node)
            direct_created: list[str] = []

            for call in _iter_calls(fn_node):
                target_dt, target_var = _extract_doc_creation_target(tree, fn_node, call)
                if not target_dt:
                    continue
                if target_dt != "?":
                    direct_created.append(target_dt)

                if hook_sources:
                    sources = hook_sources
                    base_kind = "HookTrigger"
                elif scope_src:
                    sources = [(scope_src, fn_node.name)]
                    base_kind = "WhitelistedAPI" if is_wl else "HandBuilt"
                elif get_doc_sources:
                    sources = [(get_doc_sources[0], "get_doc")]
                    base_kind = "WhitelistedAPI" if is_wl else "HandBuilt"
                else:
                    sources = [(NEW_SENTINEL, "direct")]
                    base_kind = "WhitelistedAPI" if is_wl else "HandBuilt"

                assigned_fields = var_links.get(target_var, set())
                link_field, link_child, missing_target = self._validate_link_fields(
                    target_dt, assigned_fields, sources[0][0]
                )

                for src_dt, via in sources:
                    self._ensure_node_exists(src_dt, is_custom=is_custom, app=app.name)
                    self._ensure_node_exists(target_dt, is_custom=is_custom, app=app.name)
                    self._emit_transition(
                        from_node=src_dt,
                        to_node=target_dt,
                        kind=base_kind,
                        method=dotted,
                        app=app.name,
                        source_file=rel_path,
                        source_line=call.lineno,
                        link_child_doctype=link_child,
                        link_field=link_field,
                        is_custom_app=is_custom,
                        inferred_via=via,
                        overridden_by=self._overridden_methods.get(dotted),
                        missing_link_target=missing_target,
                    )

            # Propagate cross-module helper creations (e.g. Website RFQ -> HD Ticket)
            caller_srcs: list[str] = []
            if hook_sources:
                caller_srcs = [s for s, _ in hook_sources]
            elif scope_src:
                caller_srcs = [scope_src]
            elif direct_created:
                caller_srcs = [direct_created[0]]
            elif get_doc_sources:
                caller_srcs = [get_doc_sources[0]]
            if is_custom and self._custom_fn_creates and caller_srcs:
                for call in _iter_calls(fn_node):
                    callee = _call_short_name(call.func)
                    for h_dt in sorted(self._custom_fn_creates.get(callee, ())):
                        for caller_src in caller_srcs:
                            if h_dt == caller_src:
                                continue
                            self._ensure_node_exists(caller_src, is_custom=True, app=app.name)
                            self._ensure_node_exists(h_dt, is_custom=True, app=app.name)
                            self._emit_transition(
                                from_node=caller_src,
                                to_node=h_dt,
                                kind="WhitelistedAPI" if is_wl else "HandBuilt",
                                method=f"{dotted}->{callee}",
                                app=app.name,
                                source_file=rel_path,
                                source_line=call.lineno,
                                is_custom_app=True,
                                inferred_via=callee,
                            )

    def _infer_scope_source_doctype(
        self,
        cls_name: str,
        fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
        rel_path: str,
        mod_dotted: str,
    ) -> str:
        if cls_name:
            if cls_name in self._class_to_doctype:
                return self._class_to_doctype[cls_name]
            stem = Path(rel_path).stem
            guessed = _snake_to_title(stem)
            if guessed in self.dep_index.doctypes:
                return guessed
        # Check override_doctype_class / extend_doctype_class target by dotted class name
        if cls_name:
            full_cls = f"{mod_dotted}.{cls_name}"
            for dt, ov in self._overridden_classes.items():
                if ov == full_cls:
                    return dt
        # Check explicit doctype annotations / controller conventions
        for arg in (*fn_node.args.args, *fn_node.args.posonlyargs):
            if arg.annotation and isinstance(arg.annotation, ast.Constant):
                if isinstance(arg.annotation.value, str):
                    if arg.annotation.value in self.dep_index.doctypes:
                        return arg.annotation.value
        return ""

    def _validate_link_fields(
        self,
        target_dt: str,
        assigned_fields: set[str],
        source_dt: str,
    ) -> tuple[str | None, str | None, bool]:
        if source_dt == NEW_SENTINEL:
            return None, None, False
        meta = self.dep_index.doctypes.get(target_dt)
        if meta is None:
            return None, None, False
        # Direct Link on header matching source_dt.
        for fname, linked_dt in meta.link_fields.items():
            if linked_dt == source_dt and (not assigned_fields or fname in assigned_fields):
                return fname, None, False
        # Child table Link pointing back to source_dt.
        for _child_field, child_dt in meta.child_tables.items():
            c_meta = self.dep_index.doctypes.get(child_dt)
            if c_meta is None:
                continue
            for cf_name, linked_dt in c_meta.link_fields.items():
                if linked_dt == source_dt:
                    return cf_name, child_dt, False
        # Seeded Dynamic Link specs (Payment Entry Reference / Journal Entry Account)
        for spec in SEEDED_LINK_SPECS:
            if spec.target_doctype == target_dt and spec.doctype_field:
                return spec.name_field, spec.child_doctype, False
        return None, None, bool(meta.link_fields or meta.child_tables)

    def _scan_dashboards(self) -> None:
        for src_dt, dash in self.dep_index.dashboards.items():
            if src_dt not in self.dep_index.doctypes:
                continue
            src_meta = self.dep_index.doctypes[src_dt]
            non_std = dash.get("non_standard_fieldnames", {})
            for grp in dash.get("transactions", []):
                if not isinstance(grp, dict):
                    continue
                for target_dt in grp.get("items", []):
                    if target_dt not in self.dep_index.doctypes or target_dt == src_dt:
                        continue
                    is_custom = (
                        self._is_custom_app_name(src_meta.app)
                        or self._is_custom_app_name(self.dep_index.doctypes[target_dt].app)
                    )
                    lf: str | None = None
                    if isinstance(non_std, dict) and target_dt in non_std and non_std[target_dt]:
                        lf = str(non_std[target_dt][0])
                    elif dash.get("fieldname"):
                        lf = str(dash["fieldname"])
                    self._emit_transition(
                        from_node=src_dt,
                        to_node=target_dt,
                        kind="Dashboard",
                        method=f"{src_dt} dashboard",
                        app=src_meta.app,
                        source_file=src_meta.json_path,
                        source_line=1,
                        link_field=lf,
                        is_custom_app=is_custom,
                    )

    def _scan_schema_returns_and_amends(self) -> None:
        for dt_name, meta in self.dep_index.doctypes.items():
            if meta.istable or dt_name not in self.graph.nodes:
                continue
            is_custom = self._is_custom_app_name(meta.app)
            if "return_against" in meta.link_fields:
                self._emit_transition(
                    from_node=dt_name,
                    to_node=dt_name,
                    kind="Return",
                    method=f"{dt_name}.return_against",
                    app=meta.app,
                    source_file=meta.json_path,
                    source_line=1,
                    link_field="return_against",
                    is_custom_app=is_custom,
                )
            if meta.is_submittable or "amended_from" in meta.link_fields:
                self._emit_transition(
                    from_node=dt_name,
                    to_node=dt_name,
                    kind="Amend",
                    method=f"{dt_name}.amended_from",
                    app=meta.app,
                    source_file=meta.json_path,
                    source_line=1,
                    link_field="amended_from",
                    is_custom_app=is_custom,
                )
        for spec in SEEDED_LINK_SPECS:
            if spec.kind == "Return" and spec.child_doctype in self.graph.nodes:
                meta = self.dep_index.doctypes[spec.child_doctype]
                self._emit_transition(
                    from_node=spec.child_doctype,
                    to_node=spec.child_doctype,
                    kind="Return",
                    method=f"{spec.child_doctype}.{spec.name_field}",
                    app=meta.app,
                    source_file=meta.json_path,
                    source_line=1,
                    link_field=spec.name_field,
                    is_custom_app=self._is_custom_app_name(meta.app),
                )
        # Materialize dynamic payment reference links (e.g., PO/PI/SO/SI -> Payment Entry)
        if "Payment Entry" in self.graph.nodes:
            pe_meta = self.dep_index.doctypes.get("Payment Entry")
            for src_dt in sorted(PAYMENT_REF_TARGETS.get("Payment Entry Reference", ())):
                if src_dt not in self.graph.nodes:
                    continue
                src_meta = self.dep_index.doctypes.get(src_dt)
                self._emit_transition(
                    from_node=src_dt,
                    to_node="Payment Entry",
                    kind="Payment Reference",
                    method="Payment Entry Reference.reference_name",
                    app=pe_meta.app if pe_meta else "",
                    source_file=pe_meta.json_path if pe_meta else "",
                    source_line=1,
                    link_child_doctype="Payment Entry Reference",
                    link_field="reference_name",
                    requires_submitted=True,
                    is_custom_app=(
                        self._is_custom_app_name(pe_meta.app) if pe_meta else False
                    )
                    or (self._is_custom_app_name(src_meta.app) if src_meta else False),
                )

    def _attach_setting_gates(self) -> None:
        for s_dt, fname, val, effect, from_n, to_n, label in SEEDED_SETTING_GATES:
            if to_n in self.graph.nodes:
                self.graph.setting_gates.append(
                    SettingGate(
                        settings_doctype=s_dt,
                        fieldname=fname,
                        expected_value=val,
                        effect=effect,
                        from_node=from_n,
                        to_node=to_n,
                        plain_label=label,
                    )
                )

    def _is_custom_app_name(self, app_name: str) -> bool:
        if self.graph.custom_app_names:
            return app_name in self.graph.custom_app_names
        return app_name not in STANDARD_FRAPPE_APPS

    def _ensure_node_exists(self, node_id: str, *, is_custom: bool, app: str) -> None:
        if node_id in (NEW_SENTINEL, "?") or not node_id:
            return
        if node_id not in self.graph.nodes:
            meta = self.dep_index.doctypes.get(node_id)
            roles = (
                sorted({p.role for p in meta.permissions if p.permlevel == 0 and p.role})
                if meta
                else []
            )
            lane, lane_source = _assign_lane(node_id, roles, meta.module if meta else "")
            self.graph.add_node(
                ProcessNode(
                    node_id=node_id,
                    label=node_id,
                    doctype=node_id,
                    lane=lane,
                    lane_source=lane_source,
                    roles=roles,
                    is_custom=is_custom,
                    is_submittable=meta.is_submittable if meta else False,
                    app=meta.app if meta else app,
                )
            )

    def _emit_transition(
        self,
        *,
        from_node: str,
        to_node: str,
        kind: str,
        method: str,
        app: str,
        source_file: str,
        source_line: int,
        link_child_doctype: str | None = None,
        link_field: str | None = None,
        requires_submitted: bool = False,
        partial_allowed: bool = False,
        condition_text: str = "",
        is_dynamic: bool = False,
        is_custom_app: bool = False,
        inferred_via: str = "",
        overridden_by: str | None = None,
        missing_link_target: bool = False,
    ) -> None:
        fp = transition_fingerprint(from_node, to_node, kind, method)
        self.graph.add_transition(
            ProcessTransition(
                fingerprint=fp,
                from_node=from_node,
                to_node=to_node,
                kind=kind,
                method=method,
                app=app,
                source_file=source_file,
                source_line=source_line,
                link_child_doctype=link_child_doctype,
                link_field=link_field,
                requires_submitted=requires_submitted,
                partial_allowed=partial_allowed,
                condition_text=condition_text,
                is_dynamic=is_dynamic,
                is_custom_app=is_custom_app,
                inferred_via=inferred_via,
                overridden_by=overridden_by,
                missing_link_target=missing_link_target,
            )
        )


def extract_frappe_process_graph(
    repo_root: Path,
    dep_index: DependencyAppIndex | None = None,
    *,
    include_dependency_flows: bool = True,
) -> ProcessGraph:
    """Extract a ProcessGraph across a Frappe app and optional DependencyAppIndex."""
    return FrappeProcessExtractor(
        repo_root,
        dep_index=dep_index,
        include_dependency_flows=include_dependency_flows,
    ).extract()


def _build_standalone_index(root: Path) -> DependencyAppIndex:
    """Build a minimal single-app DependencyAppIndex without external network or siblings."""
    app_name = root.name
    for child in sorted(root.iterdir()):
        if child.is_dir() and child.name not in _SKIP_DIRS and (child / "hooks.py").is_file():
            app_name = child.name
            break
    app = ResolvedApp(name=app_name, root=str(root), source="custom", is_custom=True)
    snap = _scan_app_metadata(app)
    idx = DependencyAppIndex(
        root_app=app.name,
        apps=[app],
        doctypes=snap.doctypes,
        hooks_by_app={app.name: snap.hooks},
        dashboards=snap.dashboards,
    )
    for target_dt, fmeta in snap.custom_fields:
        idx.merge_custom_fields(target_dt, [fmeta])
    return idx


def _assign_lane(doctype: str, roles: list[str], module: str) -> tuple[str, str]:
    role_text = " ".join(roles).lower()
    if roles:
        for lane, kws in _LANE_KEYWORDS:
            if any(kw in role_text for kw in kws):
                return lane, "roles"
        return roles[0], "roles"
    hint_text = f"{doctype} {module}".lower()
    for lane, kws in _LANE_KEYWORDS:
        if any(kw in hint_text for kw in kws):
            return lane, "hint"
    return "Unassigned", "hint"


def _parse_workflow_condition(cond: str) -> tuple[str | None, str | None, Any]:
    if not cond:
        return None, None, None
    m = _WORKFLOW_COND_RE.match(cond)
    if not m:
        return None, None, None
    field, op, raw_val = m.groups()
    try:
        parsed_val = ast.literal_eval(raw_val)
    except (ValueError, SyntaxError):
        parsed_val = raw_val.strip("\"'")
    return field, op, parsed_val


def _iter_python_files(root: Path, *, is_custom: bool) -> list[Path]:
    del is_custom
    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS and d not in ("test", "tests")]
        for fname in filenames:
            if (
                fname.endswith(".py")
                and not fname.startswith("test_")
                and not fname.endswith("_test.py")
            ):
                out.append(Path(dirpath) / fname)
    return out


def _collect_template_transition_calls(
    tree: ast.Module,
    env: dict[str, Any],
    evaluator: Any,
) -> list[tuple[str, str, str]]:
    """Collect static `_transition(state, action, next_state, ...)` patterns in setup builders."""
    found: list[tuple[str, str, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or len(node.args) < 3:
            continue
        if _call_short_name(node.func) not in (
            "_transition",
            "make_transition",
            "append_transition",
        ):
            continue
        s0 = _literal_str(node.args[0])
        act = _literal_str(node.args[1])
        s1_raw = node.args[2]
        s1 = _literal_str(s1_raw) or (
            "{approved}"
            if isinstance(s1_raw, ast.Name) and "approved" in s1_raw.id.lower()
            else None
        )
        if not s1 and isinstance(s1_raw, ast.Name):
            eval_s1 = evaluator.eval_expr(s1_raw, env)
            if isinstance(eval_s1, str):
                s1 = eval_s1
        if s0 and act and s1:
            pair = (s0, act, s1)
            if pair not in found:
                found.append(pair)
    return found


def _parse_workflow_states_meta(
    raw_states: Any,
) -> tuple[list[str], dict[str, int], dict[str, str]]:
    """Extract ordered workflow states alongside optional `doc_status` and `update_field`."""
    states: list[str] = []
    docstatus_map: dict[str, int] = {}
    update_fields: dict[str, str] = {}
    if not isinstance(raw_states, (list, tuple)):
        return states, docstatus_map, update_fields
    for st in raw_states:
        if isinstance(st, (list, tuple)) and st and isinstance(st[0], str):
            sname = st[0].strip()
            if not sname:
                continue
            states.append(sname)
            if len(st) > 1 and isinstance(st[1], int) and not isinstance(st[1], bool):
                docstatus_map[sname] = st[1]
        elif isinstance(st, dict) and st.get("state"):
            sname = str(st["state"]).strip()
            if not sname:
                continue
            states.append(sname)
            if "doc_status" in st and st["doc_status"] is not None:
                try:
                    docstatus_map[sname] = int(st["doc_status"])
                except (TypeError, ValueError):
                    pass
            upd = str(st.get("update_field") or "").strip()
            if upd:
                update_fields[sname] = upd
        elif isinstance(st, str) and st.strip():
            states.append(st.strip())
    return states, docstatus_map, update_fields


def _parse_workflow_state_list(raw_states: Any) -> list[str]:
    return _parse_workflow_states_meta(raw_states)[0]


def _normalize_role_list(raw: Any) -> list[str]:
    """Normalize a string or sequence of Frappe role names without truncation."""
    if isinstance(raw, (list, tuple, set, frozenset)):
        items = [str(r).strip() for r in raw if isinstance(r, str) and r.strip()]
    elif isinstance(raw, str):
        items = [p.strip() for p in raw.split(",") if p.strip()]
    else:
        items = []
    return list(dict.fromkeys(r for r in items if r != "(+)"))


def _parse_explicit_dict_transitions(raw_trans: Any) -> list[WorkflowTransitionRule]:
    rules: list[WorkflowTransitionRule] = []
    if not isinstance(raw_trans, (list, tuple)):
        return rules
    for tr in raw_trans:
        if not isinstance(tr, dict):
            continue
        cond = str(tr.get("condition", "") or "").strip()
        pf, pop, pv = _parse_workflow_condition(cond)
        allowed_list = _normalize_role_list(tr.get("allowed"))
        rules.append(
            WorkflowTransitionRule(
                state=str(tr.get("state", "") or ""),
                action=str(tr.get("action", "") or ""),
                next_state=str(tr.get("next_state", "") or ""),
                allowed_role=", ".join(allowed_list),
                condition=cond,
                machine_checkable=pf is not None,
                parsed_field=pf,
                parsed_op=pop,
                parsed_value=pv,
                allowed_roles=allowed_list,
            )
        )
    return rules


def _synthesize_approval_transitions(
    *,
    item: dict[str, Any],
    approved_state: str,
    template_edges: list[tuple[str, str, str]],
) -> list[WorkflowTransitionRule]:
    direct = _normalize_role_list(item.get("direct"))
    approvers = _normalize_role_list(item.get("approvers"))
    roles_all = list(dict.fromkeys([*direct, *approvers]))
    role_summary = ", ".join(roles_all[:3]) + (" (+)" if len(roles_all) > 3 else "")

    base_edges = template_edges or [
        ("Draft", "Approve", approved_state),
        ("Draft", "Reject", "Rejected"),
        ("Rejected", "Approve", approved_state),
    ]
    rules: list[WorkflowTransitionRule] = []
    for src_s, action, dst_tpl in base_edges:
        dst_s = approved_state if dst_tpl == "{approved}" else dst_tpl
        rules.append(
            WorkflowTransitionRule(
                state=src_s,
                action=action,
                next_state=dst_s,
                allowed_role=role_summary,
                condition="",
                allowed_roles=list(roles_all),
            )
        )
    for ext in item.get("extra_transitions") or []:
        if not isinstance(ext, (list, tuple)) or len(ext) < 4:
            continue
        src_s, action, dst_s, roles_raw = ext[:4]
        if not (isinstance(src_s, str) and isinstance(action, str) and isinstance(dst_s, str)):
            continue
        ext_list = _normalize_role_list(roles_raw)
        rules.append(
            WorkflowTransitionRule(
                state=src_s,
                action=action,
                next_state=dst_s,
                allowed_role=", ".join(ext_list),
                condition="",
                allowed_roles=ext_list,
            )
        )
    return rules


def _safe_parse(text: str, py_path: Path) -> ast.Module | None:
    try:
        return ast.parse(text, filename=str(py_path))
    except (SyntaxError, ValueError):
        return None


def _collect_simple_env(tree: ast.Module) -> dict[str, Any]:
    env: dict[str, Any] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            if isinstance(stmt.targets[0], ast.Name):
                val = _ast_eval_permissive(stmt.value, env)
                if val is not None:
                    env[stmt.targets[0].id] = val
    return env


def _ast_eval_permissive(node: ast.AST, env: dict[str, Any]) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Lambda):
        return "<lambda>"
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.List):
        return [_ast_eval_permissive(e, env) for e in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_ast_eval_permissive(e, env) for e in node.elts)
    if isinstance(node, ast.Set):
        return [_ast_eval_permissive(e, env) for e in node.elts]
    if isinstance(node, ast.Dict):
        out: dict[Any, Any] = {}
        for k, v in zip(node.keys, node.values, strict=True):
            if k is None:
                spread = _ast_eval_permissive(v, env)
                if isinstance(spread, dict):
                    out.update(spread)
                continue
            kv = _ast_eval_permissive(k, env)
            if kv is not None:
                try:
                    out[kv] = _ast_eval_permissive(v, env)
                except TypeError:
                    pass
        return out
    return None


def _find_doc_type_hint(tree: ast.Module, env: dict[str, Any]) -> str:
    for val in env.values():
        if isinstance(val, dict) and isinstance(val.get("document_type"), str):
            return str(val["document_type"])
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values, strict=True):
                if (
                    isinstance(k, ast.Constant)
                    and k.value == "document_type"
                    and isinstance(v, ast.Constant)
                    and isinstance(v.value, str)
                ):
                    return v.value
    # Common Frappe setup helper signature: `def ensure_workflow(document_type="...")`
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for d in fn.args.defaults:
                if isinstance(d, ast.Constant) and isinstance(d.value, str) and " " in d.value:
                    return d.value
    return ""


def _collect_module_functions(
    tree: ast.Module,
) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    return {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _iter_function_scopes(
    tree: ast.Module,
) -> list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]]:
    scopes: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scopes.append(("", node))
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    scopes.append((node.name, item))
    return scopes


def _iter_calls(fn_node: ast.AST) -> list[ast.Call]:
    return [sub for sub in ast.walk(fn_node) if isinstance(sub, ast.Call)]


def _call_short_name(func: ast.AST) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _literal_str(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _pos_or_kw(call: ast.Call, pos: int, kw_name: str) -> ast.AST | None:
    for kw in call.keywords:
        if kw.arg == kw_name:
            return kw.value
    if len(call.args) > pos:
        return call.args[pos]
    return None


def _default_param_str(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef, expr: ast.AST | None
) -> str | None:
    if not isinstance(expr, ast.Name):
        return None
    params = [*fn_node.args.posonlyargs, *fn_node.args.args]
    defaults = fn_node.args.defaults
    offset = len(params) - len(defaults)
    for idx, arg in enumerate(params):
        if arg.arg == expr.id and idx >= offset:
            return _literal_str(defaults[idx - offset])
    return None


def _collect_mapper_var_dicts(fn_node: ast.AST) -> dict[str, dict[str, Any]]:
    env: dict[str, dict[str, Any]] = {}
    for stmt in ast.walk(fn_node):
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            t = stmt.targets[0]
            if isinstance(t, ast.Name) and isinstance(stmt.value, ast.Dict):
                parsed = _ast_eval_permissive(stmt.value, env)
                if isinstance(parsed, dict):
                    env[t.id] = parsed
            elif (
                isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id in env
            ):
                key = _literal_str(t.slice)
                val = _ast_eval_permissive(stmt.value, env)
                if key is not None and isinstance(val, dict):
                    env[t.value.id][key] = val
    return env


def _resolve_mapper_dict(
    map_arg: ast.AST | None, mapper_vars: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    if isinstance(map_arg, ast.Dict):
        parsed = _ast_eval_permissive(map_arg, mapper_vars)
        return parsed if isinstance(parsed, dict) else {}
    if isinstance(map_arg, ast.Name):
        return mapper_vars.get(map_arg.id, {})
    return {}


def _ast_dict_has_non_null_condition(node: ast.AST | None) -> bool:
    """Return True when a mapper dict AST sets a non-None `condition` callable or expr."""
    if not isinstance(node, ast.Dict):
        return False
    for k, v in zip(node.keys, node.values, strict=True):
        if _literal_str(k) == "condition":
            if not (isinstance(v, ast.Constant) and v.value is None):
                return True
        elif isinstance(v, ast.Dict) and _ast_dict_has_non_null_condition(v):
            return True
    return False


def _inspect_mapper_dict(
    map_dict: dict[str, Any],
    *,
    source_dt: str,
    doctypes: dict[str, DocTypeMeta],
) -> tuple[str | None, str | None, str | None, bool, bool]:
    target_dt: str | None = None
    link_child: str | None = None
    link_field: str | None = None
    requires_submitted = False
    partial_allowed = False

    for src_key, spec in map_dict.items():
        if not isinstance(spec, dict):
            continue
        candidate_dt = spec.get("doctype")
        if not isinstance(candidate_dt, str) or not candidate_dt:
            continue
        meta = doctypes.get(candidate_dt)
        is_child = (
            meta.istable if meta else (src_key.endswith(" Item") or candidate_dt.endswith(" Item"))
        )
        if not is_child and (target_dt is None or src_key == source_dt):
            target_dt = candidate_dt
        elif is_child:
            link_child = link_child or candidate_dt

        val_dict = spec.get("validation")
        if isinstance(val_dict, dict):
            docstatus = val_dict.get("docstatus")
            if docstatus == ["=", 1] or docstatus == 1:
                requires_submitted = True

        fmap = spec.get("field_map")
        if isinstance(fmap, dict):
            for _src_f, dst_f in fmap.items():
                if isinstance(dst_f, str) and (
                    dst_f == "against_sales_order"
                    or dst_f.startswith("prevdoc")
                    or dst_f in ("purchase_order", "sales_order", "material_request", "job_card")
                    or dst_f == _title_to_snake(source_dt)
                ):
                    link_field = link_field or dst_f

        cond = spec.get("condition")
        if cond is not None:
            partial_allowed = True

    return target_dt, link_child, link_field, requires_submitted, partial_allowed


def _inspect_postprocess(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    target_dt: str | None,
    source_dt: str,
    doctypes: dict[str, DocTypeMeta],
) -> tuple[str | None, bool]:
    link_field: str | None = None
    partial_allowed = False
    target_meta = doctypes.get(target_dt or "")
    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.Attribute) and isinstance(sub.attr, str):
            if target_meta and sub.attr in target_meta.link_fields:
                if target_meta.link_fields[sub.attr] == source_dt:
                    link_field = sub.attr
        if isinstance(sub, ast.Call) and _call_short_name(sub.func) == "append":
            partial_allowed = True
    return link_field, partial_allowed


def _has_whitelist_decorator(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in fn_node.decorator_list:
        name = _call_short_name(dec.func if isinstance(dec, ast.Call) else dec)
        if name == "whitelist":
            return True
    return False


def _collect_get_doc_sources(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    sources: list[str] = []
    for call in _iter_calls(fn_node):
        if _call_short_name(call.func) == "get_doc" and call.args:
            dt = _literal_str(call.args[0])
            if dt and dt not in sources:
                sources.append(dt)
    return sources


def _collect_var_appends_and_sets(fn_node: ast.AST) -> dict[str, set[str]]:
    fields_by_var: dict[str, set[str]] = {}
    for stmt in ast.walk(fn_node):
        if isinstance(stmt, ast.Assign):
            for t in stmt.targets:
                if (
                    isinstance(t, ast.Attribute)
                    and isinstance(t.value, ast.Name)
                    and t.attr != "flags"
                ):
                    fields_by_var.setdefault(t.value.id, set()).add(t.attr)
        elif isinstance(stmt, ast.Call) and isinstance(stmt.func, ast.Attribute):
            if (
                stmt.func.attr == "append"
                and isinstance(stmt.func.value, ast.Name)
                and len(stmt.args) >= 2
                and isinstance(stmt.args[1], ast.Dict)
            ):
                var = stmt.func.value.id
                for k in stmt.args[1].keys:
                    ks = _literal_str(k)
                    if ks:
                        fields_by_var.setdefault(var, set()).add(ks)
    return fields_by_var


def _extract_doc_creation_target(
    tree: ast.Module,
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    call: ast.Call,
) -> tuple[str | None, str]:
    short = _call_short_name(call.func)
    if short not in ("new_doc", "get_doc"):
        return None, ""
    if not call.args:
        return None, ""

    target_dt: str | None = None
    if short == "new_doc":
        target_dt = _literal_str(call.args[0])
    elif short == "get_doc" and isinstance(call.args[0], ast.Dict):
        for k, v in zip(call.args[0].keys, call.args[0].values, strict=True):
            if _literal_str(k) == "doctype":
                target_dt = _literal_str(v)
                break
    if not target_dt:
        return None, ""

    assigned_var = ""
    for stmt in ast.walk(fn_node):
        if isinstance(stmt, ast.Assign) and stmt.value is call and len(stmt.targets) == 1:
            if isinstance(stmt.targets[0], ast.Name):
                assigned_var = stmt.targets[0].id
                break
    _ = tree
    return target_dt, assigned_var


def _doctype_to_class_name(name: str) -> str:
    return "".join(part for part in re.split(r"[^A-Za-z0-9]+", name) if part)


def _snake_to_title(text: str) -> str:
    return " ".join(part.capitalize() for part in text.split("_") if part)


def _title_to_snake(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()


def _safe_rel(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)
