"""Training-only, source-bound memory execution for SPGCF on ogbn-arxiv.

The native view supplies all scientific arithmetic. This module extracts its
expressions by syntax and checkpoints segments for the backward pass.
An isolated Windows worker installs its process-private commit cap before importing
torch and then uses 'with install(model_module) as overlay:' around training.
"""
from __future__ import annotations

import ast
import copy
from contextvars import ContextVar
from functools import wraps
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]
MODEL = ROOT / 'src/spgcf.py'
MANIFEST = ROOT / 'config/main.json'
CAP_BYTES = 5 * 1024**3
_INSTALLED = None
_JK = None


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def info(path):
    return {'path': str(path), 'sha256': sha(path)}


def verify_sources(model_module, *, prefreeze=False):
    if Path(model_module.__file__).resolve() != MODEL:
        raise RuntimeError('Expected the SPGCF release model source')
    evidence = {'model': info(MODEL), 'overlay': info(HERE), 'prefreeze': bool(prefreeze)}
    if prefreeze:
        return evidence
    frozen = json.loads(MANIFEST.read_text(encoding='utf-8-sig'))
    if frozen.get('status') != 'frozen' or frozen.get('model_version') != 'SPGCF':
        raise RuntimeError('The SPGCF release is not frozen')
    expected = { (ROOT / p).resolve(): h for p, h in frozen['source_sha256'].items() }
    for p in (MODEL, HERE):
        if sha(p) != expected.get(p):
            raise RuntimeError('Frozen SPGCF memory execution binding mismatch: ' + str(p))
    evidence['manifest'] = info(MANIFEST)
    return evidence


def streamed_stack_amax(*inputs):
    # Keep PyTorch's original forward. Match amax backward, including ties,
    # without materializing either a depth-wide mask or a stacked gradient.
    global _JK
    if _JK is None:
        import torch

        class StreamedAmax(torch.autograd.Function):
            @staticmethod
            def forward(ctx, *xs):
                maximum = torch.stack(xs, dim=0).amax(dim=0)
                ctx.save_for_backward(*xs, maximum)
                return maximum

            @staticmethod
            def backward(ctx, grad_output):
                *xs, maximum = ctx.saved_tensors
                count = torch.zeros_like(maximum, dtype=torch.int64)
                for x in xs:
                    count.add_(x == maximum)
                share = grad_output / count
                return tuple(share * (x == maximum) for x in xs)

        _JK = StreamedAmax
    return _JK.apply(*inputs)


def _unique(values, label):
    values = list(values)
    if len(values) != 1:
        raise RuntimeError(f'Expected one {label}, got {len(values)}')
    return values[0]


def _assigned(stmt, name):
    return isinstance(stmt, ast.Assign) and any(
        isinstance(t, ast.Name) and t.id == name for t in stmt.targets)


def _index(stmts, name):
    return _unique((i for i, t in enumerate(stmts) if _assigned(t, name)), name)


def _digest(node):
    return hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()


def _body_with(node, start, end):
    return _unique((body for t in ast.walk(node) if isinstance(t, ast.If)
                    for body in (t.body, t.orelse) if any(_assigned(s, start) for s in body)
                    and any(_assigned(s, end) for s in body)), f'{start} through {end}')


def _extract_program(model_module, checkpoint_call):
    """Compile the unchanged arithmetic inside recomputed blocks in RAM."""
    source = MODEL.read_text(encoding='utf-8-sig')
    cls = _unique((t for t in ast.parse(source).body
                   if isinstance(t, ast.ClassDef) and t.name == 'SPGCF'), 'model class')
    view = _unique((t for t in cls.body if isinstance(t, ast.FunctionDef)
                    and t.name == '_forward_view'), '_forward_view')
    defs, spans = [], {}
    namespace = dict(vars(model_module))
    namespace['_model_jk'] = streamed_stack_amax
    native_digest = _digest(view)

    def extract(body, start, end, label, params, outs):
        segment = copy.deepcopy(body[start:end+1])
        tree = ast.Module(body=segment, type_ignores=[])
        fn = ast.parse(f'def _native_{label}({params}):\n return ({outs},)').body[0]
        fn.body[0] = ast.copy_location(fn.body[0], segment[-1])
        fn.body[0].lineno = segment[-1].end_lineno
        fn.body = segment + fn.body
        if _digest(tree) != _digest(ast.Module(body=fn.body[:-1], type_ignores=[])):
            raise RuntimeError('Arithmetic changed in ' + label)
        replacement = ast.parse(f'({outs},) = _model_cp_{label}({params})').body[0]
        body[start:end+1] = [ast.copy_location(replacement, segment[0])]
        defs.append(fn)
        spans[label] = {'start': segment[0].lineno, 'end': segment[-1].end_lineno,
                        'body_sha256': _digest(tree), 'inputs': params, 'outputs': outs}

    branch = _body_with(view, 'h_ego', 'h_loc_proj')
    local_start = _index(branch, 'h_ego')
    local_end = _index(branch, 'h_loc_proj')
    if local_end != len(branch)-1 or not 0 < local_start < local_end:
        raise RuntimeError('SPGCF heterophilic branch shape changed')
    raw_local = _digest(ast.Module(body=branch[local_start:], type_ignores=[]))
    gcn = _body_with(view, 'dir_input', 'h_dir_jk')
    jk = gcn[_index(gcn, 'h_dir_jk')]
    if _digest(jk.value) != _digest(ast.parse('torch.stack(dir_xs, dim=0).amax(dim=0)', mode='eval').body):
        raise RuntimeError('Expected original JK stack-amax')
    jk.value = ast.copy_location(ast.parse('_model_jk(*dir_xs)', mode='eval').body, jk.value)
    first = _index(gcn, 'hd')
    loop = _unique((t for t in gcn if isinstance(t, ast.For) and isinstance(t.target, ast.Name)
                    and t.target.id == 'ell'), 'directed layer loop')
    if not (isinstance(gcn[first+1], ast.If) and len(loop.body) == 3 and
            _assigned(loop.body[0], 'hd_next') and isinstance(loop.body[1], ast.If)):
        raise RuntimeError('Unexpected directed layer arithmetic')
    extract(loop.body, 0, 1, 'directed_next_complete',
            'self,ell,hd,out_op,in_op,directed,use_rfa,gammas,hd0', 'hd')
    extract(gcn, first, first+1, 'directed_first_complete',
            'self,dir_input,out_op,in_op,directed,use_rfa', 'hd')
    extract(branch, local_start, _index(branch, 'h_high'), 'highpass_view',
            'self,xp,p_in_g,high_op,gammas,use_rfa', 'h_ego,h_high')
    extract(branch, local_start, _index(branch, 'h_loc_proj'), 'local_view',
            'self,xp,p_in_g,high_op,gammas,use_rfa,prep,directed,sym_nl,x,small_hd_het,gate_in,regularized_het',
            'logits_l,w_g,h_loc_proj')
    extract(branch, 0, local_start-1, 'global_logits',
            'self,use_psgf,sym_nl,h_glob,prep,weights', 'logits_psgf')
    base = _index(view.body, 'h_g0')
    following = view.body[base+1]
    if not isinstance(following, ast.If) or getattr(following.test, 'id', '') != 'use_attn':
        raise RuntimeError('Unexpected global attention block')
    extract(view.body, base, base+1, 'global_base',
            'self,xp,p_in_g,use_attn,use_psgf,het_regime,sym_sl,sym_nl',
            'h_glob,att_in,w_att')
    module = ast.fix_missing_locations(ast.Module(body=defs+[view], type_ignores=[]))
    exec(compile(module, str(MODEL), 'exec'), namespace)
    for name in spans:
        namespace['_model_cp_'+name] = checkpoint_call(name, namespace['_native_'+name])
    evidence = {'native_view_ast': native_digest, 'native_local_ast': raw_local,
                'spans': spans, 'jk_line': jk.lineno, 'jk_forward': 'torch.stack(dir_xs,0).amax(0)',
                'jk_backward': 'int64 equality counts; (grad / count) * equality for each input'}
    return namespace[view.name], evidence


class MemoryOverlay:
    def __init__(self, model_module, *, force_for_check=False, prefreeze=False):
        self.source_binding = verify_sources(model_module, prefreeze=prefreeze)
        import torch
        from torch.utils.checkpoint import checkpoint
        active = ContextVar('model_arxiv_replay', default=False)
        self.calls = {'global_attention': 0, 'db_psgf': 0, 'directed_layer': 0}
        self._patches = []
        self._closed = False
        self.force_for_check = bool(force_for_check)

        def dispatch(name, func):
            self.calls[name] = 0

            @wraps(func)
            def run(owner, *args, **kwargs):
                if not active.get() or not owner.training or not torch.is_grad_enabled():
                    return func(owner, *args, **kwargs)
                self.calls[name] += 1

                def replay(*values):
                    token = active.set(True)
                    try:
                        return func(owner, *values, **kwargs)
                    finally:
                        active.reset(token)
                return checkpoint(replay, *args, use_reentrant=False, preserve_rng_state=True)
            return run

        cls = model_module.SPGCF
        raw = cls._forward_view
        compiled, self.ast_evidence = _extract_program(model_module, dispatch)

        @wraps(raw)
        def selected(owner, prep, confidence=None):
            eligible = (owner.training and torch.is_grad_enabled() and
                        (self.force_for_check or prep.get('name') == 'ogbn_arxiv'))
            if not eligible:
                return raw(owner, prep, confidence)
            if not (owner.local_conv == 'dir_gcn' and owner.reg_tier == 'standard'
                    and owner.dir_alpha == 'learned' and owner.relation_fusion == 'early_op'
                    and owner.protocol[0] and not owner.relation_names):
                raise RuntimeError('Unexpected SPGCF arxiv configuration')
            token = active.set(True)
            try:
                return compiled(owner, prep, confidence)
            finally:
                active.reset(token)

        try:
            self._replace(cls, '_forward_view', selected)
            self._replace(cls, '_db_psgf_propagate', dispatch('db_psgf', cls._db_psgf_propagate))
            for layer, name in [(model_module.LinearGlobalAttention, 'global_attention'),
                                (model_module.CoupledDirRFAConv, 'directed_layer')]:
                self._replace(layer, 'forward', dispatch(name, layer.forward))
        except BaseException:
            self.close()
            raise

    def _replace(self, owner, name, fn):
        self._patches.append((owner, name, getattr(owner, name), fn))
        setattr(owner, name, fn)

    def evidence(self):
        return {'schema': 'arxiv_activation_replay', 'source_binding': self.source_binding,
                'dataset': 'ogbn_arxiv', 'force_for_check': self.force_for_check,
                'training_only': True, 'evaluation_path': 'unmodified native view',
                'use_reentrant': False, 'preserve_rng_state': True,
                'checkpoint_calls': dict(self.calls), 'extraction': self.ast_evidence}

    def close(self):
        global _INSTALLED
        if self._closed:
            return
        for owner, name, original, fn in reversed(self._patches):
            if getattr(owner, name) is not fn:
                raise RuntimeError('Another patch replaced ' + name)
            setattr(owner, name, original)
        self._closed = True
        if _INSTALLED is self:
            _INSTALLED = None

    uninstall = close

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def install(model_module, *, force_for_check=False, prefreeze=False):
    global _INSTALLED
    if _INSTALLED is not None:
        raise RuntimeError('SPGCF arxiv execution layer already installed')
    _INSTALLED = MemoryOverlay(model_module, force_for_check=force_for_check, prefreeze=prefreeze)
    return _INSTALLED


def uninstall():
    if _INSTALLED is not None:
        _INSTALLED.close()
