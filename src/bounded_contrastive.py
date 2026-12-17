"""Exact GRACE anchor loss with all-node negatives and bounded workspace.

Inputs are the already normalized projected views and the SAME sampled anchor
indices used by the caller. This module does not sample anchors, normalize
views, alter augmentations, or drop negatives. Forward and backward stream at
most 16 anchors; backward recomputes probabilities instead of retaining B x N
or B x 2N activations for the sampled-anchor batch.
"""
from cache_io import atomic_json, file_hash
from pathlib import Path
PROJECT=Path(__file__).resolve().parents[1]
import math

import torch
from torch.autograd import Function
from torch.autograd.function import once_differentiable


def _scores(a, z, indices, temperature):
    query = a.index_select(0, indices)
    within = torch.mm(query, a.T).div_(temperature)
    cross = torch.mm(query, z.T).div_(temperature)
    rows = torch.arange(len(indices), device=indices.device)
    within[rows, indices] = -torch.inf
    denominator = torch.logaddexp(torch.logsumexp(within, dim=1),
                                 torch.logsumexp(cross, dim=1))
    return query, within, cross, denominator, rows


class _BoundedGRACE(Function):
    @staticmethod
    def forward(ctx, h1, h2, anchors, temperature, anchor_chunk):
        # N-1 prevents even a small graph from materializing an N x N block.
        chunk = min(int(anchor_chunk), 16, h1.shape[0] - 1)
        total = h1.new_zeros(())
        for a, z in ((h1, h2), (h2, h1)):
            for indices in anchors.split(chunk):
                query, within, cross, denominator, rows = _scores(a, z, indices, temperature)
                total.add_((denominator - cross[rows, indices]).sum())
                del query, within, cross, denominator, rows
        ctx.save_for_backward(h1, h2, anchors)
        ctx.temperature, ctx.chunk = temperature, chunk
        return total / (2 * anchors.numel())

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        h1, h2, anchors = ctx.saved_tensors
        grad1, grad2 = torch.zeros_like(h1), torch.zeros_like(h2)
        for a, z, da, dz in ((h1, h2, grad1, grad2), (h2, h1, grad2, grad1)):
            for indices in anchors.split(ctx.chunk):
                query, within, cross, denominator, rows = _scores(a, z, indices, ctx.temperature)
                # Derivatives with respect to both logit blocks. Self-view
                # diagonal stays exactly zero; cross-view positive stays in
                # the denominator and contributes the additional -1 term.
                within.sub_(denominator[:, None]).exp_()
                cross.sub_(denominator[:, None]).exp_()
                cross[rows, indices] -= 1
                query_gradient = torch.mm(within, a)
                query_gradient.addmm_(cross, z)
                da.index_add_(0, indices, query_gradient)
                # All nodes receive their candidate-role gradients, including
                # nodes absent from the sampled anchor set. addmm_ avoids an
                # additional N x d temporary for each candidate update.
                da.addmm_(within.T, query)
                dz.addmm_(cross.T, query)
                del query, within, cross, denominator, rows, query_gradient
        scale = grad_output / (2 * anchors.numel() * ctx.temperature)
        grad1.mul_(scale)
        grad2.mul_(scale)
        return grad1, grad2, None, None, None


def grace_all_node_loss(h1, h2, anchors, temperature=0.5, anchor_chunk=16):
    """Symmetric sampled-anchor GRACE loss, exact all-node-negative objective.

    h1/h2: equally shaped [N,d] normalized projections, floating point.
    anchors: the caller's existing nonempty LongTensor, not resampled here.
    temperature: the original fixed positive GRACE tau.
    anchor_chunk: 1..16. Only first-order reverse-mode gradients are required
    by the original Adam optimizer; double backward is explicitly unsupported.

    For each direction and anchor i the loss is
      -<a_i,z_i>/tau + log(sum_{j != i} exp(<a_i,a_j>/tau)
                            + sum_j exp(<a_i,z_j>/tau)).
    The returned scalar averages over the same 2*B terms as the dense-anchor
    implementation. Arithmetic O(B*N*d), workspace O(16*N + N*d), no N x N.
    """
    if h1.ndim != 2 or h1.shape != h2.shape or h1.shape[0] < 2:
        raise ValueError('GRACE views must share shape [N,d] with N >= 2')
    if h1.dtype != h2.dtype or h1.device != h2.device or not h1.is_floating_point():
        raise ValueError('GRACE views must have the same floating dtype and device')
    if anchors.ndim != 1 or not anchors.numel() or anchors.dtype != torch.long:
        raise ValueError('anchors must be a nonempty one-dimensional LongTensor')
    if anchors.device != h1.device or bool(((anchors < 0) | (anchors >= len(h1))).any()):
        raise ValueError('Anchor indices must address nodes on the same device')
    if isinstance(temperature, torch.Tensor) and temperature.requires_grad:
        raise ValueError('This implementation preserves the original fixed GRACE temperature')
    temperature = float(temperature)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('temperature must be finite and positive')
    if not 1 <= int(anchor_chunk) <= 16:
        raise ValueError('anchor_chunk must be in [1,16]')
    return _BoundedGRACE.apply(h1, h2, anchors, temperature, int(anchor_chunk))


def analytical_memory(n=169343, anchors=256, width=128, element_bytes=4, chunk=16):
    """Tensor-size arithmetic, not a measured RSS or an observed OOM claim."""
    bn = anchors*n*element_bytes
    qn = min(chunk, 16, n-1)*n*element_bytes
    return {'kind': 'analytical tensor-storage estimate, not measured peak RSS or OOM',
            'N': n, 'B': anchors, 'd': width, 'element_bytes': element_bytes,
            'original_saved_two_direction_logsumexp_inputs_bytes': 4*bn,
            'original_saved_inputs_plus_current_within_cross_bytes': 6*bn,
            'bounded_two_live_score_or_probability_blocks_bytes': 2*qn,
            'bounded_conservative_four_block_workspace_bytes': 4*qn,
            'view_gradient_outputs_bytes': 2*n*width*element_bytes,
            'reduction_in_two_score_blocks_ratio': anchors/min(chunk,16,n-1),
            'excluded': 'encoder/projection activations, normalized views, graph storage, BLAS workspace and allocator overhead; these are not eliminated by this loss backend'}


def _reference(h1, h2, anchors, temperature):
    """Independent ordinary PyTorch expression, one anchor at a time."""
    losses = []
    candidates = torch.arange(len(h1), device=h1.device)
    for a, z in ((h1,h2),(h2,h1)):
        for anchor in anchors:
            within = (a[anchor:anchor+1] @ a.T).reshape(-1) / temperature
            cross = (a[anchor:anchor+1] @ z.T).reshape(-1) / temperature
            # Removing the self candidate is equivalent to its -inf mask and
            # keeps this reference independent of the production mask update.
            denominator = torch.logsumexp(torch.cat([within[candidates != anchor], cross]), dim=0)
            losses.append(denominator-cross[anchor])
    return torch.stack(losses).mean()


def numerical_check():
    import torch.nn.functional as F
    torch.set_num_threads(8)
    cases = []
    for dtype in (torch.float64, torch.float32):
        for n, d, anchor_values in ((13,7,[0,3,8,12]), (13,7,list(range(13))),
                                    (13,7,[2,2,8,11]), (2,3,[0]), (19,5,[1,5,9,17])):
            for temperature in (0.05, 0.5, 1.7):
                for chunk in (1, 3, 16):
                    torch.manual_seed(413)
                    x1 = torch.randn(n,d,dtype=dtype,requires_grad=True)
                    x2 = torch.randn(n,d,dtype=dtype,requires_grad=True)
                    # Shared projection parameters test propagation through
                    # normalization/projection, not just detached h gradients.
                    weight = torch.randn(d,d,dtype=dtype,requires_grad=True)
                    h1,h2 = F.normalize(x1@weight,dim=1), F.normalize(x2@weight,dim=1)
                    anchors = torch.tensor(anchor_values, dtype=torch.long)
                    saved_shapes=[]
                    def pack(tensor):
                        saved_shapes.append(list(tensor.shape));return tensor
                    with torch.autograd.graph.saved_tensors_hooks(pack,lambda value:value):
                        actual = grace_all_node_loss(h1,h2,anchors,temperature,chunk)
                    assert saved_shapes == [list(h1.shape),list(h2.shape),list(anchors.shape)]
                    expected = _reference(h1,h2,anchors,temperature)
                    ga = torch.autograd.grad(actual,(h1,h2,x1,x2,weight),retain_graph=True)
                    ge = torch.autograd.grad(expected,(h1,h2,x1,x2,weight))
                    forward_error = float((actual-expected).detach().abs())
                    gradient_error = max(float((a-b).abs().max()) for a,b in zip(ga,ge))
                    tol = 1e-11 if dtype == torch.float64 else 3e-5
                    assert forward_error<tol and gradient_error<tol,(dtype,n,temperature,chunk,forward_error,gradient_error)
                    unselected = torch.ones(n,dtype=torch.bool);unselected[anchors]=False
                    all_candidates_receive_grad = (bool(ga[0][unselected].abs().sum()>0)
                                                   if unselected.any() else True)
                    assert all_candidates_receive_grad
                    cases.append({'dtype':str(dtype),'N':n,'d':d,'anchors':anchor_values,
                                  'temperature':temperature,'chunk':min(chunk,16,n-1),
                                  'forward_abs_error':forward_error,'all_gradient_max_abs_error':gradient_error,
                                  'unselected_negative_nodes_have_gradients':all_candidates_receive_grad,
                                  'saved_tensor_shapes':saved_shapes,'passed':True})
    torch.manual_seed(73)
    a=torch.randn(5,3,dtype=torch.float64,requires_grad=True)
    b=torch.randn(5,3,dtype=torch.float64,requires_grad=True)
    indices=torch.tensor([0,3],dtype=torch.long)
    finite_difference = torch.autograd.gradcheck(lambda x,y:grace_all_node_loss(x,y,indices,.7,2),
                                               (a,b),eps=1e-6,atol=1e-5,rtol=1e-4)
    assert finite_difference
    return {'status':'pass','training_performed':False,'optimizer_updates':0,
            'source_sha256':file_hash(__file__),'reference':'independent one-anchor PyTorch logsumexp with self term removed',
            'cases':cases,'finite_difference_gradcheck':bool(finite_difference),
            'memory_estimate':analytical_memory()}


if __name__=='__main__':
    import json
    result=numerical_check()
    atomic_json(PROJECT/'audit'/'bounded_grace_numerical_check.json',result)
    print(json.dumps({'status':result['status'],'cases':len(result['cases']),
                      'max_forward_error':max(c['forward_abs_error'] for c in result['cases']),
                      'max_gradient_error':max(c['all_gradient_max_abs_error'] for c in result['cases']),
                      'finite_difference_gradcheck':result['finite_difference_gradcheck'],
                      'memory_estimate':result['memory_estimate']},indent=2))
