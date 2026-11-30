"""Bounded research references for curved, three-dimensional defect elasticity.

These operators deliberately store consistent matrices for SMALL component
models. They do not replace any production operator or LTS algorithm. SI, FP64.
"""
from dataclasses import dataclass, replace
import math
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import sparse
from scipy.optimize import brentq
from .config import Material
from .recess_hex import evaluate_geometry, lagrange_values
from .tensor_hex import line_rule
from .dispersion import _determinant
from .lamb_profiles import LambProfile, fundamental_profile


def tensor_basis(order, points):
    """N[q,node], dN[q,reference_axis,node], arbitrary reference points."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError('Finite reference points must have shape (q,3)')
    values, derivatives = zip(*(lagrange_values(order, points[:, j]) for j in range(3)))
    n = np.einsum('qi,qj,qk->qijk', *values).reshape(len(points), -1)
    dn = np.stack([np.einsum('qi,qj,qk->qijk',
        *(derivatives[j] if j == axis else values[j] for j in range(3))).reshape(len(points), -1)
        for axis in range(3)], axis=1)
    return n, dn


def integration_rule(order, quadrature=6, *, gll=False):
    counts = (quadrature,)*3 if isinstance(quadrature, int) else tuple(quadrature)
    if len(counts) != 3 or any(type(q) is not int or not 2 <= q <= 16 for q in counts):
        raise ValueError('Use 2..16 quadrature points on each reference axis')
    if gll:
        nodes, weights, *_ = line_rule(order)
        rules = [(nodes, weights)]*3
    else:
        if min(counts) < order+1:
            raise ValueError('This reference requires at least p+1 Gauss points')
        rules = [leggauss(q) for q in counts]
    points = np.stack(np.meshgrid(*(r[0] for r in rules), indexing='ij'), axis=-1).reshape(-1, 3)
    weights = np.einsum('i,j,k->ijk', *(r[1] for r in rules)).ravel()
    return points, weights


def elastic_element(mesh, element, material=Material(), quadrature=6, *, gll=False):
    """Independent strain-matrix Gauss reference on the SAME polynomial geometry."""
    points, weights = integration_rule(mesh.order, quadrature, gll=gll)
    n, dn = tensor_basis(mesh.order, points)
    xyz, jac = evaluate_geometry(mesh, element, points)
    det = np.linalg.det(jac)
    if np.any(det <= 0) or not np.isfinite(jac).all():
        raise ValueError('Inverted or nonfinite curved element')
    # J[physical,reference], hence grad_x N = J^{-T} grad_reference N.
    grad = np.einsum('qri,qrn->qin', np.linalg.inv(jac), dn)
    nl = n.shape[1]; b = np.zeros((len(points), 6, 3*nl))
    for i in range(3):
        b[:, i, i*nl:(i+1)*nl] = grad[:, i]
    for row, (i, j) in enumerate(((1, 2), (0, 2), (0, 1)), 3):
        b[:, row, i*nl:(i+1)*nl] = grad[:, j]
        b[:, row, j*nl:(j+1)*nl] = grad[:, i]
    lam, mu = material.lame
    c = np.diag([2*mu]*3+[mu]*3); c[:3, :3] += lam
    volume = weights*det
    k = np.einsum('qsi,st,qtj,q->ij', b, c, b, volume, optimize=True)
    mass = material.density_kg_m3*np.einsum('qi,qj,q->ij', n, n, volume, optimize=True)
    return k, mass, dict(volume_m3=float(volume.sum()),
        minimum_jacobian_m3=float(det.min()), maximum_jacobian_condition=float(np.linalg.cond(jac).max()))


@dataclass
class ElasticReference:
    mesh: object
    stiffness: object
    mass: object
    report: dict


def assemble_reference(mesh, material=Material(), quadrature=6, *, gll=False, max_dofs=12000):
    """Strict component-only allocation bound; no production-sized assembly."""
    ns = len(mesh.points_m); ne = len(mesh.element_nodes); nl = (mesh.order+1)**3
    predicted = ne*(3*nl)**2*24 + ne*nl**2*24 + 64*2**20
    if 3*ns > min(max_dofs, 12000) or predicted > 512*2**20:
        raise MemoryError('Small defect reference exceeds 12k DOF / 512 MiB assembly forecast')
    kr, kc, kv, mr, mc, mv = [], [], [], [], [], []
    volume = 0.; minimum = math.inf; condition = 0.
    for e, ids in enumerate(mesh.element_nodes):
        k, m, info = elastic_element(mesh, e, material, quadrature, gll=gll)
        vd = np.concatenate([ids+c*ns for c in range(3)])
        kr.append(np.repeat(vd, len(vd))); kc.append(np.tile(vd, len(vd))); kv.append(k.ravel())
        mr.append(np.repeat(ids, len(ids))); mc.append(np.tile(ids, len(ids))); mv.append(m.ravel())
        volume += info['volume_m3']; minimum = min(minimum, info['minimum_jacobian_m3'])
        condition = max(condition, info['maximum_jacobian_condition'])
    def matrix(r, c, v, n):
        result = sparse.coo_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(n,n)).tocsr()
        result.eliminate_zeros()
        return result
    k = matrix(kr,kc,kv,3*ns); m = matrix(mr,mc,mv,ns)
    return ElasticReference(mesh, k, sparse.block_diag([m]*3, format='csr'),
        dict(rule='GLL' if gll else 'Gauss', quadrature=mesh.order+1 if gll else quadrature,
             mass='GLL diagonal' if gll else 'full consistent', volume_m3=volume,
             minimum_jacobian_m3=minimum, maximum_jacobian_condition=condition,
             dofs=3*ns, elements=ne, assembly_forecast_bytes=predicted))


def surface_interpolation(mesh, xy, surface='top'):
    """Inverse-map a real exposed face. The adjoint is the force transfer.

    A bottom point above an excavated hole is rejected, never tied to its floor.
    """
    xy = np.asarray(xy, dtype=float)
    if surface not in ('top','bottom') or xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError('Surface interpolation requires top/bottom and finite xy coordinates')
    faces = [(e, side) for name,e,axis,side in mesh.boundary_faces if name == surface and axis == 2]
    rows, cols, data = [], [], []; q = mesh.order+1
    for row, target in enumerate(xy):
        found = False
        for e, side in faces:
            ids = np.take(mesh.element_nodes[e].reshape((q,)*3), 0 if side == 0 else -1, axis=2).ravel()
            # Polynomial curves can overshoot their control-node box: pad conservatively.
            coords = mesh.points_m[ids,:2]; pad = .05*np.ptp(coords,axis=0)+1e-12
            if np.any(target < coords.min(axis=0)-pad) or np.any(target > coords.max(axis=0)+pad):
                continue
            ref = np.array([0.,0.,-1. if side == 0 else 1.])
            for _ in range(16):
                p,j = evaluate_geometry(mesh,e,ref[None]); residual = p[0,:2]-target
                if np.linalg.norm(residual) < 1e-13:
                    break
                ref[:2] = np.clip(ref[:2]-np.linalg.solve(j[0,:2,:2],residual),-1.,1.)
            p,_ = evaluate_geometry(mesh,e,ref[None])
            if np.max(abs(ref[:2])) <= 1+1e-9 and np.linalg.norm(p[0,:2]-target) < 1e-12:
                weights = tensor_basis(mesh.order,ref[None])[0][0]
                keep = abs(weights) > 1e-15
                rows.extend([row]*int(keep.sum())); cols.extend(mesh.element_nodes[e][keep]); data.extend(weights[keep])
                found = True; break
        if not found:
            raise ValueError(f'Point {target.tolist()} has no exposed {surface} face')
    return sparse.coo_matrix((data,(rows,cols)),shape=(len(xy),len(mesh.points_m))).tocsr()


def research_lamb_profile(frequency_hz, thickness_m, mode, material=Material()):
    """Exact traction-root extension for the audit only, below f*t/cT=0.49.

    Production's deliberately restricted root finder is left unchanged.
    Every returned profile must pass the traction and Navier checks.
    """
    cl,ct = material.bulk_speeds_m_s; fd=frequency_hz*thickness_m/ct
    if not 1e-4 <= fd < .49 or mode not in ('S0','A0'):
        raise ValueError('Audit covers fundamental S0/A0 below first higher-mode cutoff only')
    if fd <= .25:
        return fundamental_profile(frequency_hz,thickness_m,mode,material)
    h=thickness_m/2; w=2*math.pi*frequency_hz*h/ct
    lo,hi=(w*ct/cl*(1+1e-9),w*(1-1e-9)) if mode=='S0' else (w*(1+1e-9),max(10*math.sqrt(w),20*w))
    grid=np.geomspace(lo,hi,1024); values=[_determinant(x,w,ct/cl,mode) for x in grid]
    roots=[brentq(_determinant,a,b,args=(w,ct/cl,mode),xtol=1e-13,rtol=1e-12)
           for a,b,fa,fb in zip(grid[:-1],grid[1:],values[:-1],values[1:]) if fa*fb<0]
    if len(roots)!=1:
        raise ArithmeticError('Fundamental traction-root bracket is ambiguous')
    kh=roots[0]; alpha=np.sqrt(complex((w*ct/cl)**2-kh**2)); beta=np.sqrt(complex(w*w-kh*kh)); d=beta*beta-kh*kh
    boundary=(np.array([[-2j*kh*alpha*np.sin(alpha),d*np.sin(beta)],[-d*np.cos(alpha),2j*kh*beta*np.cos(beta)]])
              if mode=='S0' else np.array([[2j*kh*alpha*np.cos(alpha),d*np.cos(beta)],[-d*np.sin(alpha),-2j*kh*beta*np.sin(beta)]]))
    boundary/=np.linalg.norm(boundary); coefficients=np.linalg.svd(boundary)[2][-1].conj()
    residual=float(np.linalg.norm(boundary@coefficients))
    result=LambProfile(frequency_hz,thickness_m,mode,material,kh/h,alpha,beta,coefficients,1.,residual)
    result=replace(result,normalization=float(np.max(abs(result.fields(np.linspace(-h,h,65))[0]))))
    traction=np.linalg.norm(result.traction(np.array([-h,h])))/(material.young_pa*result.wavenumber_rad_m)
    if residual>1e-9 or traction>1e-9 or result.navier_relative_residual(np.linspace(-h,h,17))>1e-9:
        raise ArithmeticError('Extended Lamb profile fails exact physical identities')
    return result


def incident_displacement(xyz,frequency_hz,thickness_m,mode,material=Material(),angle_rad=0.,amplitude_m=1e-9):
    """Analytical Lamb/SH0 field, exp(+i omega t), rotated in the plate plane."""
    xyz=np.asarray(xyz); rotation=np.array([[math.cos(angle_rad),-math.sin(angle_rad),0.],
        [math.sin(angle_rad),math.cos(angle_rad),0.],[0.,0.,1.]])
    along=xyz@rotation[:,0]
    if mode=='SH0':
        k=2*math.pi*frequency_hz/material.bulk_speeds_m_s[1]
        u=np.zeros((3,len(xyz)),complex); u[1]=1.
    else:
        profile=research_lamb_profile(frequency_hz,thickness_m,mode,material)
        k=profile.wavenumber_rad_m; u=profile.fields(xyz[:,2]-thickness_m/2)[0].conj()
    return (amplitude_m*(rotation@u)*np.exp(-1j*k*along)).ravel()


def difference_metrics(value,reference,*,absolute_floor=0.):
    """No phase, amplitude or timing fitting. Near-zero denominators are flagged."""
    a,b=np.asarray(value),np.asarray(reference)
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all() or absolute_floor<0 or not math.isfinite(absolute_floor):
        raise ValueError('Differences require matching finite arrays and a nonnegative finite reference floor')
    absolute=float(np.linalg.norm(a-b)); scale=float(np.linalg.norm(b))
    return dict(absolute_l2=absolute, reference_l2=scale,
        relative_percent=100*absolute/scale if scale>absolute_floor else None,
        near_zero_reference=bool(scale<=absolute_floor))


def elastic_fields(mesh,displacement,material=Material(),quadrature=6):
    """Complex harmonic strain/stress and time-average elastic energy density.

    Values are at interior Gauss points. No extrapolated corner-stress maxima.
    """
    ns=len(mesh.points_m);u=np.asarray(displacement).reshape(3,ns)
    reference,_=integration_rule(mesh.order,quadrature);_,dn=tensor_basis(mesh.order,reference)
    xyzs=[];strains=[];stresses=[];energy=[];lam,mu=material.lame
    for e,ids in enumerate(mesh.element_nodes):
        xyz,jac=evaluate_geometry(mesh,e,reference)
        grad_n=np.einsum('qri,qrn->qin',np.linalg.inv(jac),dn)
        gradient=np.einsum('cn,qjn->qcj',u[:,ids],grad_n)
        strain=(gradient+gradient.swapaxes(1,2))/2
        stress=2*mu*strain+lam*np.trace(strain,axis1=1,axis2=2)[:,None,None]*np.eye(3)
        xyzs.append(xyz);strains.append(strain);stresses.append(stress)
        energy.append(.25*np.real(np.einsum('qij,qij->q',strain.conj(),stress)))
    return dict(xyz_m=np.asarray(xyzs),strain=np.asarray(strains),stress_pa=np.asarray(stresses),
        mean_elastic_energy_density_j_m3=np.asarray(energy))
