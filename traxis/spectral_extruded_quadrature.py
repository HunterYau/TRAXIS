"""Separate exact-in-thickness Q2 partial assembly; references remain intact.

The existing six-point XY rule is unchanged. For a verified extrusion and
element-constant constitutive tensors, all thickness integrands have degree
at most four. Gauss-3 and Gauss-6 therefore evaluate the same bilinear forms.
This does not use diagonal/GLL PZT mass or a reduced displacement space.
"""
import numpy as np
from numpy.polynomial import Polynomial
from traxis.tensor_hex import line_rule
from traxis.spectral_partial import TensorReference, evaluate, integrate
from traxis.gpu_compact_pzt_geometry import compress_geometry


def thickness_basis():
    nodes=line_rule(2)[0];x,w=np.polynomial.legendre.leggauss(3)
    polys=[Polynomial.fromroots(np.delete(nodes,i))/np.prod(nodes[i]-np.delete(nodes,i)) for i in range(3)]
    return np.array([p(x) for p in polys]).T,np.array([p.deriv()(x) for p in polys]).T,w


class ExtrudedTensorReference(TensorReference):
    """Exact 6 x 6 x 3 reference, restricted to verified Q2 extrusions."""
    def __init__(self,reference):
        if reference.mesh.order!=2:raise ValueError('Q2 only')
        packed,weight,wz,report=compress_geometry(reference)
        # Check each element, not just an aggregate reconstruction norm.
        xy=packed[:,:-1].reshape(-1,6,6,2,2);zz=packed[:,-1]
        expected=np.zeros_like(reference.inverse)
        expected[...,:2,:2]=xy[:,:,:,None]
        expected[...,2,2]=zz[:,None,None,None]
        ratios=np.max(abs(expected-reference.inverse),axis=(1,2,3,4,5))/np.max(abs(reference.inverse),axis=(1,2,3,4,5))
        if np.max(ratios)>2e-12:raise ValueError('Nonextruded element metric')
        expected_weight=weight[:,:,:,None]*wz[None,None,None,:]
        weight_ratios=np.max(abs(expected_weight-reference.weight),axis=(1,2,3))/np.max(abs(reference.weight),axis=(1,2,3))
        if np.max(weight_ratios)>2e-12:raise ValueError('Nonextruded element quadrature weights')
        self.mesh=reference.mesh;self.n=reference.n;self.material=reference.material
        self.N=reference.N;self.G=reference.G;self.Nz,self.Gz,w3=thickness_basis()
        self.axes=[(self.G,self.N,self.Nz),(self.N,self.G,self.Nz),(self.N,self.N,self.Gz)]
        self.inverse=np.empty((len(xy),6,6,3,3,3))
        self.inverse[...]=expected[:,:,:,0:1]
        self.weight=weight[:,:,:,None]*w3[None,None,None,:]
        self.report=dict(report,quadrature=[6,6,3],reference_quadrature=[6,6,6],
            displacement_order=[2,2,2],maximum_element_metric_reconstruction=float(np.max(ratios)),
            maximum_element_weight_reconstruction=float(np.max(weight_ratios)),
            precision='float64',mass='unchanged consistent bilinear form',approximation=False)

    def mass(self,x):
        u=np.asarray(x)[self.mesh.hexahedra].reshape(-1,3,3,3)
        v=integrate(evaluate(u,self.N,self.N,self.Nz)*self.weight*self.material.density_kg_m3,self.N,self.N,self.Nz)
        out=np.zeros(self.n);np.add.at(out,self.mesh.hexahedra.ravel(),v.ravel())
        return out
