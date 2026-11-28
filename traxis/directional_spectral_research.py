"""Small SAFE thickness analysis; no change to the 3D aluminum formulation."""
import numpy as np
from scipy.linalg import eigh
from traxis.tensor_hex import line_rule
from traxis.config import Material
from traxis.lamb_profiles import fundamental_profile


def thickness_rule(order):
    if type(order) is not int or not 2<=order<=12:raise ValueError('Small thickness order 2..12 required')
    if order<=5:return line_rule(order)[:3]
    from numpy.polynomial.legendre import Legendre
    from scipy.special import roots_jacobi
    poly=Legendre.basis(order);nodes=np.r_[-1.,roots_jacobi(order-1,1,1)[0],1.]
    weights=2/(order*(order+1)*poly(nodes)**2)
    bary=np.array([1/np.prod(nodes[j]-np.delete(nodes,j)) for j in range(order+1)])
    D=np.zeros((order+1,order+1))
    for i in range(order+1):
        for j in range(order+1):
            if i!=j:D[i,j]=bary[j]/(bary[i]*(nodes[i]-nodes[j]))
        D[i,i]=-D[i].sum()
    return nodes,weights,D


def thickness_pencil(order,k,thickness=.001,material=Material()):
    z,w,D=thickness_rule(order);n=len(z);D=D*(2/thickness)
    # Plane strain, traction-free top/bottom: natural boundary conditions.
    B=np.zeros((n,3,2*n),complex)
    for j in range(n):
        B[j,0,j]=1j*k;B[j,1,n:]=D[j]
        B[j,2,:n]=D[j];B[j,2,n+j]=1j*k
    lam,mu=material.lame
    C=np.array([[lam+2*mu,lam,0],[lam,lam+2*mu,0],[0,0,mu]])
    weights=w*thickness/2
    K=np.einsum('qai,ab,qbj,q->ij',B.conj(),C,B,weights)
    M=np.diag(np.tile(weights*material.density_kg_m3,2))
    return (K+K.conj().T)/2,M,z*thickness/2


def response(order,frequency,mode,thickness=.001,material=Material()):
    wave=fundamental_profile(frequency,thickness,mode,material);k=wave.wavenumber_rad_m
    K,M,z=thickness_pencil(order,k,thickness,material);lam,V=eigh(K,M)
    shape=wave.fields(z)[0][[0,2]].ravel();weight=M@shape
    overlap=abs(V.conj().T@weight)**2/np.vdot(shape,weight).real
    j=int(np.argmax(overlap));omega=np.sqrt(lam[j]);vector=V[:,j]
    # Hellmann-Feynman derivative, centered difference of quadratic K(k).
    dk=max(k*1e-5,1e-5)
    derivative=(thickness_pencil(order,k+dk,thickness,material)[0]-thickness_pencil(order,k-dk,thickness,material)[0])/(2*dk)
    group=float(np.vdot(vector,derivative@vector).real/(2*omega))
    correlation=float(overlap[j])
    phase=np.vdot(vector,M@shape);aligned=vector*phase/abs(phase)
    normalized=shape/np.sqrt(np.vdot(shape,M@shape).real)
    shape_error=np.sqrt(max(np.vdot(aligned-normalized,M@(aligned-normalized)).real,0.))
    return dict(order_z=order,frequency_hz=frequency,mode=mode,wavenumber_rad_m=k,
        frequency_error_percent=float(100*(omega/(2*np.pi*frequency)-1)),
        phase_drift_deg_over_350us=float((omega-2*np.pi*frequency)*350e-6*180/np.pi),
        mass_weighted_shape_error_percent=float(100*shape_error),profile_overlap=correlation,
        group_velocity_m_s=group,thickness_dofs=2*(order+1),
        largest_omega_rad_s=float(np.sqrt(lam[-1])),
        qualification='Unbounded, uniform plate SAFE component only; no PZT, defect, mesh transition or lateral reflection')
