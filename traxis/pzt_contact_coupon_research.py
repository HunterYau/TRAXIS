"""Bounded conforming/segmented-mortar electromechanical coupon references.

Independent raw-potential saddle solve. No LTS, propagation backend, production
settings, adhesive fitting, mass lumping, or phase/amplitude adjustment.
The circular contact geometry is fixed under subdivision, not re-approximated.
"""
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from .defect_accuracy import tensor_basis, elastic_element, research_lamb_profile
from .defect_bond_research import curved_component
from .spectral_piezoelectric import assemble
from .tensor_hex import line_rule
from .quadratic_piezoelectric import electrical_reduction
from .pzt_receiver import DiskGeometry


def base_patches(material, halfwidth=.003):
    c = curved_component(DiskGeometry((0, 0), .0008, .0002, 'top', 1), material, sectors=8)
    patches = [c.mesh.points_m[ids.reshape(3, 3, 3)[:, :, 0], :2] for ids in c.mesh.hexahedra]
    disk_count = len(patches)
    t = (line_rule(2)[0]+1)/2
    for side in range(4):
        angle = side*np.pi/2
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        for j in range(2):
            inner = patches[4+side*2+j][-1]
            outer = np.c_[np.full(3, halfwidth), halfwidth*(-1+(j+t))]@rotation.T
            patches.append((1-t[:, None, None])*inner[None]+t[:, None, None]*outer[None])
    return np.array(patches), disk_count, c


def mesh_from_patches(patches, subdivisions, zknots, *, order=2, grading=None, half_y=False,max_vector_dofs=34000,quarter_voltage=False):
    """Exact Q2 geometry subdivision with common nodes and reference atlas."""
    if subdivisions not in (1, 2, 3, 4) or len(patches) > 20:
        raise ValueError('Small coupon subdivision only')
    zknots = np.asarray(zknots)
    if np.any(np.diff(zknots) <= 0): raise ValueError('Increasing physical layers required')
    if order not in (2,3,4,5):raise ValueError('Bounded Q2--Q5 research fields')
    nline = line_rule(order)[0]; nn=order+1
    points, elements, atlas, lookup, planar, patch_cuts = [], [], [], {}, {}, {}
    for patch, xy in enumerate(patches):
        if quarter_voltage and not half_y:raise ValueError('Quarter voltage reference also requires y symmetry')
        if half_y:
            if xy[:,:,1].max()<1e-13:continue
            if xy[:,:,1].min()<-1e-13:raise ValueError('A symmetry plane must follow complete parent faces')
        if quarter_voltage:
            if xy[:,:,0].max()<1e-13:continue
            if xy[:,:,0].min()<-1e-13:raise ValueError('x symmetry must follow complete parent faces')
        uc=vc=np.linspace(-1,1,subdivisions+1)
        if grading is not None and patch>=4:
            uc=np.asarray(grading['disk' if patch<12 else 'outside'],dtype=float)
        if np.any(np.diff(uc)<=0) or uc[0]!=-1 or uc[-1]!=1:raise ValueError('Invalid radial grading')
        patch_cuts[patch]=(uc,vc)
        for i in range(len(uc)-1):
            for j in range(len(vc)-1):
                if grading is None:
                    u = -1+(2*i+nline+1)/subdivisions
                    v = -1+(2*j+nline+1)/subdivisions
                else:
                    u=(uc[i]+uc[i+1])/2+nline*(uc[i+1]-uc[i])/2
                    v=(vc[j]+vc[j+1])/2+nline*(vc[j+1]-vc[j])/2
                a, b = np.meshgrid(u, v, indexing='ij')
                shape = tensor_basis(2, np.c_[a.ravel(), b.ravel(), np.zeros(a.size)])[0]
                # A z-constant Q2 geometry represented by all three z layers.
                controls = np.repeat(xy[:, :, None, :], 3, axis=2).reshape(27, 2)
                positions = (shape@controls).reshape(nn, nn, 2)
                for iz, (lower, upper) in enumerate(zip(zknots[:-1], zknots[1:])):
                    ids = []
                    for iu in range(nn):
                        for iv in range(nn):
                            for k in range(nn):
                                xyz = (*positions[iu, iv], (lower+upper)/2+nline[k]*(upper-lower)/2)
                                key = tuple(np.round(xyz, 14))
                                if key not in lookup:
                                    lookup[key] = len(points); points.append(xyz)
                                    atlas.append((patch, u[iu], v[iv]))
                                ids.append(lookup[key])
                    e = len(elements); elements.append(ids)
                    if iz == len(zknots)-2: planar[patch, i, j] = e
    xyz = np.asarray(points); elements = np.asarray(elements)
    if not 1<=max_vector_dofs<=36000 or 3*len(xyz) > max_vector_dofs or len(elements) > 1800:
        raise MemoryError('Coupon exceeds its explicit <=36k host/body DOF or 1800 element budget')
    return SimpleNamespace(order=order, geometry_order=order, points_m=xyz, element_nodes=elements,
        geometry_points_m=xyz, geometry_elements=elements, hexahedra=elements,
        atlas=np.asarray(atlas), planar=planar, subdivisions=subdivisions,
        zknots=zknots, patch_count=len(patches),patch_cuts=patch_cuts,grading=grading,half_y=half_y,quarter_voltage=quarter_voltage)


def trace_values(mesh, reference):
    """Q2 trace evaluation using the shared exact geometric patch atlas."""
    rr, cc, vv = [], [], []
    n = mesh.subdivisions
    reference = np.asarray(reference)
    for patch in np.unique(reference[:, 0].astype(int)):
        selected = np.flatnonzero(reference[:, 0] == patch)
        uv = reference[selected, 1:]
        uc,vc=mesh.patch_cuts[patch]
        cells=np.c_[np.clip(np.searchsorted(uc,uv[:,0],side='right')-1,0,len(uc)-2),
                    np.clip(np.searchsorted(vc,uv[:,1],side='right')-1,0,len(vc)-2)]
        for i, j in np.unique(cells, axis=0):
            keep = np.all(cells == [i, j], axis=1); rows = selected[keep]
            if mesh.grading is None:local = (uv[keep]+1)*n-2*np.array([i, j])-1
            else:local=2*(uv[keep]-[uc[i],vc[j]])/[uc[i+1]-uc[i],vc[j+1]-vc[j]]-1
            shape = tensor_basis(mesh.order, np.c_[local, np.ones(len(rows))])[0]
            ids = mesh.element_nodes[mesh.planar[patch, i, j]]
            a, b = np.nonzero(abs(shape) > 1e-14)
            rr.extend(rows[a]); cc.extend(ids[b]); vv.extend(shape[a, b])
    return sparse.coo_matrix((vv, (rr, cc)), shape=(len(reference), len(mesh.points_m))).tocsr()


def segmented_contact(host, body, patches, disk_count, quadrature=8):
    """L2 mortar, split at BOTH trace meshes' element boundaries.

    Mss u_slave = Bsm u_master. The multiplier space is the PZT trace.
    This imposes weak continuity; it does not imply pointwise trace equality.
    """
    bottom = np.flatnonzero(abs(body.points_m[:, 2]-body.zknots[0]) < 1e-14)
    # A temporary top trace uses the body's topology, with the same xy basis.
    top = np.flatnonzero(abs(body.points_m[:, 2]-body.zknots[-1]) < 1e-14)
    btop = {tuple(np.round(body.points_m[i, :2], 14)): j for j, i in enumerate(bottom)}
    columns = np.array([btop[tuple(np.round(body.points_m[i, :2], 14))] for i in top])
    reorder = sparse.coo_matrix((np.ones(len(top)), (top, columns)), shape=(len(body.points_m), len(bottom))).tocsr()
    x, w = np.polynomial.legendre.leggauss(quadrature)
    refs, weights = [], []
    for patch in range(disk_count):
        if patch not in body.patch_cuts:continue
        cuts_u=np.unique(np.r_[host.patch_cuts[patch][0],body.patch_cuts[patch][0]])
        cuts_v=np.unique(np.r_[host.patch_cuts[patch][1],body.patch_cuts[patch][1]])
        controls = np.repeat(patches[patch, :, :, None, :], 3, axis=2).reshape(27, 2)
        for ua, ub in zip(cuts_u[:-1], cuts_u[1:]):
            for va, vb in zip(cuts_v[:-1], cuts_v[1:]):
                u, v = np.meshgrid((ua+ub)/2+x*(ub-ua)/2, (va+vb)/2+x*(vb-va)/2, indexing='ij')
                uv = np.c_[u.ravel(), v.ravel(), np.zeros(u.size)]
                derivative = tensor_basis(2, uv)[1]
                jac = derivative[:, :2]@controls
                area = np.linalg.det(jac)
                if area.min() <= 0: raise ArithmeticError('Inverted interface patch')
                refs.append(np.c_[np.full(u.size, patch), uv[:, :2]])
                weights.append(area*np.outer(w, w).ravel()*(ub-ua)*(vb-va)/4)
    reference = np.vstack(refs); weight = np.concatenate(weights)
    slave = trace_values(body, reference)@reorder
    master = trace_values(host, reference)
    mass = (slave.T@sparse.diags(weight)@slave).tocsc()
    cross = (slave.T@sparse.diags(weight)@master).tocsr()
    # Limit this small reference's dense multi-RHS projection workspace.
    active = np.unique(cross.indices)
    if len(bottom)*len(active)*8 > 64*2**20: raise MemoryError('Mortar workspace exceeds 64 MiB')
    values = splu(mass).solve(cross[:, active].toarray())
    rows, cols = np.nonzero(abs(values) > 1e-14)
    projection = sparse.coo_matrix((values[rows, cols], (rows, active[cols])), shape=cross.shape).tocsr()
    return dict(map=projection, slave=slave, master=master, weight=weight, bottom=bottom,
        weak_residual_relative=float(sparse.linalg.norm(mass@projection-cross)/sparse.linalg.norm(cross)),
        area_m2=float(weight.sum()), quadrature=quadrature, segments=[len(cuts_u)-1,len(cuts_v)-1])


def host_assembly(mesh, material, quadrature=6):
    n = len(mesh.points_m); rr, cc, vv, mr, mc, mv = [], [], [], [], [], []
    cache = {}; volume = 0.
    import psutil
    nl=(mesh.order+1)**3;nv=3*nl
    estimate = len(mesh.element_nodes)*nv**2*24*2
    if estimate > min(700*2**20, .25*psutil.virtual_memory().available):
        raise MemoryError('Coupon assembly forecast exceeds memory budget')
    for e, ids in enumerate(mesh.element_nodes):
        relative = mesh.points_m[ids]-mesh.points_m[ids[0]]
        key = relative.tobytes()
        if key not in cache:
            cache[key] = elastic_element(mesh, e, material, quadrature)
        k, m, report = cache[key]; volume += report['volume_m3']
        vd = np.concatenate([ids+c*n for c in range(3)])
        rr.append(np.repeat(vd, nv)); cc.append(np.tile(vd, nv)); vv.append(k.ravel())
        mr.append(np.repeat(ids, nl)); mc.append(np.tile(ids, nl)); mv.append(m.ravel())
    def csr(r, c, v, size):
        return sparse.coo_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(size, size)).tocsr()
    return SimpleNamespace(k=csr(rr, cc, vv, 3*n), m=sparse.block_diag([csr(mr, mc, mv, n)]*3, format='csr'),
                           volume_m3=volume, assembly_forecast_bytes=estimate)


class ContactCoupon:
    def __init__(self, host, body, hostmat, pztmat, patches, disk_count, *, method='nodal', quadrature=6, interface_quadrature=8, factor_ordering='COLAMD'):
        if method not in ('nodal', 'mortar', 'shared', 'reverse'): raise ValueError('Unknown coupling')
        self.host, self.body, self.hostmat, self.method = host, body, hostmat, method
        if host.half_y != body.half_y or (host.half_y and method!='shared'):
            raise ValueError('Exact mirror reference currently requires matching shared nodes on both half bodies')
        if host.quarter_voltage != body.quarter_voltage:raise ValueError('Both components require the same x-parity projection')
        if factor_ordering not in ('COLAMD','MMD_AT_PLUS_A'):raise ValueError('Unknown sparse permutation')
        self.factor_ordering=factor_ordering
        h = host_assembly(host, hostmat, quadrature)
        a = assemble(body, pztmat, quadrature_order=quadrature, max_workspace_mib=512)
        b, d, lower, upper = electrical_reduction(a, body.points_m)
        nh, nb = len(host.points_m), len(body.points_m)
        free = np.setdiff1d(np.arange(nb), lower); nf = len(free)
        self.integral = None
        if method == 'shared':
            if host.subdivisions != body.subdivisions or host.order != body.order:
                raise ValueError('Shared-node reference requires identical complete contact traces')
            if any(any(not np.array_equal(a,b) for a,b in zip(host.patch_cuts[p],body.patch_cuts[p])) for p in body.patch_cuts):
                raise ValueError('Shared contact partitions must coincide')
            lookup = {tuple(np.round(x, 14)): i for i, x in enumerate(host.points_m)}
            indices = [lookup[tuple(np.round([*body.points_m[i, :2], host.zknots[-1]], 14))] for i in lower]
            contact = sparse.coo_matrix((np.ones(len(lower)), (np.arange(len(lower)), indices)), shape=(len(lower), nh)).tocsr()
        elif method == 'nodal': contact = trace_values(host, body.atlas[lower])
        elif method == 'mortar':
            self.integral = segmented_contact(host, body, patches, disk_count, interface_quadrature)
            contact = self.integral['map']
        else:
            if host.subdivisions % body.subdivisions or host.order < body.order:
                raise ValueError('Reverse strong trace requires nested contact subcells')
            if any(any(not np.all(np.min(abs(a[:,None]-b[None,:]),axis=0)<1e-13) for a,b in zip(host.patch_cuts[p],body.patch_cuts[p])) for p in range(disk_count)):
                raise ValueError('Reverse trace partitions must be nested')
            contact = trace_values(host, body.atlas[lower])  # Diagnostic nodal trace only.
        self.contact, self.lower = contact, lower
        rows, cols, values = [], [], []
        coo = contact.tocoo(); nd = 3*nh+3*nf
        for c in range(3):
            rows.extend(lower[coo.row]+c*nb); cols.extend(coo.col+c*nh); values.extend(coo.data)
            rows.extend(free+c*nb); cols.extend(3*nh+c*nf+np.arange(nf)); values.extend(np.ones(nf))
        t = sparse.coo_matrix((values, (rows, cols)), shape=(3*nb, nd)).tocsr()
        qh = sparse.hstack([sparse.eye(3*nh), sparse.csr_matrix((3*nh, 3*nf))], format='csr')
        if method == 'reverse':
            # All fine host contact trace nodes follow the coarse PZT polynomial.
            # Since geometry and partitions are nested, this is strong continuous
            # conforming tying, with no penalty or fitted stiffness.
            nn=host.order+1
            removed = np.unique(np.concatenate([host.element_nodes[e].reshape(nn,nn,nn)[:,:,-1].ravel()
                for (patch,i,j),e in host.planar.items() if patch < disk_count]))
            keep = np.setdiff1d(np.arange(nh), removed); nk = len(keep); nd = 3*nk+3*nb
            top = np.flatnonzero(abs(body.points_m[:,2]-body.zknots[-1]) < 1e-14)
            bottom_lookup = {tuple(np.round(body.points_m[i,:2],14)):i for i in lower}
            bottom_columns = [bottom_lookup[tuple(np.round(body.points_m[i,:2],14))] for i in top]
            top_to_bottom = sparse.coo_matrix((np.ones(len(top)),(top,bottom_columns)),shape=(nb,nb)).tocsr()
            reverse = (trace_values(body,host.atlas[removed])@top_to_bottom).tocoo()
            rr,cc,vv=[],[],[]
            for c in range(3):
                rr.extend(keep+c*nh);cc.extend(np.arange(nk)+c*nk);vv.extend(np.ones(nk))
                rr.extend(removed[reverse.row]+c*nh);cc.extend(3*nk+reverse.col+c*nb);vv.extend(reverse.data)
            qh=sparse.coo_matrix((vv,(rr,cc)),shape=(3*nh,nd)).tocsr()
            t=sparse.hstack([sparse.csr_matrix((3*nb,3*nk)),sparse.eye(3*nb)],format='csr')
        self.hmap=qh
        self.k = qh.T@h.k@qh+t.T@a.stiffness@t
        self.m = qh.T@h.m@qh+t.T@a.mass@t
        self.b = (t.T@b).tocsc(); self.d = d; self.t = t; self.nd = nd; self.nh = nh
        self.electrical_scale = np.sqrt(np.median(self.k.diagonal())/np.median(d.diagonal()))
        self.report = dict(method=method, host_nodes=nh, pzt_nodes=nb, mechanical_dofs=nd,
            electrical_dofs=d.shape[0], host_volume_m3=h.volume_m3, pzt_volume_m3=a.volume_m3,
            quadrature=quadrature, interface_quadrature=interface_quadrature,
            full_consistent_mass=True, raw_3d_electrostatics=True, host_subdivisions=host.subdivisions,
            pzt_subdivisions=body.subdivisions, host_layers=len(host.zknots)-1, pzt_layers=len(body.zknots)-1,
            factor_ordering=factor_ordering,host_order=host.order,pzt_order=body.order)
        self.report['exact_y_mirror_symmetry']=host.half_y
        self.report['exact_x_even_voltage_projection']=host.quarter_voltage

    def solve(self, frequency_hz, modes=('S0', 'A0')):
        w = 2*np.pi*frequency_hz; s = self.electrical_scale
        matrix = sparse.bmat([[self.k-w*w*self.m, self.b*s], [self.b.T*s, -self.d*s*s]], format='csc', dtype=complex)
        xy = self.host.points_m[:, :2]; halfwidth = .003
        edge = np.flatnonzero(np.any(abs(abs(xy)-halfwidth)<1e-12, axis=1))
        edge_physical = np.concatenate([edge+c*self.nh for c in range(3)])
        edge_map = self.hmap[edge_physical].tocsr()
        if np.any(np.diff(edge_map.indptr)!=1) or np.max(abs(edge_map.data-1))>1e-13:
            raise ArithmeticError('Exterior conditions require independent original boundary nodes')
        fixed = edge_map.indices
        symmetry=np.empty(0,dtype=int)
        if self.host.half_y:
            host_plane=np.flatnonzero(abs(self.host.points_m[:,1])<1e-13)+self.nh
            body_plane=np.flatnonzero(abs(self.body.points_m[:,1])<1e-13)+len(self.body.points_m)
            plane_maps=sparse.vstack([self.hmap[host_plane],self.t[body_plane]],format='csr')
            if np.any(np.diff(plane_maps.indptr)!=1) or np.max(abs(plane_maps.data-1))>1e-12:
                raise ArithmeticError('Symmetry requires shared independent displacement nodes')
            symmetry=np.setdiff1d(np.unique(plane_maps.indices),fixed)
            fixed=np.r_[fixed,symmetry]
        if self.host.quarter_voltage:
            host_plane=np.flatnonzero(abs(self.host.points_m[:,0])<1e-13)
            body_plane=np.flatnonzero(abs(self.body.points_m[:,0])<1e-13)
            plane_maps=sparse.vstack([self.hmap[host_plane],self.t[body_plane]],format='csr')
            if np.any(np.diff(plane_maps.indptr)!=1) or np.max(abs(plane_maps.data-1))>1e-12:
                raise ArithmeticError('x-parity requires independent shared nodes')
            extra=np.setdiff1d(np.unique(plane_maps.indices),fixed)
            symmetry=np.r_[symmetry,extra];fixed=np.r_[fixed,extra]
        free = np.setdiff1d(np.arange(matrix.shape[0]), fixed)
        reduced = matrix[free][:, free]; factor = splu(reduced, permc_spec=self.factor_ordering)
        # SuperLU.L/U materialize independent SciPy copies. Querying both here
        # can double factor memory solely for telemetry on larger components.
        # nnz may include supernodal padding; report an estimate explicitly.
        factor_bytes=int(factor.nnz*(np.dtype(np.complex128).itemsize+np.dtype(np.intc).itemsize)
            +2*(reduced.shape[0]+1)*np.dtype(np.intc).itemsize)
        results = {}
        for mode in modes:
            if self.host.half_y and mode not in ('S0','A0'):
                raise ValueError('SH0 has the opposite y parity; this half-domain only represents S0/A0')
            xyz = self.host.points_m[edge]
            if mode in ('S0', 'A0'):
                profile = research_lamb_profile(frequency_hz, self.host.zknots[-1], mode, self.hostmat)
                field=profile.fields(xyz[:, 2]-self.host.zknots[-1]/2)[0]
                if self.host.quarter_voltage:
                    # Exact reflection projection onto even scalar potential:
                    # ux is odd in x, uz is even. The omitted x-odd electric
                    # problem has identically zero equipotential net voltage.
                    phase=profile.wavenumber_rad_m*xyz[:,0]
                    values=field.copy();values[0]*=1j*np.sin(phase);values[1]=0.;values[2]*=np.cos(phase)
                    prescribed=(1e-9*values).ravel()
                else:prescribed = (1e-9*field*np.exp(1j*profile.wavenumber_rad_m*xyz[:, 0])[None]).ravel()
            elif mode == 'SH0':
                values = np.zeros((3, len(edge)), complex)
                values[1] = 1e-9*np.exp(1j*w/np.sqrt(self.hostmat.lame[1]/self.hostmat.density_kg_m3)*xyz[:, 0]); prescribed = values.ravel()
            else: raise ValueError('Unsupported incident profile')
            if len(symmetry):prescribed=np.r_[prescribed,np.zeros(len(symmetry),complex)]
            rhs = -matrix[free][:, fixed]@prescribed
            sol = np.zeros(matrix.shape[0], complex); sol[fixed] = prescribed; sol[free] = factor.solve(rhs)
            u, potential = sol[:self.nd], sol[self.nd:]*s
            q = self.d@potential-self.b.T@u
            body_u = self.t@u
            results[mode] = dict(voltage_v=complex(potential[-1]), terminal_charge_c=complex(q[-1]),
                potential_v=potential, displacement_m=u, pzt_displacement_m=body_u,
                host_displacement_m=self.hmap@u,
                residual=float(np.linalg.norm(reduced@sol[free]-rhs)/max(np.linalg.norm(rhs), 1e-30)),
                host_mass_norm_m=float(np.sqrt(np.vdot(u, self.m@u).real)),
                factor_bytes=factor_bytes,factor_bytes_measured=False,
                factor_storage_method='SuperLU nnz estimate; no L/U copies',
                field_scope='x-even voltage-producing component only' if self.host.quarter_voltage else 'complete incident-field response')
            if self.integral is not None:
                integral = self.integral
                host_u = (self.hmap@u).reshape(3, self.nh).T
                gap = integral['slave']@(self.contact@host_u)-integral['master']@host_u
                results[mode]['interface_gap_l2_m'] = float(np.sqrt(np.sum(integral['weight'][:, None]*abs(gap)**2)))
        return results
