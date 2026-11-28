import json,tempfile,unittest
from pathlib import Path
import numpy as np
from unittest import mock
from types import SimpleNamespace
from scipy.linalg import solve,eigh
from traxis.convergence_time import PolynomialAction,cpu_kernel,reconstruct,checkpoint_write,checkpoint_read
from traxis.convergence_stability import analytic_screen,weighted_ritz

ROOT=Path(__file__).resolve().parents[1]


class FullPlateIntegrationTests(unittest.TestCase):
    def test_fixed_policy_rejects_inconsistent_steps_and_other_integrators(self):
        from examples.optimized_pzt_convergence import fixed_step_policy,load
        import copy
        s=load(ROOT/'configs/optimized-pzt-fixed-step.json')
        self.assertTrue(fixed_step_policy(s,['exact-lts']))
        self.assertFalse(fixed_step_policy(load(ROOT/'configs/optimized-pzt-convergence.json'),['exact-lts']))
        for change in ('fine-step','levels','plain4'):
            x=copy.deepcopy(s)
            if change=='fine-step':x['execution_policy']['fine_dt_s']=2.35e-9
            if change=='levels':x['maximum_temporal_level']=1
            with self.assertRaises(ValueError):fixed_step_policy(x,['plain4'] if change=='plain4' else ['exact-lts'])

    def model(self):
        rng=np.random.default_rng(421);X=rng.normal(size=(9,9));K=X.T@X+np.eye(9)
        M=np.diag(np.linspace(1.,2.,9));M[5,6]=M[6,5]=.1;A=solve(M,K,assume_a='pos');fine=np.arange(9)>=4
        return K,M,A,fine

    def test_reduced_sparse_all_forms(self):
        from traxis.pzt_component_research import body
        from traxis.spectral_partial import TensorReference
        from traxis.convergence_exact import reduced_sparse
        c=body(ROOT);a=reduced_sparse(TensorReference(c.mesh,c.material))
        from scipy.sparse.linalg import norm
        for field in ('stiffness','mass','coupling','dielectric'):
            x=getattr(a,field);y=getattr(c.assembly,field)
            self.assertLess(norm(x-y)/norm(y),1e-12,field)

    def test_fullsize_lts_matches_original_source_and_recurrence(self):
        from traxis.local_time import split_lf2_step
        K,M,A,fine=self.model();H=.01;N=400;rng=np.random.default_rng(923);load=rng.normal(size=9)*fine;probes=rng.normal(size=(2,9))
        kernel,d=cpu_kernel(A,M,fine,H,'lts2',load,probes,N);t=np.arange(N+1)*H;s=np.sin(t)**3
        value=reconstruct(kernel,d,s);old=np.zeros(9);u=old.copy();direct=[probes@u];ell=solve(M,load)
        for j in range(N):
            old,u=u,split_lf2_step(old,u,H,2,lambda x:A@x,lambda x:A@(x*fine),fine,ell,lambda t:np.sin(t)**3,j*H)
            direct.append(probes@u)
        np.testing.assert_allclose(value,direct,rtol=1e-9,atol=1e-12)

    def test_fourth_kernels_and_source_lifting_all_six_frequencies(self):
        K,M,A,fine=self.model();P=np.diag(fine);H=.01;N=500;load=np.arange(9,dtype=float)*fine;probes=np.array([np.linspace(-1,1,9),np.ones(9)])
        from traxis.fourth_lts_research import cheb4_coefficients
        for method in ('plain4','cheb4'):
            kernel,d=cpu_kernel(A,M,fine,H,method,load,probes,N)
            coeff=(1/12,) if method=='plain4' else cheb4_coefficients(3)
            D2=H**4*sum(c*np.linalg.matrix_power(H*H*A@P,j) for j,c in enumerate(coeff));D0=H*H*np.eye(9)-D2@A;B=H*H*A-D2@A@A;ell=solve(M,load)
            t=np.arange(N+1)*H
            for frequency in range(1,7):
                source=np.sin(frequency*t)*np.sin(np.pi*np.minimum(t,2)/2)**2;source[t>=2]=0.;source[0]=0.
                second=np.r_[source[1],source[2:]-2*source[1:-1]+source[:-2],0.]/H**2
                old=np.zeros(9);u=old.copy();values=[probes@u]
                for j in range(N):
                    old,u=u,2*u-old-B@u+D0@ell*source[j]+D2@ell*second[j];values.append(probes@u)
                np.testing.assert_allclose(reconstruct(kernel,d,source),values,rtol=1e-8,atol=1e-11)

    def test_correct_metrics_in_weighted_stability(self):
        K,M,A,fine=self.model();H=.1
        class Actions:
            def full_into(self,x,out):out[:]=A@x
            def local_into(self,x,out):out[:]=A@x
        for method in ('lts2','plain4','cheb4'):
            op=PolynomialAction(np,Actions(),fine,9,H,method);B=np.empty_like(A)
            for j in range(9):op.apply(np.eye(9)[:,j],B[:,j])
            metric=M if method=='lts2' else K
            result=weighted_ritz(np,lambda x:B@x,lambda x:metric@x,9,ncv=9,cycles=2,need_minimum=True,tol=1e-10)
            expected=np.sort(np.linalg.eigvals(B).real)
            np.testing.assert_allclose([r['value'] for r in result['endpoints']],expected[[0,-1]],rtol=1e-9,atol=1e-12)

    def test_analytic_bounds_and_margin(self):
        for method in ('plain4','cheb4'):
            r=analytic_screen(1.,6.,method);self.assertTrue(r['accepted']);self.assertTrue(r['positivity_proven_by_local_form_bound'])
        r=analytic_screen(1.,6.,'lts2');self.assertFalse(r['accepted']);self.assertTrue(r['positivity_proven_by_local_form_bound'])
        self.assertFalse(analytic_screen(1.,12.1,'plain4')['accepted'])

    def test_checkpoint_roundtrip_previous_generation_and_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);x=np.arange(9,dtype=float);y=np.zeros((5,2));checkpoint_write(folder,'abc',4,x,x+1,y,3.)
            self.assertEqual(checkpoint_read(folder,'abc',9,2,10)[0],4)
            checkpoint_write(folder,'abc',5,x,x+2,np.zeros((6,2)),4.)
            self.assertTrue((folder/'checkpoint.previous.npz').exists())
            with self.assertRaises(ValueError):checkpoint_read(folder,'changed',9,2,10)

    def test_old_kernel_shift_preserves_zero_start_reconstruction(self):
        from examples.pzt_broadband import reconstruct as old_reconstruct
        rng=np.random.default_rng(25);old=np.zeros((129,2));old[2:]=rng.normal(size=(127,2));s=rng.normal(size=129);s[0]=0.
        new=np.zeros_like(old);new[:-1]=old[1:]
        np.testing.assert_allclose(old_reconstruct(old,s),reconstruct(new,np.zeros(2),s),rtol=1e-12,atol=1e-12)

    def test_stage_receipt_rejects_changed_results(self):
        from examples.optimized_pzt_convergence import valid_stage,sha,save
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);(folder/'kernel.npz').write_bytes(b'test');save(folder/'result.json',dict(completed=True,identity='abc',files={'kernel.npz':sha(folder/'kernel.npz')}))
            self.assertTrue(valid_stage(folder,'abc'));self.assertFalse(valid_stage(folder,'other'))
            (folder/'kernel.npz').write_bytes(b'changed');self.assertFalse(valid_stage(folder,'abc'))

    def test_scheduler_temporal_gate_and_completed_stage_reuse(self):
        import examples.optimized_pzt_convergence as study
        settings=study.load(ROOT/'configs/optimized-pzt-convergence.json');settings['maximum_temporal_level']=2
        meshes=[dict(id='six',physical_identity='six'),dict(id='eight',physical_identity='eight')]
        cfg=study.load(ROOT/settings['physical_configuration'])
        plan=dict(settings=settings,profiles=['exact-lts','plain4'],meshes=meshes,base_steps=32,configuration=cfg,sources=study.sources())
        system=SimpleNamespace(close=lambda:None,screen={});calls=[]
        def kernel(*args,**kw):
            H=args[4];N=args[5];calls.append((H,N,args[6]));t=np.arange(N+1)*H
            return t,np.column_stack([t,t*.8]).astype(float),np.zeros(2),dict(simulation_seconds=.01,initialization_seconds=.001)
        def comparisons(a,b,plan,folder):
            rows=[dict(frequency_hz=f,channels={c:dict(raw_l2_percent=1e-6,envelope_l2_percent=1e-6,wiggle_l2_percent=1e-6,raw_pearson=1.,envelope_pearson=1.,arrivals={}) for c in settings['channels']}) for f in settings['frequencies_hz']]
            study.save(Path(folder)/'metrics.json',rows);return rows
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);study.save(root/'plan.json',plan)
            with mock.patch('builtins.print'),mock.patch.object(study,'build',return_value=(system,np.zeros(2),None,dict(upper_s2=1.))),\
                 mock.patch.object(study,'equivalence',return_value={}),mock.patch.object(study,'compare_waves',side_effect=comparisons),\
                 mock.patch('traxis.gpu_local_aluminum.fine_partition',return_value=np.ones(2,bool)),\
                 mock.patch('traxis.gpu_spectral_solver_optimized.FastReusable'),mock.patch('traxis.convergence_time.PolynomialAction'),\
                 mock.patch('traxis.convergence_time.run_kernel',side_effect=kernel),mock.patch('traxis.convergence_stability.verify',return_value=dict(accepted=True)),\
                 mock.patch.dict('sys.modules',{'cupy':SimpleNamespace(get_default_memory_pool=mock.Mock())}):
                study.run(root);self.assertEqual(len(calls),12)
                study.run(root);self.assertEqual(len(calls),12)
            self.assertEqual(study.load(root/'status.json')['status'],'completed')
            self.assertEqual(len(study.load(root/'all-results.json')['spatial']),48)

    def test_failed_stability_stage_never_propagates(self):
        import examples.optimized_pzt_convergence as study
        settings=study.load(ROOT/'configs/optimized-pzt-convergence.json');settings['maximum_temporal_level']=3
        cfg=study.load(ROOT/settings['physical_configuration']);meshes=[dict(id=n,physical_identity=n) for n in ('six','eight')]
        plan=dict(settings=settings,profiles=['exact-lts'],meshes=meshes,base_steps=32,configuration=cfg,sources=study.sources())
        system=SimpleNamespace(close=lambda:None,screen={});calls=[]
        def kernel(*args,**kw):
            H=args[4];N=args[5];calls.append(H);t=np.arange(N+1)*H
            self.assertLess(H,settings['base_coarse_dt_s'])
            return t,np.column_stack([t,t*.8]),np.zeros(2),dict(simulation_seconds=.01)
        def comparisons(a,b,plan,folder):
            rows=[dict(frequency_hz=f,channels={c:dict(raw_l2_percent=1e-6,envelope_l2_percent=1e-6,wiggle_l2_percent=1e-6,raw_pearson=1.,envelope_pearson=1.,arrivals={}) for c in settings['channels']}) for f in settings['frequencies_hz']]
            study.save(Path(folder)/'metrics.json',rows);return rows
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);study.save(root/'plan.json',plan)
            with mock.patch('builtins.print'),mock.patch.object(study,'build',return_value=(system,np.zeros(2),None,dict(upper_s2=1.))),\
                 mock.patch.object(study,'equivalence',return_value={}),mock.patch.object(study,'compare_waves',side_effect=comparisons),\
                 mock.patch('traxis.gpu_local_aluminum.fine_partition',return_value=np.ones(2,bool)),\
                 mock.patch('traxis.gpu_spectral_solver_optimized.FastReusable'),\
                 mock.patch('traxis.convergence_time.PolynomialAction',side_effect=lambda xp,actions,fine,n,H,*a:SimpleNamespace(H=H)),\
                 mock.patch('traxis.convergence_time.run_kernel',side_effect=kernel),\
                 mock.patch('traxis.convergence_stability.verify',side_effect=lambda s,op,*a,**k:dict(accepted=op.H<settings['base_coarse_dt_s'],error='test rejection')),\
                 mock.patch.dict('sys.modules',{'cupy':SimpleNamespace(get_default_memory_pool=mock.Mock())}):
                study.run(root)
            self.assertEqual(len(calls),6)
            self.assertEqual(len(study.load(root/'all-results.json')['failures']),2)
            self.assertEqual(study.load(root/'status.json')['status'],'completed')

    def test_fixed_pair_runs_once_per_mesh_without_stability_or_temporal_checks(self):
        import examples.optimized_pzt_convergence as study
        settings=study.load(ROOT/'configs/optimized-pzt-fixed-step.json')
        cfg=study.load(ROOT/settings['physical_configuration']);meshes=[dict(id=n,physical_identity=n) for n in ('six','eight')]
        plan=dict(settings=settings,profiles=['exact-lts'],meshes=meshes,base_steps=32,configuration=cfg,sources=study.sources())
        system=SimpleNamespace(close=lambda:None,screen={});calls=[]
        def kernel(*args,**kw):
            H=args[4];N=args[5];calls.append((H,N));self.assertEqual(H,9.4e-9)
            t=np.arange(N+1)*H
            return t,np.column_stack([t,t*.8]),np.zeros(2),dict(simulation_seconds=.01)
        def comparisons(a,b,plan,folder):
            self.assertEqual(Path(folder).name,'spatial-comparison')
            rows=[dict(frequency_hz=f,channels={c:dict(raw_l2_percent=1e-6,envelope_l2_percent=1e-6,wiggle_l2_percent=1e-6,raw_pearson=1.,envelope_pearson=1.,arrivals={}) for c in settings['channels']}) for f in settings['frequencies_hz']]
            study.save(Path(folder)/'metrics.json',rows);return rows
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);study.save(root/'plan.json',plan)
            with mock.patch('builtins.print'),mock.patch.object(study,'build',return_value=(system,np.zeros(2),None,dict(checked=False))),\
                 mock.patch.object(study,'equivalence',return_value={}),mock.patch.object(study,'compare_waves',side_effect=comparisons),\
                 mock.patch('traxis.gpu_local_aluminum.fine_partition',return_value=np.ones(2,bool)),\
                 mock.patch('traxis.convergence_time.PolynomialAction',side_effect=AssertionError('No screen operator should be constructed')),\
                 mock.patch('traxis.convergence_time.run_kernel',side_effect=kernel),\
                 mock.patch('traxis.convergence_stability.verify',side_effect=AssertionError('Stability screening must be bypassed')),\
                 mock.patch('examples.pzt_mesh_metrics.temporal_pass',side_effect=AssertionError('Temporal verification must be bypassed')),\
                 mock.patch.dict('sys.modules',{'cupy':SimpleNamespace(get_default_memory_pool=mock.Mock())}):
                study.run(root);self.assertEqual(len(calls),2)
                study.run(root);self.assertEqual(len(calls),2)
            for row in meshes:
                selection=study.load(root/'exact-lts'/row['id']/'fixed-step.json')
                self.assertFalse(selection['stability_checked']);self.assertFalse(selection['temporal_accuracy_verified'])
                self.assertEqual(selection['fine_dt_s'],4.7e-9)
                screen=study.load(root/'exact-lts'/row['id']/'time-level-0/stability.json')['screen']
                self.assertIsNone(screen['accepted']);self.assertFalse(screen['checked'])
                self.assertFalse((root/'exact-lts'/row['id']/'converged.json').exists())
            self.assertEqual(len(study.load(root/'all-results.json')['spatial']),24)
            self.assertFalse(study.load(root/'exact-lts/spatial-results.json')['temporal_accuracy_verified'])
            self.assertEqual(study.load(root/'status.json')['status'],'completed')

    def test_theoretical_cutoff_halts_whole_queue_without_smaller_steps(self):
        import examples.optimized_pzt_convergence as study
        settings=study.load(ROOT/'configs/optimized-pzt-theoretical-cutoff.json')
        cfg=study.load(ROOT/settings['physical_configuration']);meshes=[dict(id=n,physical_identity=n) for n in ('six','eight')]
        plan=dict(settings=settings,profiles=['exact-lts'],meshes=meshes,base_steps=32,configuration=cfg,sources=study.sources())
        system=SimpleNamespace(close=lambda:None,screen={})
        for decision in ('accepted','limit_exceeded','unresolved','negative_mode'):
            with self.subTest(decision=decision),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);study.save(root/'plan.json',plan);calls=[]
                def kernel(*args,**kw):
                    self.assertEqual(args[4],9.4e-9);calls.append(args[4]);t=np.arange(args[5]+1)*args[4]
                    return t,np.column_stack([t,t*.8]),np.zeros(2),dict(simulation_seconds=.01)
                def comparisons(a,b,plan,folder):
                    rows=[dict(frequency_hz=f,channels={c:dict(raw_l2_percent=1e-6,envelope_l2_percent=1e-6,wiggle_l2_percent=1e-6,raw_pearson=1.,envelope_pearson=1.,arrivals={}) for c in settings['channels']}) for f in settings['frequencies_hz']]
                    study.save(Path(folder)/'metrics.json',rows);return rows
                screen=dict(accepted=decision=='accepted',checked=True,threshold=4.,decision=decision,maximum_estimated_score=4.01 if decision=='limit_exceeded' else 3.95,error=decision)
                with mock.patch('builtins.print') as printing,mock.patch.object(study,'build',return_value=(system,np.zeros(2),None,dict(upper_s2=5.))) as build,\
                     mock.patch.object(study,'equivalence',return_value={}),mock.patch.object(study,'compare_waves',side_effect=comparisons),\
                     mock.patch('traxis.gpu_local_aluminum.fine_partition',return_value=np.ones(2,bool)),\
                     mock.patch('traxis.gpu_spectral_solver_optimized.FastReusable'),mock.patch('traxis.convergence_time.PolynomialAction'),\
                     mock.patch('traxis.convergence_time.run_kernel',side_effect=kernel),\
                     mock.patch('traxis.convergence_cutoff.verify',return_value=screen) as checker,\
                     mock.patch('examples.pzt_mesh_metrics.temporal_pass',side_effect=AssertionError('No temporal reruns')),\
                     mock.patch.dict('sys.modules',{'cupy':SimpleNamespace(get_default_memory_pool=mock.Mock())}):
                    if decision=='accepted':
                        study.run(root);self.assertEqual(len(calls),2);self.assertEqual(checker.call_count,2)
                        study.run(root);self.assertEqual(len(calls),2)
                        self.assertTrue(study.load(root/'exact-lts/six/fixed-step.json')['stability_checked'])
                    else:
                        with self.assertRaises(ArithmeticError):study.run(root)
                        self.assertEqual(calls,[]);self.assertEqual(build.call_count,1);self.assertEqual(checker.call_count,1)
                        self.assertEqual(study.load(root/'status.json')['status'],'failed')
                        self.assertEqual(study.load(root/'status.json')['decision'],decision)
                        self.assertTrue(any('STABILITY STOP:' in str(c) for c in printing.call_args_list))
                        self.assertFalse((root/'exact-lts/eight').exists())

if __name__=='__main__':unittest.main()
