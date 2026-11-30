"""Independent synthetic local-offset trajectories; no game data."""
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R
import solver
import calibrate

def fixture():
    # 35-joint arbitrary tree; four chains plus two auxiliary children.
    p=[-1]; names=['root']; o=[[0.,0.,0.]]
    for branch in range(4):
        for j in range(8):
            p.append(0 if j==0 else len(p)-1)
            names.append('b%d_%d'%(branch,j))
            o.append([.2*(-1)**branch,.3*(-1)**(branch//2),-.1] if j==0 else [0,0,-.1])
    for j in range(2):
        p.append(0); names.append('aux%d'%j); o.append([.1,0,.2+j*.1])
    o=np.array(o); p=np.array(p); F=20; start=7; fps=42.
    t=np.linspace(0,1,F)
    L=np.tile(np.eye(3),(F,len(p),1,1))
    L[:,0]=R.from_rotvec(np.c_[t*0,t*0,.25*t]).as_matrix()
    L[:,1]=R.from_rotvec(np.c_[.15*t,t*0,t*0]).as_matrix()
    L[:,8]=R.from_rotvec(np.c_[t*0,.13*t,t*0]).as_matrix()
    O=np.broadcast_to(o,(F,len(p),3)).copy()
    O[:,1]=np.einsum('fij,j->fi',R.from_rotvec(np.c_[t*0,.2*t,t*0]).as_matrix(),o[1])
    O[:,9,1]+=.008*np.sin(np.pi*t)
    O[:,33,2]+=.01*t
    root=np.c_[.1*t,t*0,t*0+1.]
    # Independent explicit homogeneous-transform composition, not solver.fk.
    H=np.tile(np.eye(4),(F,len(p),1,1))
    for f in range(F):
        for j,parent in enumerate(p):
            x=np.eye(4);x[:3,:3]=L[f,j];x[:3,3]=root[f] if parent<0 else O[f,j]
            H[f,j]=x if parent<0 else H[f,parent]@x
    P=H[:,:,:3,3]; G=H[:,:,:3,:3]
    rig={'bones':names,'parents':p.tolist(),'coordinateSystem':'XYZ meters, Z up'}
    body=calibrate.make_profile(rig,o,[L],['independent synthetic transforms'])
    path=np.c_[t*0,5*np.arange(F)/fps,t*0]
    local=np.array([.01,0,-.02]); j=8
    target=P[:,j]+np.einsum('fij,j->fi',G[:,j],local)+path
    d={'schema':'sam.keyposes.v1','rig':rig,'timeline':{'start':start,'end':start+F-1,'fps':fps},
       'keys':[{'frame':start+i,'positions':P[i].tolist()} for i in range(F)],
       'localOffsetsM':O.tolist(),
       'solverHints':{'localOffsetOptions':{'maxReferenceRotationDeg':.1},
         'kinematicContacts':[{'id':'moving','bone':names[j],'start':start,'end':start+F-1,'localPointM':local.tolist(),'targetPathM':target.tolist()}],
         'kinematicContactOptions':{'worldTranslationM':path.tolist(),'anchorToleranceM':.005,'slipToleranceMps':.1}}}
    return d,body,P,G,L,O,p

class PrescribedOffsetsTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_fk_independent_and_gradient(self):
        d,b,P,G,L,O,p=fixture()
        g,x=solver.fk(L,P[:,0],O,p)
        np.testing.assert_allclose(x,P,atol=1e-12);np.testing.assert_allclose(g,G,atol=1e-12)
        v=torch.zeros((len(P),len(p),3),dtype=torch.float64,requires_grad=True)
        gt,xt=solver.fkt(solver.exp(v)@torch.tensor(L),torch.tensor(P[:,0]),torch.tensor(O),p)
        np.testing.assert_allclose(xt.detach(),P,atol=1e-12)
        xt.square().sum().backward()
        self.assertTrue(torch.isfinite(v.grad).all())
        h=1e-6; idx=(9,1,1); q=np.zeros(v.shape);q[idx]=h
        def objective(q):
            a=R.from_rotvec(q.reshape(-1,3)).as_matrix().reshape(L.shape)@L
            return np.square(solver.fk(a,P[:,0],O,p)[1]).sum()
        self.assertAlmostEqual(float(v.grad[idx]),(objective(q)-objective(-q))/(2*h),places=5)

    def test_real_size_source_preservation(self):
        d,b,P,G,L,O,p=fixture();saved=copy.deepcopy(d)
        out,r,x,l,*_=solver.solve(d,b,L,12,max_key_mm=.1)
        self.assertEqual(d,saved)
        self.assertEqual(out['localOffsetsM'],d['localOffsetsM'])
        self.assertEqual(out['originalAuthorKeys'],d['keys'])
        self.assertEqual(out['timeline'],d['timeline']);self.assertEqual(out['rig'],d['rig'])
        self.assertEqual(out['solverHints'],d['solverHints'])
        self.assertEqual(r['status'],'KINEMATIC_CANDIDATE')
        self.assertLess(r['final']['key_max_mm'],.1)
        self.assertLess(r['local_offsets']['reference_rotation_max_deg'],.1)
        self.assertLess(r['final']['length_max_error_m'],1e-8)
        self.assertEqual(r['kinematic_contact_final']['status'],'SAMPLED_KINEMATIC_SUPPORT')
        self.assertLess(r['kinematic_contact_final']['anchor_gap_max_m'],.005)
        # Compare sibling geometry to the prescribed local geometry, not a rigid first pose.
        np.testing.assert_allclose(np.linalg.norm(x[:,1]-x[:,9],axis=-1),np.linalg.norm(O[:,1]-O[:,9],axis=-1),atol=1e-10)

    def test_sparse_keys_and_offsets(self):
        d,b,P,G,L,O,p=fixture();d['keys']=[d['keys'][i] for i in (0,7,19)]
        out,r,x,l,*_=solver.solve(d,b,L,8,max_key_mm=.1)
        self.assertEqual(out['localOffsetsM'],d['localOffsetsM'])
        self.assertLess(r['final']['length_max_error_m'],1e-8)
        self.assertLess(r['initial']['key_max_mm'],1e-6)

    def test_incompatible_keys_are_flagged(self):
        d,b,P,G,L,O,p=fixture();d['keys'][-1]['positions'][1][0]+=1.
        out,r,*_=solver.solve(d,b,L,5,max_key_mm=.1)
        self.assertEqual(r['status'],'REVIEW_REQUIRED')
        self.assertIn('BOUNDARY_NOT_EXACT',r['flags'])
        self.assertEqual(out['originalAuthorKeys'],d['keys'])

    def test_validation_and_physical_guard(self):
        d,b,P,G,L,O,p=fixture()
        for bad_track in (O[:-1].tolist(),O[:,:,:2].tolist(),(O*np.nan).tolist()):
            bad=copy.deepcopy(d);bad['localOffsetsM']=bad_track
            with self.assertRaises(ValueError):solver.solve(bad,b,L,2)
        for i,j,k,val in [(0,0,0,.1),(0,1,0,0.)]:
            bad=copy.deepcopy(d)
            if j:bad['localOffsetsM'][i][j]=[0.,0.,0.]
            else:bad['localOffsetsM'][i][j][k]=val
            with self.assertRaises(ValueError):solver.solve(bad,b,L,2)
        for field in ('physical','collisionModel'):
            bad=copy.deepcopy(b);bad[field]={}
            with self.assertRaisesRegex(ValueError,'prescribed local offsets'):
                solver.solve(d,bad,L,2)
        for value in (0,-1,float('nan'),181):
            bad=copy.deepcopy(d);bad['solverHints']['localOffsetOptions']['maxReferenceRotationDeg']=value
            with self.assertRaises(ValueError):solver.solve(bad,b,L,2)
        from tracking import track
        from horizon import optimize
        for fn,schema in [(track,'kineforge.tracking.v1'),(optimize,'kineforge.horizon.v1')]:
            with self.assertRaisesRegex(ValueError,'prescribed local offsets'):
                fn(b,d,{'schema':schema})

    def test_unconverted_physical_direct_calls(self):
        from coupled import Tree,simulate
        from impact import simulate_contact
        from multi_contact import simulate_multi
        d,b,*_=fixture()
        for fn in (simulate,simulate_contact,simulate_multi):
            with self.assertRaisesRegex(ValueError,'prescribed local offsets'):
                fn(b,{'localOffsetsM':d['localOffsetsM']})
        bad=copy.deepcopy(b);bad['localOffsetsM']=d['localOffsetsM']
        with self.assertRaisesRegex(ValueError,'prescribed local offsets'):Tree(bad)

    def test_static_track_legacy_fk_equivalence(self):
        d,b,P,G,L,O,p=fixture()
        o=np.array(b['offsets_m'])
        static=np.broadcast_to(o,O.shape)
        np.testing.assert_array_equal(solver.fk(L,P[:,0],static,p)[1],solver.fk(L,P[:,0],o,p)[1])
        np.testing.assert_array_equal(solver.fkt(torch.tensor(L),torch.tensor(P[:,0]),torch.tensor(static.copy()),p)[1],
                                      solver.fkt(torch.tensor(L),torch.tensor(P[:,0]),torch.tensor(o),p)[1])

    def test_rotation_gate_independent_of_position(self):
        d,b,P,G,L,O,p=fixture()
        # A leaf rotation does not change any joint pivot; rotation gate must still detect it.
        changed=L.copy()
        changed[:,8]=R.from_rotvec([0.,0.,.3]).as_matrix()@L[:,8]
        out,r,*_=solver.solve(d,b,L,3,max_key_mm=.1,initial=changed)
        self.assertIn('REFERENCE_ROTATION_LIMIT',r['initial_flags'])
        self.assertEqual(r['status'],'REVIEW_REQUIRED')
        self.assertIn('REFERENCE_ROTATION_LIMIT',r['flags'])

    def test_cli_analyze_rejects_inconsistent_positions(self):
        d,b,P,G,L,O,p=fixture()
        out,r,*_=solver.solve(d,b,L,8,max_key_mm=.1)
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp); body=tmp/'body.json';solved=tmp/'solved.json';report=tmp/'report.json'
            body.write_text(json.dumps(b));solved.write_text(json.dumps(out))
            cmd=[sys.executable,str(Path(solver.__file__).resolve()),'analyze',str(solved),str(body),str(report)]
            subprocess.run(cmd,check=True,capture_output=True,text=True)
            a=json.loads(report.read_text())
            self.assertLess(a['length_max_error_m'],1e-8)
            self.assertEqual(a['local_offsets']['mode'],'PRESCRIBED')
            bad=copy.deepcopy(out);bad['keyframes'][1]['positions'][1][0]+=.01
            solved.write_text(json.dumps(bad));cmd[-1]=str(tmp/'bad.json')
            result=subprocess.run(cmd,capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('inconsistent solved coordinates and rotations',result.stderr)
            self.assertFalse((tmp/'bad.json').exists())

if __name__=='__main__':unittest.main()
