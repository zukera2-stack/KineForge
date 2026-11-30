import copy
import unittest
import numpy as np
import torch
import solver
import calibrate
import kinematic_support as ks


def fixture(drift=0.0, count=35):
    # Synthetic branched rigid tree: four 8-segment chains and auxiliary tips.
    # No character anatomy or game assets.
    assert count == 35
    parents = [-1]
    names = ['root']
    offsets = [[0., 0., 0.]]
    tips = []
    for side in (-1, 1):
        for end in (-1, 1):
            for j in range(8):
                parents.append(0 if j == 0 else len(parents)-1)
                names.append('branch_%d_%d_%d' % (side, end, j))
                offsets.append([.3*side, .4*end, -.1] if j == 0 else [0, 0, -.1])
            tips.append(len(parents)-1)
    for j in range(2):
        parents.append(0)
        names.append('aux_%d' % j)
        offsets.append([0, .1, .2+j*.1])
    rig = {'bones': names, 'parents': parents, 'coordinateSystem': 'XYZ meters; Z up'}
    F, start, fps = 31, 5, 30
    t = np.arange(F)/fps
    travel = np.c_[t*0, t*5, t*0]
    root = -travel
    root[:, 2] += 1
    root[:, 1] += drift*t
    o = np.array(offsets)
    L = np.tile(np.eye(3), (F, count, 1, 1))
    G, P = solver.fk(L, root, o, parents)
    body = calibrate.make_profile(rig, o, [L], ['synthetic independent four-branch rig'])
    contacts = [{'id': str(j), 'bone': names[j], 'start': start, 'end': start+F-1,
                 'localPointM': [0, .02, -.03],
                 'anchorM': (P[0,j]+[0,.02,-.03]).tolist()} for j in tips]
    d = {'schema': 'sam.keyposes.v1', 'rig': rig,
         'timeline': {'start':start,'end':start+F-1,'fps':fps},
         'keys': [{'frame':start+i,'positions':P[i].tolist()} for i in (0, F-1)],
         'solverHints': {'kinematicContacts': contacts,
                         'kinematicContactOptions': {'worldTranslationM': travel.tolist(),
                          'anchorToleranceM': .005, 'slipToleranceMps': .05}}}
    return d, body, G, P, L


class WorldSupportTests(unittest.TestCase):
    def test_four_branches_fixed_world_points(self):
        d,b,G,P,L=fixture()
        r=ks.report(G,P,30,ks.prepare(d,b))
        self.assertEqual(r['status'],'SAMPLED_KINEMATIC_SUPPORT')
        self.assertEqual(len(r['contacts']),4)
        self.assertLess(r['anchor_gap_max_m'],1e-12)
        self.assertLess(r['slip_max_mps'],1e-10)

    def test_known_slip_and_bad_anchor(self):
        d,b,G,P,L=fixture(.2)
        r=ks.report(G,P,30,ks.prepare(d,b))
        self.assertAlmostEqual(r['anchor_gap_max_m'],.2)
        self.assertAlmostEqual(r['slip_rms_mps'],.2)
        self.assertIn('KINEMATIC_CONTACT_ANCHOR_DRIFT',r['flags'])
        self.assertIn('KINEMATIC_CONTACT_SLIP',r['flags'])

    def test_local_offset_rotates(self):
        d,b,G,P,L=fixture()
        a=d['solverHints']['kinematicContacts'][0]
        j=d['rig']['bones'].index(a['bone'])
        G[:,j]=np.array([[0,-1,0],[1,0,0],[0,0,1]])
        r=ks.report(G,P,30,ks.prepare(d,b))
        self.assertAlmostEqual(r['anchor_gap_max_m'],np.sqrt(2)*.02)
        self.assertLess(r['slip_max_mps'],1e-10)

    def test_gradient(self):
        d,b,G,P,L=fixture(.2)
        p=torch.tensor(P,dtype=torch.float64,requires_grad=True)
        loss=ks.cost(torch.tensor(G),p,30,ks.prepare(d,b))
        loss.backward()
        self.assertTrue(torch.isfinite(p.grad).all())
        idx=(15,8,1)
        h=1e-6
        pp=P.copy();pm=P.copy();pp[idx]+=h;pm[idx]-=h
        q=lambda x:float(ks.cost(torch.tensor(G),torch.tensor(x),30,ks.prepare(d,b)))
        self.assertAlmostEqual(float(p.grad[idx]),(q(pp)-q(pm))/(2*h),places=6)

    def test_invalid_contract(self):
        d,b,*_=fixture()
        for k,v in [('bone','missing'),('end',100),('localPointM',[0,0,float('nan')])]:
            bad=copy.deepcopy(d);bad['solverHints']['kinematicContacts'][0][k]=v
            with self.assertRaises(ValueError):ks.prepare(bad,b)
        bad=copy.deepcopy(d);bad['solverHints']['kinematicContacts'][1]['id']=bad['solverHints']['kinematicContacts'][0]['id']
        with self.assertRaises(ValueError):ks.prepare(bad,b)
        bad=copy.deepcopy(d);bad['solverHints']['kinematicContactOptions']['worldTranslationM']=[[0,0,0]]
        with self.assertRaises(ValueError):ks.prepare(bad,b)
        bad=copy.deepcopy(b);bad['physical']={}
        with self.assertRaises(ValueError):ks.prepare(d,bad)
        self.assertIsNone(ks.prepare({**d,'solverHints':{}},b))

    def test_full_rig_existing_solver(self):
        d,b,G,P,L=fixture()
        out,r,*_=solver.solve(d,b,L,8,max_key_mm=.1)
        self.assertEqual(out['rig'],d['rig'])
        self.assertEqual(out['timeline'],d['timeline'])
        self.assertEqual(out['originalAuthorKeys'],d['keys'])
        self.assertEqual(out['solverHints'],d['solverHints'])
        self.assertEqual(r['kinematic_contact_final']['status'],'SAMPLED_KINEMATIC_SUPPORT')
        self.assertLess(r['final']['length_max_error_m'],1e-8)
        self.assertEqual(len(out['keyframes']),31)

    def test_optimizer_reduces_world_anchor_error(self):
        d,b,G,P,L=fixture()
        cfg=d['solverHints']['kinematicContactOptions']
        cfg['anchorWeight']=1000.
        cfg['slipWeightS2']=1.
        t=np.linspace(0,1,len(P))
        path=np.array(cfg['worldTranslationM'])
        path[:,1]+=.04*4*t*(1-t)
        cfg['worldTranslationM']=path.tolist()
        out,r,*_=solver.solve(d,b,L,40,max_key_mm=.1)
        self.assertGreater(r['kinematic_contact_initial']['anchor_gap_max_m'],.039)
        self.assertLess(r['kinematic_contact_final']['anchor_gap_max_m'],
                        r['kinematic_contact_initial']['anchor_gap_max_m']*.6)
        self.assertEqual(out['originalAuthorKeys'],d['keys'])
        self.assertEqual(out['solverHints'],d['solverHints'])
        self.assertLess(r['final']['length_max_error_m'],1e-8)

    def test_intended_sliding_is_not_a_defect(self):
        d,b,G,P,L=fixture(.2)
        t=np.arange(len(P))/30
        for a in d['solverHints']['kinematicContacts']:
            anchor=np.array(a.pop('anchorM'))
            path=np.broadcast_to(anchor,(len(P),3)).copy()
            path[:,1]+=.2*t
            a['targetPathM']=path.tolist()
        r=ks.report(G,P,30,ks.prepare(d,b))
        self.assertEqual(r['status'],'SAMPLED_KINEMATIC_SUPPORT')
        self.assertLess(r['slip_max_mps'],1e-10)
        self.assertAlmostEqual(r['contacts'][0]['actual_speed_max_mps'],.2)
        self.assertAlmostEqual(r['contacts'][0]['intended_speed_max_mps'],.2)
        self.assertEqual(r['contacts'][0]['mode'],'PRESCRIBED_PATH')
        bad=copy.deepcopy(d)
        bad['solverHints']['kinematicContacts'][0]['anchorM']=[0,0,0]
        with self.assertRaises(ValueError):ks.prepare(bad,b)

    def test_unconstrained_intervals_are_not_slip(self):
        d,b,G,P,L=fixture()
        for a in d['solverHints']['kinematicContacts']:
            a['end']=a['start']+5
        P[6:,:,1]+=10.
        r=ks.report(G,P,30,ks.prepare(d,b))
        self.assertEqual(r['status'],'SAMPLED_KINEMATIC_SUPPORT')

    def test_one_frame_anchor_is_not_velocity_measurement(self):
        d,b,G,P,L=fixture()
        d['solverHints']['kinematicContacts']=d['solverHints']['kinematicContacts'][:1]
        a=d['solverHints']['kinematicContacts'][0]
        a['end']=a['start']
        r=ks.report(G,P,30,ks.prepare(d,b))
        self.assertIsNone(r['slip_max_mps'])
        self.assertIsNone(r['slip_rms_mps'])
        self.assertEqual(r['contacts'][0]['slip_intervals'],0)

    def test_physical_replay_requires_conversion(self):
        from tracking import track
        from horizon import optimize
        d,b,*_=fixture()
        with self.assertRaisesRegex(ValueError,'explicit world-space conversion'):
            track(b,d,{'schema':'kineforge.tracking.v1'})
        with self.assertRaisesRegex(ValueError,'explicit world-space conversion'):
            optimize(b,d,{'schema':'kineforge.horizon.v1'})

    def test_contradictory_endpoint_not_accepted(self):
        d,b,G,P,L=fixture(.2)
        out,r,*_=solver.solve(d,b,L,8,max_key_mm=.1)
        self.assertEqual(r['status'],'REVIEW_REQUIRED')
        self.assertIn('KINEMATIC_CONTACT_ANCHOR_DRIFT',r['flags'])
        self.assertEqual(out['originalAuthorKeys'],d['keys'])


if __name__ == '__main__':
    unittest.main()
