"""12841-point eccentric + precessing files (no test): add own-bank b22 (b22_ext = previous).  Then numbers for the text."""
import numpy as np, sys; D='@RUNS@/'; R=D+'../../data/vt_events/'; B=D+'ownbank/data_ext/vt_events/'; sys.path.insert(0,D+'../..')
from dotsearch import vt
z=[np.load(D+f'ownbank/out/inj2_{s}_0.npz') for s in ('T23','T24')]; idx=np.concatenate([x['idx'] for x in z]); inj=np.concatenate([x['b22'] for x in z])[:,0]; t=np.load(D+'ecc/results/t15_chi2_emin51k_ac/trig.npz')['idx']
L=D+'ecc/results/t13_r8base_ac/'; import os
for n,full in (('_12841pts',True),('_12841pts_all_noise',False)):
    e=dict(np.load(B+f'bbh2_eccentric_precessing{n}.npz')); seg=[i for i in range(400) if os.path.exists(L+f'noise_seg{i}.npz') and (not full or os.path.exists(L+f'full_noise{i}.npz'))]; assert len(seg)==int(e['nseg'])
    want=np.setdiff1d(t,[2562]); assert len(want)==len(e['weight']); v=inj[np.searchsorted(idx,want)]; c=np.corrcoef(v,e['inj_b22'])[0,1]; print(n,'corr',c,'max own-ext',(v-e['inj_b22']).max())
    N=np.stack([np.load(D+f'ownbank/out/noise2_{i:03d}.npz')['b22_0'] for i in seg]); fl=np.sort(N.ravel())[::-1][int(.03*len(seg)*128)]; k=N>=fl
    for q in ('noise_b22','noise_b22_seg','inj_b22'): e[q.replace('b22','b22_ext')]=e[q]
    e.update(noise_b22=N[k].astype(np.float32),noise_b22_seg=np.nonzero(k)[0].astype(np.int16),inj_b22=v.astype(np.float32)); np.savez_compressed(R+f'bbh2_eccentric_precessing{n}.npz',**e)
    print('  dot/22 %.3f+-%.3f'%vt.vt_ratio(e,'dotsearch',test=False),'ext %.3f+-%.3f'%vt.vt_ratio(e,'dotsearch','b22_ext',test=False))
e=dict(np.load(B+'bbh2_two_detectors.npz')); V=np.load(D+'ownbank/out/two_noise.npz')['V']; k=V>=np.sort(V.ravel())[::-1][8000]          # two detectors
for q in ('noise_b22','noise_b22_seg','inj_b22'): e[q.replace('b22','b22_ext')]=e[q]
e.update(noise_b22=V[k].astype(np.float32),noise_b22_seg=np.nonzero(k)[1].astype(np.int16),inj_b22=np.load(D+'ownbank/out/two_inj.npy').astype(np.float32)); np.savez_compressed(R+'bbh2_two_detectors.npz',**e)
e=vt.load_events(R+'bbh7_aligned.npz')
for far in (1e-3,3e-4,3e-3):
  for l,s in (('all',None),('q<.2',e['q']<.2),('q<.1',e['q']<.1),('q>.2',e['q']>.2)):
    print(far,l,*('%s test=%d: %.3f+-%.3f;'%(a+'/'+b,t,*vt.vt_ratio(e,a,b,far,t,s)) for t in (1,0) for a,b in (('iashm','b22'),('iashm_ext','b22_ext'),('dotsearch','iashm'))))
print('weight q<.2',e['weight'][e['q']<.2].sum()/e['weight'].sum(), (e['q']<.2).sum())
e=vt.load_events(R+'bbh2_precessing.npz'); print('cut_global',vt.vt_ratio(e,'cut_global'),vt.vt_ratio(e,'full'), 'local/global', vt.vt_ratio(e,'dotsearch','cut_global'))
