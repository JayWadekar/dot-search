import sys,json,numpy as np; D='@RUNS@/'; sys.path.insert(0,D+'../..'); from dotsearch import vt
z=np.load(D+'pareto/cache/sig_lowq_BBH7_q0.2_n4000_s41.npz'); i=np.load(D+'ownbank/out/inj7_L41_0.npz'); a=np.load(D+'../../data/vt_events/bbh7_aligned.npz')
r=np.random.default_rng(7); u=r.uniform(size=4000); snr=1/(1/4-u*(1/4-1/40)); w=z['sigma'].astype(float)**3*snr**-2
e={k:a[k] for k in a.files if k.startswith(('noise_b22','noise_iashm')) and '_ext' not in k}; e.update(nseg=a['nseg'],T_seg=a['T_seg'],weight=w/w.mean())
for s in ('b22','iashm'): e[f'inj_{s}'],e[f'inj_{s}_chi2']=i[s].T
R={f'{f:g},{"test" if t else "no test"}':[float(x) for x in vt.vt_ratio(e,'iashm',far=f,test=t)] for f in (1e-2,3e-3,1e-3,3e-4) for t in (1,0)}; print(R); json.dump(R,open(D+'ownbank/lowq.json','w'),indent=1)
