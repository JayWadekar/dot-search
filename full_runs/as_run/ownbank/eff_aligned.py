import sys, numpy as np; D='@RUNS@/'; sys.path.insert(0,D+'../../full_runs'); sys.path.insert(0,D+'../..')
from run_bbh7_aligned import bank_effectualness
from dotsearch.template_bank import TemplateBank; from dotsearch.region import Region
S=np.load(D+'../../full_runs/output/bbh7_aligned/test_signals.npz')['S'][:2000]; b=TemplateBank(Region(7)); print(len(b.filters))
a,h=bank_effectualness(S,b.filters); np.savez(D+'ownbank/out/eff7_A.npz',eff_b22=a,eff_iashm=h)
