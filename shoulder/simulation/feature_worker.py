"""CPU-only MuJoCo V5 substep features, exact parity with archived enrich.py."""
import json,sys,multiprocessing as mp
from pathlib import Path
import numpy as np
import mujoco as mj
import enrich
from upper_signals import UpperSignals

def prepare():
 global kin,rne,m0,m1
 kin=mj.MjData(enrich.MODEL)
 rne=UpperSignals(enrich.MODEL,enrich.QA,enrich.VA,enrich.WAIST,enrich.SITE,.005)
 m0=np.empty(9);m1=np.empty(9)

def process(bounds):
 lo,hi=bounds
 sl=slice(lo,hi)
 valid=mask[sl]>0
 out=pack[sl];out[:]=0.
 if not valid.any():return
 u=raw[sl][valid].reshape(-1,raw.shape[-1]).astype('d')
 q,v,a=enrich.MODEL.nq,enrich.MODEL.nv,enrich.MODEL.nu
 q0,q1,v0,v1,ctrl,tau,imu=np.split(u,np.cumsum([q,q,v,v,a,a]),axis=1)
 qa,va,N0,SCALE=enrich.QA,enrich.VA,enrich.N0,enrich.SCALE
 x=np.empty((len(u),139),'f')
 q0j,v0j,v1j=q0[:,qa],v0[:,va],v1[:,va]
 x[:,:29]=q1[:,qa]-N0;x[:,29:58]=v1j;x[:,58:61]=v1[:,3:6]
 x[:,64:93]=(ctrl-N0)/SCALE;x[:,93:122]=tau;x[:,122:125]=imu;x[:,138]=1.
 for k in range(len(x)):
  mj.mju_quat2Mat(m0,q0[k,3:7]);mj.mju_quat2Mat(m1,q1[k,3:7])
  x[k,61:64]=-m1.reshape(3,3)[2]
  x[k,125:134]=rne.feature(q0j[k],v0j[k],v1j[k],v0[k,3:6],v1[k,3:6],-m0.reshape(3,3)[2],imu[k],tau[k])
  kin.qpos[:]=q1[k];mj.mj_kinematics(enrich.MODEL,kin)
  x[k,134:138]=[mj.mj_geomDistance(enrich.MODEL,kin,h,f,.45,None) for h in enrich.HANDS for f in enrich.HIPS]
 out[valid]=x.reshape(-1,4,139)

def main():
 global raw,pack,mask
 asset,ref,folder,n,w=sys.argv[1:];n=int(n);w=min(int(w),n);folder=Path(folder)
 names=enrich.init(asset,ref)
 meta=json.loads(Path(asset).with_name('meta.json').read_text())
 assert names == meta['actuator_order']
 enrich.SCALE=np.array([meta['scales'][k] for k in names])
 m=enrich.MODEL
 raw=np.memmap(folder/'raw.bin','f',mode='r',shape=(n,4,2*m.nq+2*m.nv+2*m.nu+3))
 pack=np.memmap(folder/'pack.bin','f',mode='r+',shape=(n,4,139))
 mask=np.memmap(folder/'mask.bin','u1',mode='r',shape=(n,))
 cuts=np.linspace(0,n,w+1,dtype=int)
 slices=list(zip(cuts[:-1],cuts[1:]))
 with mp.get_context("fork").Pool(w,initializer=prepare) as pool:
  print('READY',flush=True)
  checked=False
  for line in sys.stdin:
   if line.strip()=='stop':return
   assert line.strip()=='step'
   pool.map(process,slices,chunksize=1)
   if not checked:
    for idx in np.flatnonzero(mask)[:6]:
     enrich.U=raw[:,None];enrich.V=(mask>0)[:,None]
     old=enrich.session(int(idx))[1][0]
     np.testing.assert_array_equal(pack[idx],old)
    checked=bool(np.any(mask))
   print('OK',flush=True)

if __name__=='__main__':main()
