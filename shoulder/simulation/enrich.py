"""Reconstruct V5 observable features from true executed MPU/PD channels of the native Actor."""
import hashlib
from pathlib import Path
import mujoco as m
import numpy as np
from upper_signals import UpperSignals

def sha(f):
    with f.open('rb') as d:return hashlib.file_digest(d,'sha256').hexdigest()

def init(f,refs):
    global MODEL,QA,VA,N0,SCALE,WAIST,SITE,HANDS,HIPS
    MODEL=m.MjModel.from_binary_path(str(f));d=MODEL
    ji=d.actuator_trnid[:,0];QA=d.jnt_qposadr[ji];VA=d.jnt_dofadr[ji]
    names=[m.mj_id2name(d,m.mjtObj.mjOBJ_ACTUATOR,i).split('/')[-1] for i in range(d.nu)]
    N0=np.median(np.load(refs)[:24,QA],axis=0)
    SCALE=np.array([.0745008703 if any(t in n for t in ('wrist_pitch','wrist_yaw')) else
                    .3506614664 if any(t in n for t in ('hip_roll','knee')) else
                    .547546463 if any(t in n for t in ('hip_pitch','hip_yaw','waist_yaw')) else .438577314 for n in names])
    WAIST=[names.index('waist_'+t+'_joint') for t in ('yaw','roll','pitch')]
    sensor=m.mj_name2id(d,m.mjtObj.mjOBJ_SENSOR,'robot/imu_lin_acc');SITE=int(d.sensor_objid[sensor])
    geom=lambda s:m.mj_name2id(d,m.mjtObj.mjOBJ_GEOM,'robot/'+s+'_collision')
    HANDS=[geom(k+'_hand') for k in ('left','right')];HIPS=[geom(k+'_hip') for k in ('left','right')]
    assert all(x>0 for x in HANDS+HIPS)
    return names

def session(i):
    iq,iv,nu=MODEL.nq,MODEL.nv,MODEL.nu
    valid=int(V[i].sum());u=U[i,:valid].reshape(-1,U.shape[-1]).astype('d')
    a,b,c,d,e1,e2,im=np.split(u,np.cumsum([iq,iq,iv,iv,nu,nu]),axis=1)
    x=np.empty((len(u),139),'f')
    kinematics=m.MjData(MODEL)
    rne=UpperSignals(MODEL,QA,VA,WAIST,SITE,.005)
    m0=np.empty(9);m1=np.empty(9)
    for k in range(len(u)):
        m.mju_quat2Mat(m0,a[k,3:7]);m.mju_quat2Mat(m1,b[k,3:7])
        g0=-m0.reshape(3,3)[2];g=-m1.reshape(3,3)[2]
        obs=rne.feature(a[k,QA],c[k,VA],d[k,VA],c[k,3:6],d[k,3:6],g0,im[k],e2[k])
        kinematics.qpos[:]=b[k];m.mj_kinematics(MODEL,kinematics)
        geo=[m.mj_geomDistance(MODEL,kinematics,h,f,.45,None) for h in HANDS for f in HIPS]
        x[k]=np.r_[b[k,QA]-N0,d[k,VA],d[k,3:6],g,(e1[k]-N0)/SCALE,e2[k],im[k],obs,geo,1.]
    return i,x.reshape(valid,4,139)
