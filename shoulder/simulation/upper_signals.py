"""Causal no-contact kinematic inverse-dynamics features, not an external-force decoder."""
import mujoco as mj
import numpy as np

class UpperSignals:
    def __init__(self,m,qa,va,angles,imusite,dt=.005):
        self.m=m
        self.d=mj.MjData(m)
        self.qa=np.asarray(qa); self.va=np.asarray(va)
        self.out=self.va[list(angles)]
        self.pos=m.site_pos[imusite].copy()
        assert np.array_equal(m.site_quat[imusite],np.array([1.,0.,0.,0.]))
        self.dt=dt
        self.rne=np.zeros(m.nv)
        self.qmat=np.zeros(9)
        self.feet=[mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,'robot/'+side+'_ankle_roll_link') for side in ('left','right')]
        assert all(f>0 for f in self.feet)
        self.legs=[np.arange(z,z+6) for z in (6,12)]
        assert all(np.isin(rows,self.va).all() for rows in self.legs)
        self.jacp=np.zeros((3,m.nv));self.jacr=np.zeros((3,m.nv))
        self.leg_regularization=np.diag(np.square([.007,.007,.007,.017,.017,.017]))
    def feature(self,q_prev,qd_prev,qd_completed,gyro_prev,gyro_completed,gravity_prev,specific_force,tau):
        # Canonical yaw and translation are arbitrary for a tree inverse dynamics calculation.
        d,m=self.d,self.m
        d.qpos[:]=0.
        d.qpos[2]=.8
        d.qpos[self.qa]=q_prev
        mj.mju_quatZ2Vec(d.qpos[3:7],-gravity_prev)
        d.qpos[4:7]*=-1.
        mj.mju_quat2Mat(self.qmat,d.qpos[3:7])
        rot=self.qmat.reshape(3,3)
        d.qvel[:]=0.
        d.qvel[3:6]=gyro_prev
        d.qvel[self.va]=qd_prev
        al=(gyro_completed-gyro_prev)/self.dt
        d.qacc[:]=0.
        d.qacc[3:6]=al
        d.qacc[self.va]=(qd_completed-qd_prev)/self.dt
        # Transfer the sensed specific force from the physical pelvis IMU to the freejoint origin.
        d.qacc[:3]=rot@(specific_force-np.cross(al,self.pos)-np.cross(gyro_prev,np.cross(gyro_prev,self.pos)))+m.opt.gravity
        mj.mj_kinematics(m,d)
        mj.mj_comPos(m,d)
        mj.mj_comVel(m,d)
        mj.mj_passive(m,d)
        mj.mj_rne(m,d,1,self.rne)
        specific=self.rne-d.qfrc_passive
        specific[self.va]-=tau
        root=specific[:6].copy()
        for foot,ldof in zip(self.feet,self.legs):
            mj.mj_jacBody(m,d,self.jacp,self.jacr,foot)
            foot_jac=np.concatenate((self.jacp,self.jacr),axis=0)
            A=foot_jac[:,ldof].T
            # Fit an aggregate support-foot wrench from its own leg residual only.
            w=np.linalg.solve(A.T@A+self.leg_regularization,A.T@specific[ldof])
            root-=foot_jac[:,:6].T@w
        return np.r_[specific[self.out],rot.T@root[:3],root[3:6]]
