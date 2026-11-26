import numpy as np
import math
K0 = 2.09

class EKFofBuff:
    def __init__(self):
        self.state = ()
        self.P = None
        self.F = np.array([])
        self.H = np.array([1.,0.,0.,0.])
        self.R = 0.001
        self.Q = np.diag([1e-8,1e-8,1e-8,1e-8])
        self.K0 = K0
        self.I = np.diag([1,1,1,1])
        self.now = -1

    def wrap(self,u):
        return (u + math.pi) % (2*math.pi) - math.pi

    def F12(self,X,pt:float,t:float)->float:
        theta,a,omega,lambd = X
        return -(t-pt) + (math.cos(omega*pt+lambd)-math.cos(omega*t+lambd))/omega
    
    def F13(self, X, pt, t):
        theta, a, w, lam = X
        def g(t1, lam1, w1, a1):
            return a1*(math.cos(w1*t1+lam1)/w1 + t1*math.sin(w1*t1+lam1))/w1
        return g(t, lam, w, a) - g(pt, lam, w, a)

    def F14(self,X,pt:float,t:float)->float:
        theta,a,omega,lambd = X
        return a*(math.sin(omega*t+lambd)-math.sin(omega*pt+lambd))/omega
    
    def f(self,X,pt,t):
        theta,a,omega,lambd = X
        theta = theta + (self.K0-a)*(t-pt)+a*(np.cos(omega*pt+lambd)-np.cos(omega*t+lambd))/omega
        return (theta,a,omega,lambd)

    def state_init(self,X,t):
        self.state = X
        self.P = np.diag([1e-8,1e-8,1e-8,1e-8])
        self.now = t
    
    def update(self,X,P,z,pt,t):
        X = self.f(X,pt,t)
        F = np.array([[1., self.F12(X, pt, t), self.F13(X, pt, t), self.F14(X, pt, t)],
                        [0., 1., 0., 0.],
                        [0., 0., 1., 0.],
                        [0., 0., 0., 1.]])        
        P = F@P@F.T+self.Q*(t-pt)
        y = self.wrap(z - float(self.H @ X))               # 卷绕
        S = float(self.H @ P @ self.H.T) + self.R
        K = (P @ self.H.T) / S                        # (4,1)
        X = X + K.ravel()*y
        A = self.I - np.outer(K, self.H)
        P = A @ P @ A.T + self.R * np.outer(K, K)
        return X, P

    def predict(self,X,t,pret):
        return self.f(X,t,pret)