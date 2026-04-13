#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Feb 29 17:50:44 2024

@author: sayantanchoudhury
"""

import numpy as np
from scipy.optimize import linprog

class QuadGame():
    def __init__(self, n_feature, n_data, L_A = 1, mu_A = 0.01, L_B = 1, L_C = 100, mu_C = 50):
        self.n_feature = int(n_feature/2)
        self.n_data = n_data
        self.L_A = L_A
        self.mu_A = mu_A
        self.L_B = L_B
        self.L_C = L_C
        self.mu_C = mu_C
        
        ### Generate Data
        A, B, C, M, z, smoothness_data = [], [], [], [], [], []
        
        for _ in range(n_data):
            
            evalues = np.random.uniform(self.mu_A, self.L_A, self.n_feature)
            rndm_mx = np.random.normal(0, 1, (self.n_feature, self.n_feature))
            _, Q = np.linalg.eig(rndm_mx.T @ rndm_mx)
            A.append(Q @ np.diag(evalues) @ Q.T)
            
            
            evalues = np.random.uniform(self.mu_C, self.L_C, self.n_feature)
            rndm_mx = np.random.normal(0, 1, (self.n_feature, self.n_feature))
            _, Q = np.linalg.eig(rndm_mx.T @ rndm_mx)
            C.append(Q @ np.diag(evalues) @ Q.T)
            
            evalues = np.random.uniform(0, self.L_B, self.n_feature)
            rndm_mx = np.random.normal(0, 1, (self.n_feature, self.n_feature))
            _, Q = np.linalg.eig(rndm_mx.T @ rndm_mx)
            B.append(Q @ np.diag(evalues) @ Q.T)
            
            M.append(np.block([[A[-1], B[-1]], [-B[-1], C[-1]]]))
            z.append(np.concatenate((np.random.normal(0,1,self.n_feature), np.random.normal(0,1,self.n_feature))))
            smoothness_data.append(np.sqrt(max(np.linalg.eig(M[-1].T @ M[-1])[0])))
        
        self.Mtotal = np.mean(M, axis = 0)
        self.x_optimal = - np.linalg.inv(self.Mtotal) @ np.mean(z, axis = 0)
        self.M = np.array(M)
        self.z = np.array(z)
        self.smoothness_data = np.array(smoothness_data)
        self.max_smoothness = np.max(smoothness_data)
        self.smoothness = np.sqrt(max(np.linalg.eig(self.Mtotal.T @ self.Mtotal)[0]))
        self.mu = min(np.sqrt(min(np.linalg.eig(np.mean(A, axis = 0) @ np.mean(A, axis = 0).T)[0])),
                      np.sqrt(min(np.linalg.eig(np.mean(C, axis = 0) @ np.mean(C, axis = 0).T)[0])))
      
    """
    Operator to compute gradients
    
    """
        
    def grad(self, x, method = 'full-batch', minibatch = 1, index = None):
        if method == 'full-batch':
            return self.Mtotal@x + np.mean(self.z, axis=0)
        elif method == 'mini-batch':
            if index is None:
                index = np.random.choice(np.arange(self.n_data), minibatch, replace = False)
            return np.mean(self.M[index], axis = 0)@x + np.mean(self.z[index], axis = 0)
        
    """
    Note that we compute the relative distance assuming we start the method from origin
    
    """
    def optdist(self, x):
        return np.sum((x - self.x_optimal)**2)
    



"""
Bilinear Problems

"""

class Bilinear():
    def __init__(self, n_feature, n_data, L_B = 1):
        self.n_feature = int(n_feature/2)
        self.n_data = n_data
        self.L_B = L_B
        
        ### Generate Data
        B, M, smoothness_data = [], [], []
        
        for _ in range(n_data):

            evalues = np.random.uniform(0, self.L_B, self.n_feature)
            rndm_mx = np.random.normal(0, 1, (self.n_feature, self.n_feature))
            _, Q = np.linalg.eig(rndm_mx.T @ rndm_mx)
            B.append(Q @ np.diag(evalues) @ Q.T)
            
            M.append(np.block([[np.zeros((self.n_feature, self.n_feature)), B[-1]], [-B[-1], np.zeros((self.n_feature, self.n_feature))]]))
            smoothness_data.append(np.sqrt(max(np.linalg.eig(M[-1].T @ M[-1])[0])))
        
        self.Mtotal = np.mean(M, axis = 0)
        self.x_optimal = 0
        self.M = np.array(M)
        self.smoothness_data = np.array(smoothness_data)
        self.max_smoothness = np.max(smoothness_data)
        self.smoothness = np.sqrt(max(np.linalg.eig(self.Mtotal.T @ self.Mtotal)[0]))
      
    """
    Operator to compute gradients
    
    """
        
    def grad(self, x, method = 'full-batch', minibatch = 1, index = None):
        if method == 'full-batch':
            return self.Mtotal@x
        elif method == 'mini-batch':
            if index is None:
                index = np.random.choice(np.arange(self.n_data), minibatch, replace = False)
            return np.mean(self.M[index], axis = 0)@x 
        
    """
    Note that we compute the relative distance assuming we start the method from origin
    
    """
    def optdist(self, x):
        return np.sum((x - self.x_optimal)**2)

    
    
    

"""
Impotance sampling on QuadGame

"""    

class QuadGameImp():
    def __init__(self, n_feature, n_data, L_max = 100 ,L_A = 1, mu_A = 0.01, L_B = 1, L_C = 1, mu_C = .01):
        self.n_feature = int(n_feature/2)
        self.n_data = n_data
        self.L_max = L_max
        self.L_A = L_A
        self.mu_A = mu_A
        self.L_B = L_B
        self.L_C = L_C
        self.mu_C = mu_C
        
        ### Generate Data
        A, B, C, M, z, smoothness_data = [], [], [], [], [], []
        
        for data in range(n_data):
            
            if data == 0:
                evalues = np.random.uniform(self.mu_A, self.L_max, self.n_feature)
                rndm_mx = np.random.normal(0, 1, (self.n_feature, self.n_feature))
                _, Q = np.linalg.eig(rndm_mx.T @ rndm_mx)
                A.append(Q @ np.diag(evalues) @ Q.T)
                
                
                evalues = np.random.uniform(self.mu_C, self.L_max, self.n_feature)
                rndm_mx = np.random.normal(0, 1, (self.n_feature, self.n_feature))
                _, Q = np.linalg.eig(rndm_mx.T @ rndm_mx)
                C.append(Q @ np.diag(evalues) @ Q.T)
                
                evalues = np.random.uniform(0, self.L_max, self.n_feature)
                rndm_mx = np.random.normal(0, 1, (self.n_feature, self.n_feature))
                _, Q = np.linalg.eig(rndm_mx.T @ rndm_mx)
                B.append(Q @ np.diag(evalues) @ Q.T)
                
            else:
                evalues = np.random.uniform(self.mu_A, self.L_A, self.n_feature)
                rndm_mx = np.random.normal(0, 1, (self.n_feature, self.n_feature))
                _, Q = np.linalg.eig(rndm_mx.T @ rndm_mx)
                A.append(Q @ np.diag(evalues) @ Q.T)
                
                
                evalues = np.random.uniform(self.mu_C, self.L_C, self.n_feature)
                rndm_mx = np.random.normal(0, 1, (self.n_feature, self.n_feature))
                _, Q = np.linalg.eig(rndm_mx.T @ rndm_mx)
                C.append(Q @ np.diag(evalues) @ Q.T)
                
                evalues = np.random.uniform(0, self.L_B, self.n_feature)
                rndm_mx = np.random.normal(0, 1, (self.n_feature, self.n_feature))
                _, Q = np.linalg.eig(rndm_mx.T @ rndm_mx)
                B.append(Q @ np.diag(evalues) @ Q.T)
            
            M.append(np.block([[A[-1], B[-1]], [-B[-1], C[-1]]]))
            z.append(np.concatenate((np.random.normal(0,1,self.n_feature), np.random.normal(0,1,self.n_feature))))
            smoothness_data.append(np.sqrt(max(np.linalg.eig(M[-1].T @ M[-1])[0])))
        
        self.Mtotal = np.mean(M, axis = 0)
        self.x_optimal = - np.linalg.inv(self.Mtotal) @ np.mean(z, axis = 0)
        self.M = np.array(M)
        self.z = np.array(z)
        self.smoothness_data = np.array(smoothness_data)
        self.max_smoothness = np.max(smoothness_data)
        self.smoothness = np.sqrt(max(np.linalg.eig(self.Mtotal.T @ self.Mtotal)[0]))
      
    """
    Operator to compute gradients
    
    """
        
    def grad(self, x, method = 'full-batch', minibatch = 1, index = None):
        if method == 'full-batch':
            return self.Mtotal@x + np.mean(self.z, axis=0)
        elif method == 'mini-batch':
            if index is None:
                index = np.random.choice(np.arange(self.n_data), minibatch, replace = False)
            return np.mean(self.M[index], axis = 0)@x + np.mean(self.z[index], axis = 0)
        
    """
    Note that we compute the relative distance assuming we start the method from origin
    
    """
    def optdist(self, x):
        return np.sum((x - self.x_optimal)**2)

class monotoneQuadGame():
    def __init__(self, n_feature, n_data, L = 1):
        self.n_feature = int(n_feature/2)
        self.n_data = n_data
        self.L = L
        
        ### Generate Data
        A, B, C, M, z, smoothness_data = [], [], [], [], [], []
        
        for _ in range(n_data):
            
            evalues = np.random.uniform(0, self.L, self.n_feature)
            evalues[:(self.n_feature//3)] = 0                                                            # ensure atleast one eigenvalue is 0 to make this problem monotone
            A.append(np.diag(evalues))
            
            
            evalues = np.random.uniform(0, self.L, self.n_feature)
            evalues[:(self.n_feature//3)] = 0                                                             # ensure atleast one eigenvalue is 0 to make this problem monotone
            C.append(np.diag(evalues))
            
            B.append(np.zeros((self.n_feature, self.n_feature)))
            
            M.append(np.block([[A[-1], B[-1]], [-B[-1], C[-1]]]))
            z.append(np.concatenate((np.random.normal(0,1,self.n_feature), np.random.normal(0,1,self.n_feature))))
            smoothness_data.append(np.sqrt(max(np.linalg.eig(M[-1].T @ M[-1])[0])))
        
        self.Mtotal = np.mean(M, axis = 0)
        self.M = np.array(M)
        self.z = np.array(z)
        self.smoothness_data = np.array(smoothness_data)
        self.max_smoothness = np.max(smoothness_data)
        self.smoothness = np.sqrt(max(np.linalg.eig(self.Mtotal.T @ self.Mtotal)[0]))
        
        self.A = np.array(A)
        self.C = np.array(C)
      
    """
    Operator to compute gradients
    
    """
        
    def grad(self, x, method = 'full-batch', minibatch = 1, index = None):
        if method == 'full-batch':
            return self.Mtotal@x + np.mean(self.z, axis=0)
        elif method == 'mini-batch':
            if index is None:
                index = np.random.choice(np.arange(self.n_data), minibatch, replace = False)
            return np.mean(self.M[index], axis = 0)@x + np.mean(self.z[index], axis = 0)
    
    """
    Compute the gradient norm
    
    """
    def gradnorm(self, x):
        return np.sum((self.Mtotal@x + np.mean(self.z, axis=0))**2)
    
    
    
class PolicemenBurglar():
    def __init__(self, row, col, n_data):
        self.row = row
        self.col = col
        self.n_data = n_data
        
        np.random.seed(0)
        theta = .8
        M_data = []
        smoothness_data = []
        
        for _ in range(self.n_data):
            A = np.zeros((self.row, self.col))
            for i in range(self.row):
                for j in range(self.col):
                    A[i, j] = np.abs(np.random.normal(0, 1) * (1 - np.exp(-theta * np.abs(i - j))))
            M_data.append(np.block([[np.zeros((self.row, self.row)), A], [-np.transpose(A), np.zeros((self.col, self.col))]]))
            smoothness_data.append(np.sqrt(max(np.linalg.eig(M_data[-1].T @ M_data[-1])[0])))
        
        self.M_data = np.array(M_data)
        self.Mtotal = np.mean(M_data, axis = 0)
        self.A = self.Mtotal[:self.row, self.row:]
        self.max_smoothness = np.max(smoothness_data)
        self.smoothness = np.sqrt(np.max(np.linalg.eig(self.Mtotal.T @ self.Mtotal)[0]))
    
    """
    Operator to compute gradients
    
    """
    
    def grad(self, x, method = 'full-batch', minibatch = 1, index = None):
        if method == 'full-batch':
            return self.Mtotal @ x
        elif method == 'mini-batch':
            if index is None:
                index = np.random.choice(np.arange(self.n_data), minibatch, replace = False)
            return np.mean(self.M_data[index], axis = 0)@x
        
    """
    Compute Duality Gap
    
    """    
    
    def dualgap(self, x):
        x1 = x[:self.row]
        x2 = x[self.row:]
        primal = linprog(c = (self.A @ x2).tolist(), A_eq = [[1]*self.row], b_eq = [1]).fun             # solve a linear prog to compute primal
        dual = linprog(c = (-np.transpose(self.A) @ x1).tolist(), A_eq = [[1]*self.col], b_eq = [1]).fun   # solve a linear prog to compute dual
        return -(dual + primal)
    
    
    

"""
WGAN 

"""

class WGAN():
    def __init__(self, n_data, mu = np.random.randint(0, 50, 2)):
        n_dim = len(mu)
        self.n_dim = n_dim
        self.n_data = n_data
        self.mu = mu
        
        np.random.seed(1024)
        v_data = []
        for _ in range(self.n_data):
            x = np.random.multivariate_normal(mu, np.eye(n_dim))
            z = np.random.multivariate_normal(np.zeros(n_dim), np.eye(n_dim))
            v_data.append(x - z)
        self.v_data = np.array(v_data)
        
    """
    Operator to compute gradients
    
    """
    
    def grad(self, x, method = 'full-batch', minibatch = 1, index = None):
        x1 = x[:self.n_dim]
        x2 = x[self.n_dim:]
        if method == 'full-batch':
            v = np.mean(self.v_data, axis = 0)
        elif method == 'mini-batch':
            if index is None:
                index = np.random.choice(np.arange(self.n_data), minibatch, replace = False)
            v = np.mean(self.v_data[index], axis = 0)
        return np.concatenate((-x2, x1 - v))
    
    """
    Distance to Optimality
    
    """
    
    def distopt(self, x):
        x1 = x[:self.n_dim]
        return np.linalg.norm(x1 - self.mu)**2
    
    
class WGAN_covariance():
    def __init__(self, n_data, sigma):
        n_dim = np.shape(sigma)[0]
        self.n_data = n_data
        self.sigma = sigma 
        self.n_dim = n_dim
        
        np.random.seed(1024)
        x_data = []
        z_data = []
        for _ in range(self.n_data):
            x_data.append(np.random.multivariate_normal(np.zeros(n_dim), sigma))
            z_data.append(np.random.multivariate_normal(np.zeros(n_dim), np.eye(n_dim)))
        self.x_data = np.array(x_data)
        self.z_data = np.array(z_data)
        
    """
    Operator to compute gradients
    
    """
        
    def grad(self, X, method = 'full-batch', minibatch = 1, index = None):
        W = X[:self.n_dim]
        V = X[self.n_dim:]
        gradW, gradV = 0, 0
        if method == 'full-batch':
            for i in range(self.n_data):
                gradW = gradW + np.outer(self.x_data[i], self.x_data[i]) - V @ np.outer(self.z_data[i], self.z_data[i]) @ np.transpose(V)
                gradV = gradV - (W + np.transpose(W)) @ V @ np.outer(self.z_data[i], self.z_data[i])
            gradW = gradW/self.n_data
            gradV = gradV/self.n_data
            
        elif method == 'mini-batch':
            if index is None:
                index = np.random.choice(np.arange(self.n_data), minibatch, replace = False)
            for i in index:
                gradW = gradW + np.outer(self.x_data[i], self.x_data[i]) - V @ np.outer(self.z_data[i], self.z_data[i]) @ V.T
                gradV = gradV - (W + W.T) @ V @ np.outer(self.z_data[i], self.z_data[i])
            gradW = gradW/self.n_data
            gradV = gradV/self.n_data
        return np.concatenate((-gradW, gradV))
    
    
    """
    Distance to Optimality
    
    """
                
    def distopt(self, X):
        V = X[self.n_dim:]
        return np.linalg.norm(self.sigma - V @ V.T, ord = 'fro')**2
    
    
"""
Bilinear Game

"""
class BilinearGame():
    def __init__(self, n_feature, smallest_singularval = 0, largest_singularval = 1):
        self.n_feature = n_feature
        
        rndm_mx = np.random.normal(0, 1, (self.n_feature, self.n_feature))
        _, U = np.linalg.eig(rndm_mx.T @ rndm_mx)
        
        rndm_mx = np.random.normal(0, 1, (self.n_feature, self.n_feature))
        _, V = np.linalg.eig(rndm_mx.T @ rndm_mx)
        
        singular_val = np.random.uniform(smallest_singularval, largest_singularval, n_feature)
        singular_val[0], singular_val[-1] = smallest_singularval, largest_singularval
        
        self.B = U @ np.diag(singular_val) @ V.T
        self.x_star = np.random.normal(10, 1, n_feature)
        self.y_star = np.random.normal(0, 1, n_feature)
        self.x_optimal = np.concatenate((self.x_star, self.y_star))
        
        self.a = - self.B @ self.y_star
        self.b = - self.B.T @ self.x_star
        
        self.M = np.block([[np.zeros((self.n_feature, self.n_feature)), self.B],
                           [-self.B.T, np.zeros((self.n_feature, self.n_feature))]])
        self.z = np.concatenate((self.a, -self.b))
        
        
    """
    Operator to compute gradients
    
    """
        
    def grad(self, x):
        return self.M @ x + self.z
    
    """
    Note that we compute the relative distance assuming we start the method from origin
    
    """
    
    def optdist(self, x):
        return np.sum((x - self.x_optimal)**2)
      
    
class MonotoneGame():
    def __init__(self, n_feature):
        self.n_feature = n_feature
        # M = NN^T + S + D
        self.N = np.random.normal(0, 1, size = (n_feature, n_feature))
        S = np.random.normal(0, 1, size = (n_feature, n_feature))
        self.S = .5 * (S - S.T)
        self.D = np.diag(np.random.uniform(0, 1, n_feature))
        self.M = self.N @ self.N.T + self.S + self.D
        # store vector z
        self.z = np.random.normal(0, 1, n_feature)
        # store smoothness
        self.smoothness = np.sqrt(np.max(np.linalg.eig(self.M.T @ self.M)[0]))
        
    def grad(self, x):
        # grad is Mx + z
        return self.M @ x + self.z
    
    
    
class InterpolatedGame():
    def __init__(self, n_feature, n_data, L_A = 1, mu_A = 0.01, L_B = 1, L_C = 100, mu_C = 50):
        # Store parameters
        self.n_feature = int(n_feature //2)
        self.n_data = n_data
        self.L_A = L_A
        self.mu_A = mu_A
        self.L_B = L_B
        self.L_C = L_C
        self.mu_C = mu_C
        
        # Sample the optimal point
        self.x_optimal = np.random.normal(0, 1, 2 * self.n_feature)
        
        ### Generate Data
        A, B, C, M, smoothness_data = [], [], [], [], []
        
        for _ in range(n_data):
            
            evalues = np.random.uniform(self.mu_A, self.L_A, self.n_feature)
            rndm_mx = np.random.normal(0, 1, (self.n_feature, self.n_feature))
            _, Q = np.linalg.eig(rndm_mx.T @ rndm_mx)
            A.append(Q @ np.diag(evalues) @ Q.T)
            
            
            evalues = np.random.uniform(self.mu_C, self.L_C, self.n_feature)
            rndm_mx = np.random.normal(0, 1, (self.n_feature, self.n_feature))
            _, Q = np.linalg.eig(rndm_mx.T @ rndm_mx)
            C.append(Q @ np.diag(evalues) @ Q.T)
            
            evalues = np.random.uniform(0, self.L_B, self.n_feature)
            rndm_mx = np.random.normal(0, 1, (self.n_feature, self.n_feature))
            _, Q = np.linalg.eig(rndm_mx.T @ rndm_mx)
            B.append(Q @ np.diag(evalues) @ Q.T)
            
            M.append(np.block([[A[-1], B[-1]], [-B[-1], C[-1]]]))
            smoothness_data.append(np.sqrt(max(np.linalg.eig(M[-1].T @ M[-1])[0])))
        
        self.Mtotal = np.mean(M, axis = 0)
        self.M = np.array(M)
        
        # Sample the vector z
        z = []
        for i in range(n_data):
            z.append(-M[i] @ self.x_optimal)
        self.z = np.array(z)
        
        self.smoothness_data = np.array(smoothness_data)
        self.max_smoothness = np.max(smoothness_data)
        self.smoothness = np.sqrt(max(np.linalg.eig(self.Mtotal.T @ self.Mtotal)[0]))
        self.mu = min(np.sqrt(min(np.linalg.eig(np.mean(A, axis = 0) @ np.mean(A, axis = 0).T)[0])),
                      np.sqrt(min(np.linalg.eig(np.mean(C, axis = 0) @ np.mean(C, axis = 0).T)[0])))
      
        
        
    """
    Operator to compute gradients
    
    """
        
    def grad(self, x, method = 'full-batch', minibatch = 1, index = None):
        if method == 'full-batch':
            return self.Mtotal@x + np.mean(self.z, axis=0)
        elif method == 'mini-batch':
            if index is None:
                index = np.random.choice(np.arange(self.n_data), minibatch, replace = False)
            return np.mean(self.M[index], axis = 0)@x + np.mean(self.z[index], axis = 0)
        
    """
    Note that we compute the relative distance assuming we start the method from origin
    
    """
    def optdist(self, x):
        return np.sum((x - self.x_optimal)**2)
    
    