import numpy as np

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