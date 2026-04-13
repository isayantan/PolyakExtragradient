'''
We check the performance of PolyakEG for interpolated models
'''

# Import libraries
import numpy as np
from tqdm import tqdm
from typing import Dict, List
import torch
import pickle

# Import models
import models2

print('Start running PolyakSEGLS for interpolated models')

### Set Hyperparameters
n_feature1, n_feature2, n_data = 10, 10, 100
problem = models2.InterpolatedGame(n_feature1 + n_feature2, n_data, 
                                   L_A = 1e8, mu_A = 1e6, L_B = 1e4,
                                   L_C = 1e2, mu_C = 1e-3)

condition_number = problem.max_smoothness/problem.mu
print('Condition number:', condition_number)

### Set the number of iterations
n_iteration = 50000
n_minibatch = 5
n_trial = 5

### Initial iterate
x_start = np.random.normal(0, 1, n_feature1 + n_feature2)

### Run Algorithms
PolyakSEGLS_error, SEGLS0_error, SEGLS1_error = [], [], []

# Initial error
init_error = np.sum((x_start - problem.x_optimal)**2)
        
total_count_grad = 5000000

# Run PolyakSEGLS
for _ in tqdm(range(n_trial)):
    
    ### Initialization
    x_update = x_start
    extra_lr = 1
    
    slack_A = 1/np.sqrt(2)
    slack_B = 0.3
    
    error = np.zeros(total_count_grad//100 + 1)
    error[0] = problem.optdist(x_update)/init_error
    
    count_grad = 0
    while count_grad < total_count_grad:
        # Sample minibatch
        index = np.random.choice(np.arange(n_data), n_minibatch, replace = False)
        
        ### Extrapolation step
        # gradient computation
        grad_prev = problem.grad(x_update, method = 'mini-batch', index = index)
        count_grad += 1
        if count_grad % 100 == 0 and count_grad//100 < error.size:
            error[count_grad//100] = problem.optdist(x_update)/init_error
        x_extra = x_update - extra_lr * grad_prev
        
        # gradient computation
        grad_extra = problem.grad(x_extra, method= 'mini-batch', index= index) 
        count_grad += 1
        if count_grad % 100 == 0 and count_grad//100 < error.size:
            error[count_grad//100] = problem.optdist(x_update)/init_error
        
        ### Backtracking line search
        while np.linalg.norm(grad_extra - grad_prev) > slack_A * np.linalg.norm(grad_prev):
            extra_lr = extra_lr * slack_B
            x_extra = x_update - extra_lr * grad_prev
            
            # gradient computation
            grad_extra = problem.grad(x_extra, method= 'mini-batch', index = index)
            count_grad += 1
            if count_grad % 100 == 0 and count_grad//100 < error.size:
                error[count_grad//100] = problem.optdist(x_update)/init_error
        
        ### Compute alpha
        alpha = (np.dot(grad_extra, x_update - x_extra)/(np.linalg.norm(grad_extra)**2))
        
        ### Update step
        x_update = x_update - alpha * grad_extra

        if count_grad % 100 == 0 and count_grad//100 < error.size:
            error[count_grad//100] = problem.optdist(x_update)/init_error
    
    # Store the list of error
    PolyakSEGLS_error.append(error)
    
    
# Run SEGLS0
for _ in tqdm(range(n_trial)):
    
    ### Initialization
    x_update = x_start
    
    slack_A = 1/np.sqrt(2)
    slack_B = 0.3
    
    error = np.zeros(total_count_grad//100 + 1)
    error[0] = problem.optdist(x_update)/init_error
    
    count_grad = 0
    while count_grad < total_count_grad:
        # Sample minibatch
        index = np.random.choice(np.arange(n_data), n_minibatch, replace = False)
        
        # reset the learning rate
        extra_lr = 1
        
        ### Extrapolation step
        # gradient computation
        grad_prev = problem.grad(x_update, method = 'mini-batch', index = index)
        count_grad += 1
        if count_grad % 100 == 0 and count_grad//100 < error.size:
            error[count_grad//100] = problem.optdist(x_update)/init_error
        x_extra = x_update - extra_lr * grad_prev
        
        # gradient computation
        grad_extra = problem.grad(x_extra, method= 'mini-batch', index= index) 
        count_grad += 1
        if count_grad % 100 == 0 and count_grad//100 < error.size:
            error[count_grad//100] = problem.optdist(x_update)/init_error
        
        ### Backtracking line search
        while np.linalg.norm(grad_extra - grad_prev) > slack_A * np.linalg.norm(grad_prev):
            extra_lr = extra_lr * slack_B
            x_extra = x_update - extra_lr * grad_prev
            
            # gradient computation
            grad_extra = problem.grad(x_extra, method= 'mini-batch', index = index)
            count_grad += 1
            if count_grad % 100 == 0 and count_grad//100 < error.size:
                error[count_grad//100] = problem.optdist(x_update)/init_error
        
        ### Compute alpha
        alpha = extra_lr
        
        ### Update step
        x_update = x_update - alpha * grad_extra

        if count_grad % 100 == 0 and count_grad//100 < error.size:
            error[count_grad//100] = problem.optdist(x_update)/init_error
    
    # Store the list of error
    SEGLS0_error.append(error)

# Run SEGLS1
for _ in tqdm(range(n_trial)):
    
    ### Initialization
    x_update = x_start
    extra_lr = 1
    
    slack_A = 1/np.sqrt(2)
    slack_B = 0.3
    
    error = np.zeros(total_count_grad//100 + 1)
    error[0] = problem.optdist(x_update)/init_error
    
    count_grad = 0
    while count_grad < total_count_grad:
        # Sample minibatch
        index = np.random.choice(np.arange(n_data), n_minibatch, replace = False)
        
        ### Extrapolation step
        # gradient computation
        grad_prev = problem.grad(x_update, method = 'mini-batch', index = index)
        count_grad += 1
        if count_grad % 100 == 0 and count_grad//100 < error.size:
            error[count_grad//100] = problem.optdist(x_update)/init_error
        x_extra = x_update - extra_lr * grad_prev
        
        # gradient computation
        grad_extra = problem.grad(x_extra, method= 'mini-batch', index= index) 
        count_grad += 1
        if count_grad % 100 == 0 and count_grad//100 < error.size:
            error[count_grad//100] = problem.optdist(x_update)/init_error
        
        ### Backtracking line search
        while np.linalg.norm(grad_extra - grad_prev) > slack_A * np.linalg.norm(grad_prev):
            extra_lr = extra_lr * slack_B
            x_extra = x_update - extra_lr * grad_prev
            
            # gradient computation
            grad_extra = problem.grad(x_extra, method= 'mini-batch', index = index)
            count_grad += 1
            if count_grad % 100 == 0 and count_grad//100 < error.size:
                error[count_grad//100] = problem.optdist(x_update)/init_error
        
        ### Compute alpha
        alpha = extra_lr
        
        ### Update step
        x_update = x_update - alpha * grad_extra

        if count_grad % 100 == 0 and count_grad//100 < error.size:
            error[count_grad//100] = problem.optdist(x_update)/init_error
    
    # Store the list of error
    SEGLS1_error.append(error)


with open('results/PolyakSEGLS_interpolation_v3.pkl', 'wb') as file: 
    # save the results as a dictionary
    results = {'PolyakSEGLS_error': PolyakSEGLS_error, 
               'SEGLS0_error': SEGLS0_error,
               'SEGLS1_error': SEGLS1_error,
               'condition_number': condition_number}
    pickle.dump(results, file)
