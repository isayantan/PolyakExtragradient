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
# Generate a random quadratic game problem
problem = models2.QuadGame(n_feature1 + n_feature2,
                         n_data,
                         L_A = 1e4, mu_A = 1e3,
                         L_B = 1e2, 
                         L_C = 1e1, mu_C = 1)

condition_number = problem.max_smoothness/problem.mu
print('Condition number:', condition_number)

### Initial iterate
x_start = np.random.normal(0, 1, n_feature1 + n_feature2)

### Run Algorithms
PolyakEGLS_error, EGLS_error = [], []


# Initial error
init_error = np.sum((x_start - problem.x_optimal)**2)

# total gradient computation        
total_count_grad = 10000

# Run PolyakEGLS
    
### Initialization
x_update = x_start
extra_lr = 1

slack_A = 1/np.sqrt(2)
slack_B = 0.3

error = np.zeros(total_count_grad//100 + 1)
error[0] = problem.optdist(x_update)/init_error

count_grad = 0
while count_grad < total_count_grad:
    ### Extrapolation step
    # gradient computation
    grad_prev = problem.grad(x_update)
    count_grad += 1
    if count_grad % 100 == 0 and count_grad//100 < error.size:
        error[count_grad//100] = problem.optdist(x_update)/init_error
    x_extra = x_update - extra_lr * grad_prev
    
    # gradient computation
    grad_extra = problem.grad(x_extra) 
    count_grad += 1
    if count_grad % 100 == 0 and count_grad//100 < error.size:
        error[count_grad//100] = problem.optdist(x_update)/init_error
    
    ### Backtracking line search
    while np.linalg.norm(grad_extra - grad_prev) > slack_A * np.linalg.norm(grad_prev):
        extra_lr = extra_lr * slack_B
        x_extra = x_update - extra_lr * grad_prev
        
        # gradient computation
        grad_extra = problem.grad(x_extra)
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
PolyakEGLS_error = error


# Run CEG
CEG_error = []

### Initialization
x_update = x_start
extra_lr = slack_A/problem.smoothness

slack_A = 1/np.sqrt(2)
slack_B = 0.3

error = np.zeros(total_count_grad//100 + 1)
error[0] = problem.optdist(x_update)/init_error

count_grad = 0
while count_grad < total_count_grad:
    extra_lr = slack_A/problem.smoothness
    ### Extrapolation step
    # gradient computation
    grad_prev = problem.grad(x_update)
    count_grad += 1
    if count_grad % 100 == 0 and count_grad//100 < error.size:
        error[count_grad//100] = problem.optdist(x_update)/init_error
    x_extra = x_update - extra_lr * grad_prev
    
    # gradient computation
    grad_extra = problem.grad(x_extra) 
    count_grad += 1
    if count_grad % 100 == 0 and count_grad//100 < error.size:
        error[count_grad//100] = problem.optdist(x_update)/init_error
    
    ### Backtracking line search
    while np.linalg.norm(grad_extra - grad_prev) > slack_A * np.linalg.norm(grad_prev):
        extra_lr = extra_lr * slack_B
        x_extra = x_update - extra_lr * grad_prev
        
        # gradient computation
        grad_extra = problem.grad(x_extra)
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
CEG_error = error



# Run ProjectionEG
ProjectionEG_error = []

### Initialization
x_update = x_start
extra_lr = 0.5

slack_A = 1/np.sqrt(2)
slack_B = 0.3

error = np.zeros(total_count_grad//100 + 1)
error[0] = problem.optdist(x_update)/init_error

count_grad = 0
while count_grad < total_count_grad:
    extra_lr = 0.5
    ### Extrapolation step
    # gradient computation
    grad_prev = problem.grad(x_update)
    count_grad += 1
    if count_grad % 100 == 0 and count_grad//100 < error.size:
        error[count_grad//100] = problem.optdist(x_update)/init_error
    x_extra = x_update - extra_lr * grad_prev
    
    # gradient computation
    grad_extra = problem.grad(x_extra) 
    count_grad += 1
    if count_grad % 100 == 0 and count_grad//100 < error.size:
        error[count_grad//100] = problem.optdist(x_update)/init_error
    
    backtracking = 1
    ### Backtracking line search
    while np.linalg.norm(grad_extra - grad_prev) > slack_A * np.linalg.norm(grad_prev):
        extra_lr = extra_lr ** backtracking
        backtracking += 1
        x_extra = x_update - extra_lr * grad_prev
        
        # gradient computation
        grad_extra = problem.grad(x_extra)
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
ProjectionEG_error = error



with open('results/SMP6PolyakEGLScomparison.pkl', 'wb') as file: 
    # save the results as a dictionary
    results = {'PolyakEGLS_error': PolyakEGLS_error,
               'CEG_error': CEG_error,
               'ProjectionEG_error': ProjectionEG_error,
               'condition_number': condition_number}
    pickle.dump(results, file)
