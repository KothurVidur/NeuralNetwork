from matrix import Matrix
import numpy as np

def He(*shape):
    return Matrix(np.random.normal(0, scale=4/np.sum(shape), size=shape))

def Zero(*shape):
    return Matrix(np.zeros(shape=shape))