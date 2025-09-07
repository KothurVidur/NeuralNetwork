from matrix import Matrix
import numpy as np

def SGD(lr):
    def inner():
        def deep(initial, gradient):
            return initial - lr * gradient
        return deep
    return inner

def SGDMomentum(lr, vc):
    def inner():
        momentum = 0
        def deep(initial, gradient):
            nonlocal momentum
            momentum = vc * momentum + (1 - vc) * gradient
            return initial - lr * momentum
        return deep
    return inner

def Adam(lr, vc, dc):
    def inner():
        firstMoment = 0
        secondMoment = 0
        time = 0
        def func(initial, gradient):
            nonlocal firstMoment, secondMoment, time
            firstMoment = vc * firstMoment + (1 - vc) * gradient
            secondMoment = dc * secondMoment + (1 - dc) * (gradient ** 2)
            time += 1
            final = initial - lr * ((firstMoment / (1 - vc ** time)) / (Matrix(np.sqrt(secondMoment / (1 - dc ** time)) + 1e-8)))
            return final
        return func
    return inner