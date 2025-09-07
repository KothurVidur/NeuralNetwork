import numpy as np
import functions as fs

def MSE():
    def inner(predicted, actual):
        final = (predicted - actual) ** 2
        return fs.sum(final) / final.size()
    return inner