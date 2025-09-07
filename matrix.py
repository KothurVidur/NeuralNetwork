import numpy as np
import copy

class Matrix:
    def __init__(self, input):
        try:
            self.array = np.array(input, dtype=np.float64)
        except:
            raise Exception("The input could not be resolved to an array")
        if self.array.ndim > 2:
            raise Exception("The input could not be resolved to a matrix")
        else:
            while self.array.ndim < 2:
                self.array = np.array([self.array])

    def __repr__(self):
        return f"\n{self.array.__str__()}\n"
    
    def __len__(self):
        return len(self.array)
    
    def __iter__(self):
        if self.array.ndim > 0:
            self.iteration = 0
            return self
        else:
            raise Exception("Error: Iteration is not supported on a zero-dimensional object")

    def __next__(self):
        if self.iteration < len(self.array):
            self.iteration += 1
            return Matrix(self.array[self.iteration - 1])
        else:
            raise StopIteration
    
    def __getattr__(self, name):
        toRet = self.array.__getattribute__(name)
        if isinstance(toRet, np.ndarray):
            return Matrix(toRet)
        else:
            return toRet
        
    def __getitem__(self, key):
        toRet = self.array[key]
        if isinstance(toRet, np.ndarray):
            return Matrix(toRet)
        else:
            return toRet
        
    def __deepcopy__(self, memo):
        return Matrix(copy.deepcopy(self.array, memo))
    
    def __float__(self):
        return self.array.item()
    
    def mean(self):
        return np.mean(self.array)
    
    def size(self):
        return self.array.size
            
    def __neg__(self):
        return Matrix(-self.array)
    
    def __pos__(self):
        return Matrix(self.array)

    def __add__(self, value):
        import functions
        return functions.add(self, value)
    
    def __radd__(self, value):
        import functions
        return functions.add(value, self)
    
    def __iadd__(self, value):
        import functions
        self = functions.add(self, value)
        return self
    
    def __sub__(self, value):
        import functions
        return functions.sub(self, value)
    
    def __rsub__(self, value):
        import functions
        return functions.sub(value, self)
    
    def __isub__(self, value):
        import functions
        self = functions.sub(self, value)
        return self
    
    def __mul__(self, value):
        import functions
        return functions.mul(self, value)
    
    def __rmul__(self, value):
        import functions
        return functions.mul(value, self)
    
    def __imul__(self, value):
        import functions
        self = functions.mul(self, value)
        return self
    
    def __truediv__(self, value):
        import functions
        return functions.div(self, value)
    
    def __rtruediv__(self, value):
        import functions
        return functions.div(value, self)
    
    def __itruediv__(self, value):
        import functions
        self = functions.div(self, value)
        return self

    def __matmul__(self, value):
        import functions
        return functions.mmul(self, value)
    
    def __rmatmul__(self, value):
        import functions
        return functions.mmul(value, self)
    
    def __imatmul__(self, value):
        import functions
        self = functions.mmul(self, value)
        return self
    
    def __pow__(self, value):
        import functions
        return functions.pow(self, value)
    
    def __rpow__(self, value):
        import functions
        return functions.pow(value, self)
    
    def __ipow__(self, value):
        import functions
        self = functions.pow(self, value)
        return self