import numpy as np
from network import Node
from matrix import Matrix

def _func2(input1, input2, lambdaOp, operation, toBroadcast):
    if (isinstance(input1, Node) and input1.value is None) or (isinstance(input2, Node) and input2.value is None):
        if not isinstance(input1, Node):
            if not isinstance(input1, Matrix):
                input1 = Matrix(input1)
            input1 = Node(input2.graph, input2.graph.counter, input1, None, [], set())
            input2.graph.addNode(input1)
        if not isinstance(input2, Node):
            if not isinstance(input2, Matrix):
                input2 = Matrix(input2)
            input2 = Node(input1.graph, input1.graph.counter, input2, None, [], set())
            input1.graph.addNode(input2)
        output = Node(input1.graph, input1.graph.counter, None, operation, [input1.num, input2.num], input1.paths | input2.paths)
        input1.graph.addNode(output)
        return output
    if not isinstance(input1, Node) and not isinstance(input2, Node):
        if not isinstance(input1, Matrix):
            input1 = Matrix(input1)
        if not isinstance(input2, Matrix):
            input2 = Matrix(input2)
        if toBroadcast and input1.array.shape != input2.array.shape:
            shape = np.broadcast_shapes(input1.array.shape, input2.array.shape)
            if input1.array.shape != shape:
                input1 = broadcast(input1, shape)
            if input2.array.shape != shape:
                input2 = broadcast(input2, shape)
        return Matrix(lambdaOp(input1.array, input2.array))
    else:
        if not isinstance(input1, Node):
            if not isinstance(input1, Matrix):
                input1 = Matrix(input1)
            input1 = Node(input2.graph, input2.graph.counter, input1, None, [], set())
            input2.graph.addNode(input1)
        if not isinstance(input2, Node):
            if not isinstance(input2, Matrix):
                input2 = Matrix(input2)
            input2 = Node(input1.graph, input1.graph.counter, input2, None, [], set())
            input1.graph.addNode(input2)
        if toBroadcast and input1.value.array.shape != input2.value.array.shape:
            shape = np.broadcast_shapes(input1.value.array.shape, input2.value.array.shape)
            shape = Node(input1.graph, input1.graph.counter, shape, None, [], set())
            input1.graph.addNode(shape)
            if input1.value.array.shape != shape.value:
                input1 = broadcast(input1, shape)
            if input2.value.array.shape != shape.value:
                input2 = broadcast(input2, shape)
        output = Node(input1.graph, input1.graph.counter, Matrix(lambdaOp(input1.value.array, input2.value.array)), operation, [input1.num, input2.num], input1.paths | input2.paths)
        input1.graph.addNode(output)
        return output

def _func1(input1, lambdaOp, operation, toBroadcast):
    if (isinstance(input1, Node) and input1.value is None):
        output = Node(input1.graph, input1.graph.counter, None, operation, [input1.num], input1.paths)
        input1.graph.addNode(output)
        return output
    if not isinstance(input1, Node):
        if not isinstance(input1, Matrix):
            input1 = Matrix(input1)
        return Matrix(lambdaOp(input1.array))
    else:
        output = Node(input1.graph, input1.graph.counter, Matrix(lambdaOp(input1.value.array)), operation, [input1.num], input1.paths)
        input1.graph.addNode(output)
        return output

def _grad2(dF, input1, input2, input1Func, input2Func, pos):
    if pos == 0:
        return Matrix(input1Func(dF.array, input1.array, input2.array))
    else:
        return Matrix(input2Func(dF.array, input1.array, input2.array))
    
def _grad1(dF, input1, input1Func, pos):
    if pos == 0:
        return Matrix(input1Func(dF.array, input1.array))

def broadcast(input1, shape):
    if not isinstance(input1, Node):
        return Matrix(np.broadcast_to(input1.array, shape=shape))
    else:
        output = Node(input1.graph, input1.graph.counter, Matrix(np.broadcast_to(input1.value.array, shape=shape.value)), broadcast, [input1.num, shape.num], input1.paths)
        input1.graph.addNode(output)
        return output

def broadcastGrad(dF, input1, shape, pos):
    if pos == 0:
        gradient = dF.array.copy()
        dShape, iShape = dF.array.shape, input1.array.shape
        for num, (d, i) in enumerate(zip(dShape, iShape)):
            if d > 1 and i == 1:
                gradient = np.sum(gradient, axis=num, keepdims=True)
        return Matrix(gradient)
    else:
        raise Exception("Broadcast gradient is not defined with respect to the shape")

broadcast.grad = broadcastGrad

def add(input1, input2):
    return _func2(input1, input2, lambda x, y: x + y, add, True)

def addGrad(dF, input1, input2, pos):
    return _grad2(dF, input1, input2, lambda dF, i1, i2: dF, lambda dF, i1, i2: dF, pos)

add.grad = addGrad

def sub(input1, input2):
    return _func2(input1, input2, lambda x, y: x - y, sub, True)

def subGrad(dF, input1, input2, pos):
    return _grad2(dF, input1, input2, lambda dF, i1, i2: dF, lambda dF, i1, i2: -dF, pos)

sub.grad = subGrad

def mul(input1, input2):
    return _func2(input1, input2, lambda x, y: x * y, mul, True)

def mulGrad(dF, input1, input2, pos):
    return _grad2(dF, input1, input2, lambda dF, i1, i2: dF * i2, lambda dF, i1, i2: dF * i1, pos)

mul.grad = mulGrad

def div(input1, input2):
    return _func2(input1, input2, lambda x, y: x / y, div, True)

def divGrad(dF, input1, input2, pos):
    return _grad2(dF, input1, input2, lambda dF, i1, i2: dF / i2, lambda dF, i1, i2: -dF * i1 / (i2 ** 2), pos)

div.grad = divGrad

def mmul(input1, input2):
    return _func2(input1, input2, lambda x, y: x @ y, mmul, False)

def mmulGrad(dF, input1, input2, pos):
    return _grad2(dF, input1, input2, lambda dF, i1, i2: dF @ input2.T, lambda dF, i1, i2: input1.T @ dF, pos)
    
mmul.grad = mmulGrad

def pow(input1, input2):
    return _func2(input1, input2, lambda x, y: x ** y, pow, True)

def powGrad(dF, input1, input2, pos):
    return _grad2(dF, input1, input2, lambda dF, i1, i2: dF * i2 * i1 ** (i2 - 1), lambda dF, i1, i2: dF * i1 ** i2 * np.log(i1), pos)

pow.grad = powGrad

def sum(input1):
    return _func1(input1, lambda x: np.sum(x), sum, False)

def sumGrad(dF, input1, pos):
    return _grad1(dF, input1, lambda dF, i1: np.ones_like(i1), pos)

sum.grad = sumGrad

def ReLU(input1):
    return _func1(input1, lambda x: np.where(x >= 0, x, 0), ReLU, False)

def ReLUGrad(dF, input1, pos):
    return _grad1(dF, input1, lambda dF, i1: dF * np.where(i1 >= 0, 1, 0), pos)

ReLU.grad = ReLUGrad