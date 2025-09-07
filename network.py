from matrix import Matrix
import copy
import numpy as np

class Node:
    def __init__(self, graph, num, value, operation, inputs, paths, optimizer = None, grad = 0):
        self.graph = graph
        self.num = num
        self.value = value
        self.operation = operation
        self.inputs = inputs
        self.paths = paths
        self.optimizer = optimizer
        self.grad = grad

    def __repr__(self):
        return f"<Node {self.num}:{"\n" if isinstance(self.value, Matrix) else " "}{self.value},{"\n" if isinstance(self.value, Matrix) else " "}{self.operation}, {self.inputs}, {self.paths}, {self.grad}>"
    
    def __deepcopy__(self, memo):
        return Node(self.graph, self.num, copy.deepcopy(self.value, memo), self.operation, copy.deepcopy(self.inputs, memo), copy.deepcopy(self.paths, memo))
    
    def __len__(self):
        return len(self.value)
    
    def size(self):
        return self.value.size()
    
    def __float__(self):
        return float(self.value)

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

class Graph:
    def __init__(self):
        self.nodes = []
        self.counter = 0

    def addNode(self, node):
        self.nodes.append(node)
        self.counter += 1

    def __repr__(self):
        final = ""
        for node in self.nodes:
            final += node.__repr__()
            final += "\n"
        return final

class Network:
    def __init__(self, *layers):
        self.layers = layers
        self.optimizer = None
        self.dissipation = None
        self.regularization = None
        self.loss = None
        self.graph = None
        self.training = False
        self.trainingVisualize = False
        self.regularizationParameters = []
        self.inputIndices = []
        self.visualizerParams = {"epoch": None, "numDataPoints": None, "inputs": [], "inputGrads": [], "outputs": [], "parameters": [], "parameterGrads": [], "dissipations": [], "regularizations": [], "losses": []}

    def __call__(self, input, visualizer=None):
        vis = True if callable(visualizer) else False
        visualInputs = [input.value] if vis or self.trainingVisualize else None
        visualParams = [] if vis or self.trainingVisualize else None
        for layer in self.layers:
            input = layer(input)
            if vis or self.trainingVisualize:
                visualInputs.append(input.value)
                params = layer.parameters
                tempParams = {}
                for name, value in params.items():
                    tempParams[name] = value.value
                visualParams.append(tempParams)
            if self.training:
                self.inputIndices.append(input.num)
        if vis:
            visualizer(visualInputs, visualParams)
        elif self.trainingVisualize:
            self.visualizerParams["inputs"].append(visualInputs)
            self.visualizerParams["parameters"].append(visualParams)
        return input
    
    def compile(self, optimizer, loss, dissipation=None, regularization=None):
        self.optimizer = optimizer if callable(optimizer) else None
        self.dissipation = dissipation if callable(dissipation) else None
        self.regularization = regularization if callable(regularization) else None
        self.loss = loss if callable(loss) else None

    def train(self, inData, outData, epochs=1, batchSize=1, visualizer=None, shuffle=True):
        if not callable(self.optimizer) or not callable(self.loss) or (not callable(self.dissipation) and not callable(self.regularization)):
            return
        self.training = True
        self.trainingVisualize = True if callable(visualizer) else False
        self.graph = Graph()
        for i, layer in enumerate(self.layers):
            params = layer.parameters
            for name in params:
                newNode = Node(self.graph, self.graph.counter, params[name], None, [], {self.graph.counter}, optimizer=self.optimizer())
                self.graph.addNode(newNode)
                params[name] = newNode
            self.regularizationParameters.append(params)
        input = Node(self.graph, self.graph.counter, None, None, [], {self.graph.counter})
        self.graph.addNode(input)
        self.inputIndices.append(input.num)
        output = Node(self.graph, self.graph.counter, None, None, [], set())
        self.graph.addNode(output)
        self.totalInitCount = self.graph.counter
        for epoch in range(epochs):
            numDataPoints = 0
            inputData, outputData = None, None
            if shuffle:
                combined = list(zip(inData, outData))
                np.random.shuffle(combined)
                inputData, outputData = map(list, zip(*combined))
            numBatches = (len(inputData) + batchSize - 1) // batchSize
            inputData = [inputData[a * batchSize:(a + 1) * batchSize] for a in range(numBatches)]
            outputData = [outputData[a * batchSize:(a + 1) * batchSize] for a in range(numBatches)]
            for x, y in zip(inputData, outputData):
                numDataPoints += 1
                inp = self.graph.nodes[-2]
                out = self.graph.nodes[-1]
                inp.value = Matrix(x)
                out.value = Matrix(y)
                predicted = self(inp)
                dissipation = None
                if callable(self.dissipation):
                    dissipation = self.dissipation(predicted, out)
                else:
                    dissipation = Node(self.graph, self.graph.counter, Matrix(0), None, [], set())
                    self.graph.addNode(dissipation)
                regularization = None
                if callable(self.regularization):
                    regularization = self.regularization(self.regularizationParameters)
                else:
                    regularization = Node(self.graph, self.graph.counter, Matrix(0), None, [], set())
                    self.graph.addNode(regularization)
                loss = self.loss(dissipation, regularization)
                finalInd = loss.num
                if self.trainingVisualize:
                    self.visualizerParams["outputs"].append(out.value)
                    self.visualizerParams["dissipations"].append(dissipation.value)
                    self.visualizerParams["regularizations"].append(regularization.value)
                    self.visualizerParams["losses"].append(loss.value)
                current = self.graph.nodes[finalInd]
                for a in range(0, self.totalInitCount - 1):
                    self.graph.nodes[a].grad = 0
                current.grad = Matrix(np.ones_like(current.value))
                self._gradient(finalInd)
                if self.trainingVisualize:
                    inputGrads = []
                    for ind in self.inputIndices:
                        inputGrads.append(self.graph.nodes[ind].grad)
                    parameterGrads = []
                    for layer in self.layers:
                        params = layer.parameters
                        tempGrads = {}
                        for name, value in params.items():
                            tempGrads[name] = value.grad
                        parameterGrads.append(tempGrads)
                    self.visualizerParams["inputGrads"].append(inputGrads)
                    self.visualizerParams["parameterGrads"].append(parameterGrads)
                    self.inputIndices = [input.num]
                for a in range(0, self.totalInitCount - 2):
                    current = self.graph.nodes[a]
                    current.value = current.optimizer(current.value, current.grad)
                self.graph.nodes = self.graph.nodes[:self.totalInitCount]
                self.graph.counter = self.totalInitCount
            if self.trainingVisualize:
                self.visualizerParams["epoch"] = epoch + 1
                self.visualizerParams["numDataPoints"] = numDataPoints
                visualizer(self.visualizerParams)
                self.visualizerParams = {"epoch": None, "inputs": [], "inputGrads": [], "outputs": [], "parameters": [], "parameterGrads": [], "dissipations": [], "regularizations": [], "losses": []}
        self.nodes = []
        for layer in self.layers:
            params = layer.parameters
            for name, value in params.items():
                params[name] = value.value
        self.trainingVisualize = False
        self.training = False

    def _gradient(self, index):
        current = self.graph.nodes[index]
        for i, ind in enumerate(current.inputs):
            node = self.graph.nodes[ind]
            if len(node.paths) > 0:
                inps = [self.graph.nodes[nd].value for nd in current.inputs]
                node.grad += current.operation.grad(current.grad, *inps, i)
                self._gradient(ind)