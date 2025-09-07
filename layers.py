class Layer:
    def __init__(self):
        self.parameters = {}
        self.function = None

    def addParameters(self, params):
        for key in params:
            self.parameters[key] = params[key]
            
    def setFunction(self, func):
        self.function = func

    def __call__(self, input):
        return self.function(input, self.parameters)