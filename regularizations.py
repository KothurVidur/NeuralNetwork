import functions as fs

def L2():
    def inner(p):
        total = 0
        for layer in p:
            for param, value in layer.items():
                total += fs.sum(value ** 2)
        return total
    return inner