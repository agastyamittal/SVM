import numpy as np

class SVM:
    def __init__(self, learning_rate=0.001,lambda_parameter=0.01, n_iters=1000):
        self.lr = learning_rate
        self.lp = lambda_parameter
        self.n_iters = n_iters
        self.w = None
        self.b = None
    
    def fit(self, X, y):
        y_r = np.where(y<-0, -1, 1)
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0
        for _ in range(self.n_iters):
            for index, xi in enumerate(X):
                c = y_r[index] * (np.dot(xi, self.w) - self.b) >= 1
                if(c):
                    self.w -= self.lr * (2*self.lp*self.w)
                else:
                    self.w -= self.lr * (2* self.lp*self.w - np.dot(xi, y_r[index]))
                    self.b -= self.lr * y_r[index]
    
    def predict(self, X):
        linear_output = np.dot(X, self.w) - self.b
        return np.sign(linear_output)