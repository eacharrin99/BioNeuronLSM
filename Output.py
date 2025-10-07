import numpy as np
import time
class Output_layer:
    def __init__(self, num_neurons, activation_type, network):
        self.network = network
        self.num_neurons = num_neurons
        self.activation = "ReLU"
        self.weights = np.random.rand(self.num_neurons, 
                                      self.network.num_neurons)
        self.bias = np.zeros(self.num_neurons)
        self.y = np.zeros(self.num_neurons)
        self.y_arr = []
        self.pred_probs =  np.zeros(self.num_neurons)
        self.output = 0
        self.pred_probs_arr = []
        self.output_arr = []

    def get_connections(self):
        for (xy, N) in self.network.items():
            weight = np.random.random()
            self.connections[xy] = weight

    def update_output(self): #update_prediction_binary
        self.y = np.dot(self.weights, self.network.X) + self.bias
        self.y_arr.append(self.y)
    
    def get_output(self):
        self.pred_probs = np.exp(self.y)/np.sum(np.exp(self.y))
        self.output = np.argmax(self.pred_probs)
        self.pred_probs_arr.append(self.pred_probs)
        self.output_arr.append(self.output)

        
