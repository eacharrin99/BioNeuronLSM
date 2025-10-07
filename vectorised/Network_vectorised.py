
from Output_vectorised import Output_layer
from Stimulation import Stimulation
import os
import numpy as np
import matplotlib.pyplot as plt
import time
#from torch.utils.data import Dataset, DataLoader
#from torchvision import datasets
#from torchvision.transforms import ToTensor

"""
TO DO:

- Create INPUT and READOUT layers
"""
class Network:
    def __init__(self, num_neurons = 100, dt = 0.1 , prob_connection = 0.1, EC_radius = 1,
                num_output_neurons = 3,):
        self.num_neurons = num_neurons
        self.prob_connection = prob_connection
        self.EC_radius = EC_radius # ephaptic coupling radius
        self.dt = 0.1 #ms 
        self.network_dict = {} 
        self.connections = np.zeros((num_neurons, num_neurons))
        self.xys = []
        self.D = np.zeros((self.num_neurons, self.num_neurons)) #neuronal distance
        self.create_neurons()
        self.connect_neurons(EC_radius = EC_radius)
        self.sim_length = 500 # * ms
        self.t = 0 # * ms
        self.tau_out = 30 # * ms

        """Defining the neuron variables"""
        self.vTh = -55.0# * mV
        self.v_reset = -70# * mV
        self.tau_m = 20.0# * ms
        self.gL = 10.0# * nS
        self.EL = -70.0# * mV
        self.E_syn_e = 0 # * mV
        self.E_syn_i = -70# * mV
        self.gsyn = np.ones(self.num_neurons) * 5 #np.random.rand(self.num_neurons) + 4.5 # * nS #this could vary by synapse
        self.Isyn = np.zeros(self.num_neurons)
        self.tau_syn = 3# * ms
        self.dt = dt# * ms
        self.V = np.random.rand(self.num_neurons)*-20 - 55
        self.APs = np.zeros(self.num_neurons)
        self.X = np.zeros(self.num_neurons)
        
        self.I = np.zeros(self.num_neurons)
        self.output = Output_layer(num_neurons=num_output_neurons,
                                activation_type="", network = self)

        """Defining the plotting variables"""
        self.v_trace = []
        self.g_trace = []

    #SETTING UP THE NETWORK:
    def create_neurons(self, random_connection_prob = False):
        for i in range(self.num_neurons):
            key_in_dict = False
            while key_in_dict == False:
                x = np.random.random()*self.num_neurons//2
                y = np.random.random()*self.num_neurons//2
                self.xys.append((x,y)) #maybe better to separate xs and ys
                key_in_dict = True

    def connect_neurons(self, EC_radius):
        mask = (np.random.rand(self.num_neurons, self.num_neurons) < self.prob_connection)
        self.W_syn = mask * np.ones(mask.shape)#np.random.uniform(0, 2, size = mask.shape)
        np.fill_diagonal(self.W_syn, 0)
        self.calculate_distance()
        
    def calculate_distance(self):
        xs = np.array([xy[0] for xy in self.xys])
        ys = np.array([xy[1] for xy in self.xys])
        diff_xs = (np.tile(xs, (self.num_neurons, 1)) - xs.reshape(-1, 1))**2
        diff_ys = (np.tile(ys, (self.num_neurons, 1)) - ys.reshape(-1, 1))**2
        self.D = np.sqrt(diff_xs + diff_ys)
        self.EC = (self.D < self.EC_radius)
        #print(self.EC)
    
    #SIMULATION FUNCTIONS:
    def update_V(self, I):
        dv = -(self.V - self.EL) + (I + self.Isyn)/self.gL 
        self.V += (dv/self.tau_m) * self.dt

    def reset_V(self):
        self.N_fired = np.where(self.V > self.vTh)
        self.V[self.N_fired] = self.v_reset
    
    def compute_synaptic_input(self):
        self.gsyn = self.gsyn * np.exp(-self.dt/self.tau_syn)
        APs = np.zeros(self.num_neurons)
        APs[self.N_fired] = 1
        #syn_w = self.W_syn * np.tile(APs, (self.num_neurons, 1))
        self.gsyn += self.W_syn @ APs
        #self.gsyn += np.sum(syn_w, axis = 1)
        self.Isyn = self.gsyn * (self.E_syn_e - self.V)
        #print(self.Isyn, self.count)

    def compute_states(self):
        self.X = self.X * np.exp(-self.dt/self.tau_out)
        self.X[self.N_fired] += 1

    def make_step(self, I):
        self.v_trace.append(self.V.astype(float))
        self.g_trace.append(self.gsyn)
        self.update_V(I) 
        self.reset_V() 
        self.compute_synaptic_input() 
    
    def simulate_with_electrode(self, intensity = 200, stim_length = 100, delay = 50, release_time = 0, 
                             input_type = "step", random_I = True, random_delay = False):
        self.sim_length = stim_length + delay + release_time - 2
        self.sim_I = [Stimulation(intensity = intensity, 
                                  length = stim_length, delay = delay, release_time = release_time, 
                                  dt = self.dt) for i in range(self.num_neurons)]
        for i in range(self.num_neurons):
            self.V[i] = -80 + 5*i
        self.count = 0
        while self.t < self.sim_length:
            self.count += 1
            I = [self.sim_I[i].I_t for i in range(self.num_neurons)]
            self.make_step(I)
            [self.sim_I[i].update_I(self.t) for i in range(self.num_neurons)]
            self.compute_states()
            self.output.update_output()
            self.output.get_output()
            self.t += self.dt
            


if __name__ == "__main__":
    a = time.time()
    C = Network(5, dt = 0.1, prob_connection = 1, EC_radius = 2)
    C.simulate_with_electrode(intensity=220, stim_length = 1000, delay = 0)
    b = time.time()
    print("######TIME######")
    print(b-a)
    v = np.array(C.v_trace)
    g = np.array(C.g_trace)
    plt.plot(np.arange(len(v)),v)
    plt.ylim(-85, -50)
    #plt.ylim(-100, 0)
    plt.show()
    plt.plot(np.arange(len(g)), g)
    plt.show()