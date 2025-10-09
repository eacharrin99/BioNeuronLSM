
from Output_vectorised import Output_layer
from Stimulation import Stimulation
from Inputs_vectorised import Input_image
import os
import numpy as np
import matplotlib.pyplot as plt
import time
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor

"""
TO DO:
-Should the interneurons be in a separate network/layer, or is it fine to embed them in the neuronal network
Right now, the inhibitory neurons can also inhibit each other
- Should I vary taus (probably, yes, but only slightly)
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
        self.num_EI_ratio = 0.8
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
        self.tau_syn = np.random.rand(self.num_neurons, self.num_neurons) * 2 + 3 #3 * ms #seems way too fast #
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

    def define_inhib_excit_neurons(self):
        self.EI_neurons = (np.random.rand(self.num_neurons) < self.num_EI_ratio).astype(float)
        self.EI_neurons[self.EI_neurons == 0] = -1

    def connect_neurons(self, EC_radius, E_E_prob=0.3, E_I_prob=0.2, I_I_prob=0.1, I_E_prob=0.4):
        self.define_inhib_excit_neurons()
        I_I = I_I_prob
        I_E = I_E_prob
        E_E = E_E_prob
        E_I = E_I_prob
        
        pre = self.EI_neurons[:, np.newaxis]
        post = self.EI_neurons[np.newaxis:, ]  
        connection_probs_C = np.empty((self.num_neurons, self.num_neurons))
        connection_probs_C[(pre == 1) & (post == 1)] = E_E
        connection_probs_C[(pre == 1) & (post == -1)] = I_E
        connection_probs_C[(pre == -1) & (post == 1)] = E_I
        connection_probs_C[(pre == -1) & (post == -1)] = I_I
        np.fill_diagonal(connection_probs_C, 0)
                    
        mask = (np.random.rand(self.num_neurons, self.num_neurons) < connection_probs_C)
        #self.W_syn= mask * np.random.uniform(0, 0.4, size = mask.shape)
        W_syn = mask * self.EI_neurons
        g_syn = mask * self.EI_neurons
        W_syn[W_syn < 0] = np.random.random(W_syn[W_syn < 0].shape) * -0.2
        W_syn[W_syn > 0] = np.random.random(W_syn[W_syn > 0].shape) * 0.4
        g_syn[g_syn < 0] = np.random.random(g_syn[g_syn < 0].shape) * -3
        g_syn[g_syn > 0] = np.random.random(g_syn[g_syn > 0].shape) * 5
        self.W_syn = W_syn
        self.g_syn = g_syn
        np.fill_diagonal(self.W_syn, 0)
        np.fill_diagonal(self.g_syn, 0)
        self.calculate_distance()
        
    def calculate_distance(self):
        xs = np.array([xy[0] for xy in self.xys])
        ys = np.array([xy[1] for xy in self.xys])
        diff_xs = (np.tile(xs, (self.num_neurons, 1)) - xs.reshape(-1, 1))**2
        diff_ys = (np.tile(ys, (self.num_neurons, 1)) - ys.reshape(-1, 1))**2
        self.D = np.sqrt(diff_xs + diff_ys)
        self.EC = (self.D < self.EC_radius)
    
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
        self.gsyn += self.W_syn * APs #self.W_syn @ APs
        self.Isyn = np.sum(self.gsyn * (self.E_syn_e - self.V), axis = 1)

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

    def simulate_with_image(self, num_input_neurons = 100, gain = 2, stim_length = 1000, initial_delay = 5, 
                            delay_between_imgs = 0, release_time = 100):
        
        self.sim_length = stim_length + initial_delay + release_time
        images = self.get_MNIST_images(20)
        self.image_I = Input_image(self, images, [], num_input_neurons, prob_connection= 1,
                                   gain=gain, 
                                   stim_length=stim_length, initial_delay=initial_delay,
                                   delay_between_imgs=delay_between_imgs, release_time=release_time)
        while self.t < self.image_I.total_stim_time-10:
            self.image_I.inject_stim()
            I = self.image_I.I
            self.make_step(I)
            self.compute_states()
            self.image_I.update_input()
            self.output.update_output()
            self.output.get_output()
            self.t += self.dt
        plt.plot(self.image_I.image_idxs)

    def get_MNIST_images(self, num_images):
        #import ssl 
        #ssl._create_default_https_context = ssl._create_unverified_context
        training_data = datasets.MNIST(
            root="data",
            train = True,
            download =  False, 
            transform= ToTensor())
        imgs = [training_data[i][0].numpy().reshape(28, 28) for i in range(num_images)]
        return imgs
            


if __name__ == "__main__":
    a = time.time()
    C = Network(100, dt = 0.1, prob_connection = 0.1, EC_radius = 2)
    #C.simulate_with_electrode(intensity=220, stim_length = 1000, delay = 0)
    #gain = 0.10625
    C.simulate_with_image(num_input_neurons= 100, gain = 0.5, stim_length = 200, 
                       release_time = 100, delay_between_imgs = 200)
    b = time.time()
    print("######TIME######")
    print(b-a)
    v = np.array(C.v_trace)[:, 0:10]
    #g = np.array(C.g_trace)[:, 0:10]
    print(v.shape)
    plt.plot(np.arange(len(v)),v)
    plt.ylim(-85, -50)
    #plt.ylim(-100, 0)
    plt.show()
    #plt.plot(np.arange(len(g)), g)
    #plt.show()