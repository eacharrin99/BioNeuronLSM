from Neurons import NeuronLIF
from Output import Output_layer
from Stimulation import Stimulation
from Inputs import Input_image
import os
import numpy as np
import matplotlib.pyplot as plt
import time
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor
#import ssl 
#ssl._create_default_https_context = ssl._create_unverified_context

"""
TO DO:

- Create INPUT and READOUT layers
"""
class Network:
    def __init__(self, num_neurons = 100, dt = 0.1 , prob_connection = 0.1, EC_radius = 1,
                num_output_neurons = 3,):
        self.num_neurons = num_neurons
        self.prob_connections = prob_connection
        self.EC_radius = EC_radius
        self.dt = dt #ms 
        self.network_dict = {} #{either a random [x,y] or just x: neuron()
        self.create_neurons()
        self.connect_neurons(EC_radius = EC_radius)
        self.sim_length = 500
        self.t = 0
        self.tau_out = 30 #ms
        #filtered spike trace:
        self.X = np.zeros(num_neurons)
        self.output = Output_layer(num_neurons=num_output_neurons, activation_type="", network = self)

    def create_neurons(self, random_connection_prob = False):
        for i in range(self.num_neurons):
            key_in_dict = False
            while key_in_dict == False:
                x = np.random.random()*self.num_neurons//2
                y = np.random.random()*self.num_neurons//2
                if (x,y) not in self.network_dict.keys():
                    prob = np.random.random() if random_connection_prob else self.prob_connections
                    self.network_dict[(x, y)] = NeuronLIF(t= 0, dt = self.dt, connection_prob=prob)
                    key_in_dict = True

    def connect_neurons(self, EC_radius):
        idx = list(self.network_dict.keys())
        for neuron_i in idx:
            connections = {}
            ephaptic_coupling = {}
            for neuron_j in idx:
                prob = self.network_dict[neuron_i].connection_prob
                if (neuron_i != neuron_j) & (np.random.random() < prob):
                    connections[neuron_j] = {"neuron": self.network_dict[neuron_j],
                                             "w": np.random.random() * 0.4} #could we allow for inhibition? (negative)
                ephaptic_coupling[neuron_j] = self.in_ephaptic_radius(neuron_i, neuron_j, EC_radius)
            self.network_dict[neuron_i].connections = connections
            self.network_dict[neuron_i].ephaptic_coupling = ephaptic_coupling
        
    def in_ephaptic_radius(self, xy1, xy2, radius = 1):
        diff_xs = (xy1[0] - xy2[0])**2
        diff_ys = (xy1[1] - xy2[1])**2
        distance = np.sqrt(diff_xs + diff_ys)
        return int(distance <= radius)
    
    def compute_states(self):
        for i, (xy, N) in enumerate(self.network_dict.items()):
            self.X[i] = self.X[i] * np.exp(-self.dt/self.tau_out) + int(N.fired)
            N.states.append(self.X[i])
                    

    def simulate_with_electrode(self, intensity = 250, stim_length = 1000, delay = 10, release_time = 100, 
                             input_type = "step", random_I = True, random_delay = False):
        Vs = [-80 + 5*i for i in range(self.num_neurons)]
        self.sim_length = stim_length + delay + release_time -10
        for i, (xy, N) in enumerate(self.network_dict.items()):
            N.v = Vs[i]
            I = intensity* np.random.random() if random_I else intensity
            N.sim_I = Stimulation(I, stim_length, delay, release_time, self.dt, input_type, random_delay)
        count = 0
        while self.t < self.sim_length:
            count += 1 
            Vs = []
            gs = []
            for (xy, N) in self.network_dict.items():
                N.make_step(N.sim_I.I_t)
                N.sim_I.update_I(self.t)
                Vs.append(float(N.v))
                gs.append(float(N.hi))
            #print(gs, count, N.sim_I.I_t)
            #time.sleep(0.2)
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
        print(self.image_I.image_times)
        while self.t < self.image_I.total_stim_time-10:
            self.image_I.inject_stim()
            I = self.image_I.I
            for i, (xy,N) in enumerate(self.network_dict.items()):
                N.make_step(I[i])
            self.compute_states()
            self.image_I.update_input()
            self.output.update_output()
            self.output.get_output()
            self.t += self.dt
        plt.plot(self.image_I.image_idxs)
        print(np.mean(np.array(self.image_I.rates), axis = 1))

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
        

    """PLOT FUNCTIONS"""
    def show_network(self, show_EC = False):
        idx = np.array(list(self.network_dict.keys()), int)
        fig, ax = plt.subplots(1, 2,)
        ax[0].scatter(idx[:, 0], idx[:, 1])
        ax[1].scatter(idx[:, 0], idx[:, 1])
        connections_pre, connections_post, w_strengths, couples_pre, couples_post = self.draw_connections()
        for i in range(len(connections_pre)):
            xs = [connections_pre[i][0], connections_post[i][0]]
            ys = [connections_pre[i][1], connections_post[i][1]]
            ax[0].plot(xs, ys, linewidth = w_strengths[i] * 2)
        for j in range(len(couples_pre)):
            xs_EC = [couples_pre[j][0], couples_post[j][0]]
            ys_EC = [couples_pre[j][1], couples_post[j][1]]
            ax[1].plot(xs_EC, ys_EC)
        if show_EC == False:
            ax[1].remove()
        #ax[1].set_visible(show_EC)
        plt.show()
    
    def draw_connections(self):
        connections_pre = []
        connections_post = []
        couple_pre = []
        couple_post = []
        w_strengths = []
        count = 0
        for N in self.network_dict:
            neuron = self.network_dict[N]
            for j in neuron.connections.keys():
                count += 1
                connections_pre.append(N)
                connections_post.append(j)
                w_strengths.append(neuron.connections[j]["w"])
            
            for ec in neuron.ephaptic_coupling.keys():
                if neuron.ephaptic_coupling[ec] == 1:
                    couple_pre.append(N)
                    couple_post.append(ec)
        return connections_pre, connections_post, w_strengths, couple_pre, couple_post

    def plot_activity(self):
        fig, ax = plt.subplots(1, 2, figsize = (15, 7))
        for i, (xy, N) in enumerate(self.network_dict.items()):
            if i < 10:
                v_trace = N.v_trace
                gsyn_trace = N.gsyn_trace
                ts = np.arange(len(v_trace))
                ax[0].plot(ts, v_trace)
                ax[0].set_ylim(-85, -50)
                ax[1].plot(ts, gsyn_trace)
    
    def plot_N_states(self):
        fig, ax = plt.subplots(1, 2, figsize = (15, 7))
        for i, (xy, N) in enumerate(self.network_dict.items()):
            if i < 10:
                spikes = N.spike_ts
                ax[0].scatter(spikes,np.ones(len(spikes)) * i + 1)
                ax[0].set_ylim(-1, self.num_neurons + 1)
                ts = np.arange(len(N.states))
                ax[1].plot(ts, N.states)
            #ax[1].remove()

    def plot_outputs(self):
        fig, ax = plt.subplots(1, 3, figsize = (15, 7))
        ts = np.arange(0, self.sim_length, 0.1)
        ax[0].plot(ts, self.output.y_arr, label = ["neuron1", "neuron2", "neuron3"])
        ax[0].legend(loc = "upper left")
        ax[1].plot(ts, self.output.pred_probs_arr, label = ["neuron1", "neuron2", "neuron3"])
        ax[1].legend(loc = "upper left")
        ax[2].plot(ts, np.array(self.output.output_arr)+1)
        ax[2].set_yticks([1, 2, 3], ["Class 1", "Class 2", "Class 3"])

if __name__ == "__main__":
    a = time.time()
    C = Network(100, dt = 0.1, prob_connection = 0.1, EC_radius = 2)
    C.get_MNIST_images(25)
   # C.simulate_with_electrode(220, 1000, delay = 0, release_time=0, random_I=False, )
   # b = time.time()
   # print("######TIME######")
   # print(b-a)
   # C.plot_activity()
   # plt.show()

    ##C.show_network(show_EC=True)
    #a = time.time()
    C.simulate_with_image(num_input_neurons= 784, gain = 0.10625, stim_length = 200, 
                          release_time = 100, delay_between_imgs = 200)
    b = time.time()
    print(b-a)
    C.plot_activity()
    C.plot_N_states()
    plt.show()
    #C.plot_N_states()
    #C.plot_outputs()
    plt.show()