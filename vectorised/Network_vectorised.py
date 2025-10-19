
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

PRIORITY:
- IMPROVE COMPUTATIONAL TIME:
1) chnge the way the electrode inputs updates --> need numpy array, not iterating through each neuron
-Should the interneurons be in a separate network/layer, or is it fine to embed them in the neuronal network
Right now, the inhibitory neurons can also inhibit each other
- Should I vary taus (probably, yes, but only slightly) #No for efficiency --> can just simulate a population
of the same neuron type


"""
class Network:
    def __init__(self, num_neurons = 100, dt = 0.1 , prob_connection = 0.1, EC_radius = 1,
                num_input_neurons = 784, num_output_neurons = 10, determined_grid = True, 
                EI_ratio = 0.8, EI_connection_probs = True,
                connection_dependent_on_distance = False):
        self.num_neurons = num_neurons
        self.num_input_neurons = num_input_neurons
        self.prob_connection = prob_connection
        self.EC_radius = EC_radius # ephaptic coupling radius
        self.network_dict = {} 
        self.connections = np.zeros((num_neurons, num_neurons))
        self.num_EI_ratio = EI_ratio
        self.lmbda = 2 #regulates connection probability
        self.x, self.y, self.z = [], [], []
        self.D = np.zeros((self.num_neurons, self.num_neurons)) #neuronal distance
        self.create_neurons_cube(determined_grid)
        self.connect_neurons(EC_radius = EC_radius, 
                             EI_connection_probs= EI_connection_probs,
                             connection_dependent_on_distance = connection_dependent_on_distance)
        self.dt = dt# * ms
        self.sim_length = 500 # * ms
        self.t = 0 # * ms
        self.tau_out = 30 # * ms

        """Defining the neuron constants"""
        self.vTh = -55.0# * mV
        self.v_reset = -70# * mV
        self.tau_m = 20.0# * ms
        self.gL = 10.0# * nS
        self.EL = -70.0# * mV
        self.E_syn_e = 0 # * mV
        self.E_syn_i = -70# * mV

        """ Defining neuron variables """ 
        self.V0 = np.random.rand(self.num_neurons)*-20 - 60
        self.V = self.V0
        self.APs = np.zeros(self.num_neurons)
        self.X = np.zeros(self.num_neurons)
        self.I = np.zeros(self.num_neurons)
        self.Isyn = np.zeros(self.num_neurons)
        self.tau_syn = 5.0#np.random.rand(self.num_neurons, self.num_neurons) * 2 + 3 #3 * ms #seems way too fast #
        self.synaptic_decay = np.exp(-self.dt/self.tau_syn)
        #self.gsyn0 = np.random.rand(self.num_neurons) #np.ones(self.num_neurons) * 5# * nS #this could vary by synapse
        #self.gsyn = self.gsyn0
        self.output = Output_layer(num_neurons=num_output_neurons,
                                activation_type="", network = self)

        """Defining the plotting variables"""
        self.v_trace = []
        self.g_trace = []
        self.states = []
        self.n_spikes = np.zeros(self.num_neurons)
        self.n_silent_neurons = 0
        self.Hz = 0

    #SETTING UP THE NETWORK:
    def create_neurons_square(self, determined_grid = True):
        if determined_grid == False:
            for i in range(self.num_neurons):
                key_in_dict = False
                while key_in_dict == False:
                    self.x.append(np.random.random()*self.num_neurons//2)
                    self.y.append(np.random.random()*self.num_neurons//2)
                    key_in_dict = True
        else:
            grid_side_len = np.ceil(np.sqrt(self.num_neurons))
            xs = np.arange(0, grid_side_len)
            ys = np.arange(0, grid_side_len)
            for x in xs:
                for y in ys:
                    self.x.append(x)
                    self.y.append(y)

    def create_neurons_cube(self, determined_grid = True):
        if determined_grid == False:
            for i in range(self.num_neurons):
                key_in_dict = False
                while key_in_dict == False:
                    self.x.append(np.random.random()*self.num_neurons//2)
                    self.y.append(np.random.random()*self.num_neurons//2)
                    self.z.append(np.random.random()*self.num_neurons//2)
                    key_in_dict = True
        else:
            grid_side_len = np.ceil(np.cbrt(self.num_neurons))
            xs = np.arange(0, grid_side_len)
            ys = np.arange(0, grid_side_len)
            zs = np.arange(0, grid_side_len)
            for x in xs:
                for y in ys:
                    for z in zs:
                        self.x.append(x)
                        self.y.append(y)
                        self.z.append(z)


    def define_inhib_excit_neurons(self):
        self.EI_neurons = (np.random.rand(self.num_neurons) < self.num_EI_ratio).astype(float)
        self.EI_neurons[self.EI_neurons == 0] = -1

    def connect_neurons(self, EC_radius, E_E_prob=0.3, E_I_prob=0.2, I_I_prob=0.1, I_E_prob=0.4, 
                        EI_connection_probs = False, connection_dependent_on_distance = False):
        self.calculate_distance()
        self.define_inhib_excit_neurons()
        I_I = I_I_prob
        I_E = I_E_prob
        E_E = E_E_prob
        E_I = E_I_prob
        
        pre = self.EI_neurons[:, np.newaxis]
        post = self.EI_neurons[np.newaxis:, ]  

        if EI_connection_probs:
            connection_probs_C = np.empty((self.num_neurons, self.num_neurons))
            connection_probs_C[(pre == 1) & (post == 1)] = E_E
            connection_probs_C[(pre == 1) & (post == -1)] = I_E
            connection_probs_C[(pre == -1) & (post == 1)] = E_I
            connection_probs_C[(pre == -1) & (post == -1)] = I_I
            np.fill_diagonal(connection_probs_C, 0)
        
        else:
            connection_probs_C = np.ones((self.num_neurons, self.num_neurons)) * self.prob_connection
            np.fill_diagonal(connection_probs_C, 0)

        if connection_dependent_on_distance:
            connection_probs_C = connection_probs_C * np.exp(-(self.D/self.lmbda)**2)          
        mask = (np.random.rand(self.num_neurons, self.num_neurons) < connection_probs_C)
        #self.Wsyn= mask * np.random.uniform(0, 0.4, size = mask.shape)
        Wsyn = mask * self.EI_neurons
        Wsyn[Wsyn < 0] = np.random.random(Wsyn[Wsyn < 0].shape) * -0.2
        Wsyn[Wsyn > 0] = np.random.random(Wsyn[Wsyn > 0].shape) * 0.4
        #gsyn = mask * self.EI_neurons
        #gsyn[gsyn < 0] = np.random.random(gsyn[gsyn < 0].shape) * -5
        #gsyn[gsyn > 0] = np.random.random(gsyn[gsyn > 0].shape) * 3
        gsyn = np.zeros((self.num_neurons, self.num_neurons))
        self.Wsyn = Wsyn
        self.gsyn0 = gsyn
        np.fill_diagonal(self.Wsyn, 0)
        np.fill_diagonal(self.gsyn0, 0)
        self.gsyn = self.gsyn0.copy()

        
    def calculate_distance(self):
        xs = np.array(self.x)
        ys = np.array(self.y)
        diff_xs = (np.tile(xs, (self.num_neurons, 1)) - xs.reshape(1, -1))**2
        diff_ys = (np.tile(ys, (self.num_neurons, 1)) - ys.reshape(1, -1))**2
        diffs = diff_xs + diff_ys

        grid_cube = (self.z)
        if grid_cube:
            zs = np.array(self.z)
            diffs += (np.tile(zs, (self.num_neurons, 1)) - zs.reshape(1, -1))**2

        self.D = np.sqrt(diffs)
        self.EC = (self.D < self.EC_radius)
    
    #SIMULATION FUNCTIONS:
    def update_V(self, I):
        dv = -(self.V - self.EL) + (I + self.Isyn)/self.gL 
        self.V += (dv/self.tau_m) * self.dt

    def reset_V(self):
        self.N_fired = np.where(self.V > self.vTh)
        self.V[self.N_fired] = self.v_reset
        self.n_spikes[self.N_fired] += 1
        if self.N_fired[0].size > 0:
            #print(self.N_fired[0].size)
            pass
    
    def compute_synaptic_input(self):
        #Need to improve the efficieny around here
        self.gsyn *= self.synaptic_decay
        #APs = np.zeros(self.num_neurons)
        #APs[self.N_fired] = 1
        if len(self.N_fired[0]) > 0:
            self.gsyn[:, self.N_fired] += self.Wsyn[:, self.N_fired]
        self.Isyn = np.sum(self.gsyn * (self.E_syn_e - self.V)[:,np.newaxis], axis = 1)

    def compute_states(self):
        self.X = self.X * np.exp(-self.dt/self.tau_out)
        self.X[self.N_fired] += 1
        self.states.append(self.X)

    def reset_network(self):
        self.V = self.V0
        self.gsyn = self.gsyn0
        self.t = 0
        self.n_spikes = np.zeros(self.num_neurons)

    def make_step(self, I, save_traces = True):
        if save_traces:
            self.v_trace.append(self.V.astype(float))
            self.g_trace.append(self.gsyn)
        self.update_V(I) 
        self.reset_V() 
        self.compute_synaptic_input() 
    
    def simulate_with_electrode(self, intensity = 200, stim_length = 100, delay = 50, release_time = 0, 
                             input_type = "step", random_I = True, random_delay = False, 
                             save_traces = False):
        self.sim_length = stim_length + delay + release_time - 2
        self.sim_I = [Stimulation(intensity = intensity, 
                                  length = stim_length, delay = delay, release_time = release_time, 
                                  dt = self.dt) for i in range(self.num_neurons)]
        self.count = 0
        print("STARTING")
        old_time = time.time()
        while self.t < self.sim_length:
            I = [self.sim_I[i].I_t for i in range(self.num_neurons)]
            self.make_step(I, save_traces)
            [self.sim_I[i].update_I(self.t) for i in range(self.num_neurons)]
            self.compute_states()
            self.output.update_output()
            self.output.get_output()
            self.t += self.dt
            if self.count % 1000 == 0:
                print(f"Biological time: {"{:.2f}".format(self.t/1000)} seconds")
                print(self.n_silent_neurons)
            self.count += 1
        self.n_silent_neurons = np.sum((self.n_spikes == 0))
        self.Hz = self.n_spikes/(stim_length/1000)
        new_time = time.time()
        print(f"Compute time: {new_time - old_time}")
        old_time = new_time

    def simulate_with_image(self, num_input_neurons = 100, num_images = 10, gain = 2, stim_length = 1000, initial_delay = 5, 
                            input_prob_connection = 0.5, delay_between_imgs = 0, release_time = 100, add_random_image = False,
                            save_traces = False):
        print("STARTING")
        self.sim_length = stim_length + initial_delay + release_time
        images = self.get_MNIST_images(num_images)
        image_times = []
        self.image_I = Input_image(self, images, [] , num_input_neurons, input_prob_connection,
                                   add_random_image, gain, stim_length, initial_delay,
                                   delay_between_imgs, release_time)
        self.count = 1
        a = time.time()
        old_time = time.time()
        while self.t < self.image_I.total_stim_time - num_images:
            self.image_I.inject_stim()
            I = self.image_I.I
            self.make_step(I, save_traces)
            self.compute_states()
            self.image_I.update_input()
            self.output.update_output()
            self.output.get_output()
            self.t += self.dt
            self.n_silent_neurons = np.sum((self.n_spikes == 0))
            if self.count % 200 == 0:
                print(f"Biological time: {"{:.2f}".format(self.t/1000)} seconds")
                new_time = time.time()
                print(f"Computational time (100 steps): {new_time - old_time}")
                print(f"Number of Silent Neurons: {self.n_silent_neurons}")
                old_time = new_time
            self.count += 1
        b = time.time()
        print(f"Total Computational time: {b-a}")
        self.n_silent_neurons = np.sum((self.n_spikes == 0))
        self.Hz = self.n_spikes/((self.image_I.total_stim_time - release_time - initial_delay)/1000)
        plt.plot(self.image_I.image_idxs)
        plt.show()

    def train_output_layer(self, stim_length = 100):
        state_traces = []
        labels = []
        nb_classes = 10
        step_count = 0 
        #get all the possible outputs of the network
        training_data = datasets.MNIST(
            root="data",
            train = True,
            download =  False, 
            transform= ToTensor())
        
        test_data = datasets.MNIST(
            root="data",
            train = False,
            download =  False, 
            transform= ToTensor())

        
        train_dataloader = DataLoader(training_data, batch_size=1, shuffle=True)
        test_dataloader = DataLoader(test_data, batch_size=1, shuffle=False)
        print("STARTING")
        old_time = time.time()
        print(self.output.weights.shape)
        for X, Y in train_dataloader:
            self.show_image(X, self.gain, stim_length)
            state_traces.append(np.mean(np.array(self.states[-10:]), axis = 0))
            labels.append(int(Y))
            self.reset_network()
            if step_count % 100 == 0:
                new_time = time.time()
                print(f"STEP: {step_count}, compute time: {new_time - old_time}")
                old_time = new_time
            step_count += 1
            if step_count >= 1000:
                break

        X = np.array(state_traces)
        #X = X.reshape(X.shape[1], X.shape[0])
        print(X.shape)
        labels = np.array(labels).reshape(-1)
        one_hot_labels = np.eye(nb_classes)[labels]
        #Calculate weights (Ridge Regression):
        RR1 = np.linalg.inv(np.dot(X.T, X) + self.output.lmbda*np.identity(X.shape[1]))
        RR2 = X.T.dot(one_hot_labels)
        Wout = RR1.dot(RR2)
        print(Wout)
        print(Wout.shape)
        print(Wout[np.where(Wout > 0)])
        self.output.weights = Wout.reshape(Wout.shape[1], Wout.shape[0])
        print(self.output.weights.shape)

        actual_Y = []
        Y_pred = []
        test_step_count = 0
        for X, Y in test_dataloader:
            self.show_image(X, self.gain, stim_length, inference_mode=True)
            actual_Y.append(int(Y))
            Y_pred.append(self.output.output)
            print(self.output.output)
            test_step_count += 1 
            if step_count >= 100:
                break

        print(f"Accuracy = {np.sum((np.array(actual_Y) == np.array(Y_pred)))/len(Y_pred)}")





    def show_image(self, image, gain, stim_length = 100, inference_mode = False):
        image_I = Input_image(self, image, image_times=[0], num_neurons=self.num_input_neurons, prob_connection=0.2, 
                                stim_length=stim_length, gain = gain, initial_delay=0,
                                delay_between_imgs=0, release_time=0, add_random_image=False)
        while self.t < stim_length-1 :
            image_I.inject_stim()
            I = image_I.I
            self.make_step(I, save_traces=False)
            self.compute_states()
            image_I.update_input()
            if  inference_mode == True:
                self.output.update_output()
                self.output.get_output()
            #print("Inject Stim: ", b-a)
            #print("make_step: ", c-b)
            #print("compute_states: ", d-c)
            #print("update_inpute: ", e-d)
            self.t += self.dt
        self.n_silent_neurons = np.sum((self.n_spikes == 0))
        self.Hz = self.n_spikes/(stim_length/1000)

    def control_gain(self, start_gain, targetHz = 5, step_size = 0.05, num_images = 10, max_steps = 20):
        mean = 0 
        num_steps = 0
        self.gain = start_gain
        while np.abs(mean - targetHz) > 1 and num_steps < max_steps:
            image_means = []
            images = self.get_MNIST_images(num_images)
            for img in images:
                self.show_image(img, self.gain, 100)
                image_means.append(np.mean(self.Hz))
                self.reset_network()
            mean = np.mean(image_means)
            num_steps += 1
            if mean - targetHz > 1:
                self.gain -= step_size
            if mean - targetHz < 1:
                self.gain += step_size
            print(f"Step{num_steps}")
            print(f"Gain: {self.gain} | Hz = {mean}")
        
        if num_steps < max_steps:
            print(f"Converged! Optimal gain is {self.gain}")
        else:
            print(f"Failed to converge. Last gain was {self.gain}")

    def poisson_stim(self, stim_length = 1000): 
        rate = 10/1000  # spikes per second
        while self.t < stim_length-1 :
            spike = rate * self.dt
            I = (np.random.random(self.num_neurons) < spike).astype(float) * 8000
            self.make_step(I, save_traces=True)
            self.t += self.dt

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
    C = Network(10000, num_input_neurons=784, dt = 1, prob_connection = 0.1, EC_radius = 2, EI_ratio = 0.8,
                connection_dependent_on_distance=False, EI_connection_probs=True)
    #C.poisson_stim()
    #C.control_gain(start_gain=0.01, targetHz=10, step_size=0.001, num_images=20, max_steps=100)
    #C.simulate_with_electrode(100, 1000, 0, 0, save_traces = False)
    C.simulate_with_image(784, 1, gain = 0.1, stim_length=1000)
    #C.train_output_layer(200)
    #v = np.array(C.v_trace)
    #plt.plot(np.arange(len(v)),v)
    #plt.ylim(-85, -50)
    ##plt.ylim(-100, 0)
    #plt.show()