import numpy as np
import matplotlib.pyplot as plt
import astropy.units as ureg
from Output_vectorised import Output_layer
"""
TO DO:

Improve the way the simulation ends (indexing problem atm)
Add in delay of Neuron-Neuron stim related distance between Ns
"""
from Stimulation import Stimulation
class NeuronLIF:
    def __init__(self, t, dt = 0.1, connection_prob = 0.1, 
                 v0_random = True, vTh = -55.0, v_reset = -75.0, EL = -75.0,
                 gL = 10.0, tau_m = 20.0, sim_I = False, stim_I = 200, stim_length = 200,
                 stim_delay = 50, delay_random = False, release_length = 100, stim_type = "step"):
        """Defining the neuron variables"""
        self.v0 = (-70 + 15 * np.random.random())# * ureg.mV
        self.vTh = -55.0# * ureg.mV
        self.v_reset = -70# * ureg.mV
        self.tau_m = 20.0# * ureg.ms
        self.gL = 10.0# * ureg.nS
        self.EL = -70.0# * ureg.mV
        self.E_syn_e = 0 #mV
        self.E_syn_i = -70#mV
        self.gsyn = 5 #nS
        self.tau_syn = 3 #ms
        self.connection_prob = connection_prob
        self.dt = dt# * ureg.ms
        self.v = self.v0 #mV
        self.t = t #ms

        self.fired = False
        self.v_trace = []
        self.spike_ts = []
        self.gsyn_trace = []
        self.states = []

        """ Network parameters"""
        #key = (x,y) -> defines post_synaptic neuron
        #value = {"neuron": NeuronLIF, "W": synaptic strength}
        self.connections = {}
        self.ephaptic_coupling = {}
        self.external_input = 0
        self.external_output = 0
        self.Isyn = 0

        """ Simulation parameters"""
        if sim_I == True:
            delay = int(np.random.random() * stim_delay) if delay_random else stim_delay
            self.sim_I = Stimulation(intensity = stim_I, length = stim_I, delay = delay,  
                                    release_time = release_length, dt = dt, input_type = "step")
            self.sim_length = stim_length + stim_delay + release_length

        else:
            self.sim_I = None
            self.sim_length = 0# * ureg.ms

    def updating_V(self, I):
        self.dv = -(self.v - self.EL) + (I  + self.Isyn)/self.gL
        self.v += (self.dv/self.tau_m) * self.dt


    def reset_V(self):
        if self.v > self.vTh:
            self.fired = True
            self.v = self.v_reset
        ### Need to update a signalling parameter here, 
        ### where spike is sent to next neuron
            self.spike_ts.append(self.t)
        else:
            self.fired = False

    def compute_synaptic_input(self):
        ###NEED TO IMPLEMENT EC
        self.gsyn = self.gsyn * np.exp(-self.dt/self.tau_syn)
        for N in self.connections.keys():
            if self.connections[N]["neuron"].fired:
                self.gsyn += self.connections[N]["w"]
        self.Isyn = self.gsyn * (self.E_syn_e - self.v)
            #if N in self.ephaptic_coupling.keys():
            #    neuron.external_input += self.ephaptic_potential

    def make_step(self, I):
        self.v_trace.append(self.v)
        self.gsyn_trace.append(self.gsyn)
        self.updating_V(I)     # integrate membrane potential
        self.reset_V()         # check for spike and set self.fired
        self.compute_synaptic_input()  # update synaptic conductance based on fired
        self.t += self.dt
