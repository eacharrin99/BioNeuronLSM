import numpy as np 
import astropy.units as ureg
class Stimulation:
    def __init__(self, intensity = 200, length = 100, delay = 0, release_time = 0, dt = 0.1,  
                 input_type = "step", random_delay = False):
        self.intensity = intensity# * ureg.pA
        self.type = input_type
        self.length = length# * ureg.ms
        self.delay = delay * np.random.random() if random_delay else delay# * ureg.ms
        self.fixed_delay = delay
        self.release_time = release_time# * ureg.ms
        self.total_length = self.delay + self.length + self.release_time
        self.t = 0# * ureg.ms
        self.dt = dt# * ureg.ms

        start = self.delay
        stop = self.delay + self.length
        end = self.fixed_delay + self.length + self.release_time
        self.num_steps = int(end // self.dt)
        self.stim_steps = int((stop - start)//self.dt)
        self.t_window = np.linspace(0, end, self.num_steps)
        self.stim_window = np.arange(int(start//self.dt), int(stop//self.dt), 1) 

        self.Is = self.determine_I_profile()
        self.I_t = self.Is[int(self.t//self.dt)]

    def determine_I_profile(self):
        Is = np.zeros(len(self.t_window), dtype = int)
        match self.type:
            case "step": 
                Is[self.stim_window] += 1
                Is = Is * self.intensity
            #case "slow_increase"
        return Is
    
    def update_I(self, t):
        self.t = t
        self.I_t = self.Is[int(self.t//self.dt)]
        
if __name__ == "__main__":
    Stimulation(0, 10, 1, 1)

