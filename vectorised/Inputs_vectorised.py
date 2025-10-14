import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets
class Input_image:
    def __init__(self, network, images, image_times = [], num_neurons = 100, prob_connection = 0.2,
                 add_random_image = True, gain = 4,
                 stim_length = 100, initial_delay = 20, delay_between_imgs = 10, release_time = 100):
        self.network = network
        self.num_neurons = num_neurons
        self.image_shape = (28,28)
        self.num_pixels = 28 * 28
        self.I = np.zeros(self.network.num_neurons)
        self.prob_connection = prob_connection
        self.r_max = 63.75 #Hz
        self.projection = np.random.rand(self.num_neurons, self.num_pixels) * 0.1

        self.W = np.zeros((self.network.num_neurons, self.num_neurons))
        self.mask = (np.random.rand(self.network.num_neurons, self.num_neurons) < self.prob_connection)
        #self.W[self.mask] = np.random.uniform(0, weight_scaling, size = self.mask.sum())
        W = np.random.uniform(0, 1, size=self.mask.sum())
        W = W/np.std(W)            # normalize variance
        self.W[self.mask] = gain * W
        self.dt = self.network.dt
        self.t = self.network.t
        self.tick = 0

        self.stim_length = stim_length
        self.initial_delay = initial_delay
        self.delay_between_imgs = delay_between_imgs
        self.release_time = release_time
        random_img = [np.random.rand(self.image_shape[0], self.image_shape[1])]
        if type(images) == list:
            self.images = images
        else:
            self.images = [images]
        
        if add_random_image == True:
            self.images = random_img + images 

        self.img_idx = 0
        self.current_img = self.images[self.img_idx]
        self.image_times = image_times
        self.setup_image_times()
        self.rates = []
        self.convert_images()
        #self.convert_image(image)
        
    def convert_images(self):
        for i in range(len(self.images)):
            features = self.projection.dot(self.images[i].flatten())
            features = (features - features.min())/(np.ptp(features) + 1e-22)
            self.rates.append(self.r_max * features)

    def convert_single_image(self):
        features = self.projection.dot(self.images[0].flatten())
        features = (features - features.min())/(np.ptp(features) + 1e-22)
        self.rates[0] = self.r_max * features

    def inject_stim(self):
        spike = self.rates[self.img_idx]*self.dt #probability 
        input_spikes = (np.random.random(self.num_neurons) < spike).astype(float)
        self.I = self.W.dot(input_spikes)

    def change_image(self):
        self.make_noisy_image()
        self.convert_single_image()

    def make_noisy_image(self):
        img = np.random.rand(self.image_shape[0], self.image_shape[1])
        self.images[0] = img
    
    def update_input(self):
        if self.image_idxs[self.tick] == 0:
            self.change_image()
        self.img_idx = self.image_idxs[self.tick]
        self.t += self.dt
        self.tick += 1

    def setup_image_times(self):
        multiple_images = False 
        num_imgs = len(self.images)
        if type(self.images) == list:
            if num_imgs > 1:
                multiple_images = True
            if len(self.image_times) == 0 :
                self.image_times.append(self.initial_delay)
            if len(self.image_times) < num_imgs:
                for i in range(num_imgs - len(self.image_times)):
                    self.image_times.append(self.image_times[-1] + self.stim_length + self.delay_between_imgs)
                    #self.image_times.append(self.image_times[-1] + stim_length * np.random.random()) 
        self.total_stim_time = self.initial_delay + (self.stim_length + self.delay_between_imgs) * num_imgs + self.release_time
        self.image_idxs = np.zeros(int(self.total_stim_time//self.dt), dtype = int)
        #image_idx = np.zeros((intial_delay + np.sum(self.image_times) + delay_between_imgs) * num_imgs)//self.dt)
        for i in range(1, len(self.image_times)):
            t_start = self.image_times[i]
            t_stop = (t_start + self.stim_length)
            self.image_idxs[int(t_start//self.dt): int(t_stop//self.dt)] = i
        return multiple_images

