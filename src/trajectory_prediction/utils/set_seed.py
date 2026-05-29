import torch
import random
import numpy as np


class SetSeed:
	"""
	Задает значение генератора случайных чисел
	"""
	def __init__(self, seed: int = 42):
		self.seed = seed

		torch.manual_seed(self.seed)
		torch.cuda.manual_seed_all(self.seed)
		np.random.seed(self.seed)
		random.seed(self.seed)
